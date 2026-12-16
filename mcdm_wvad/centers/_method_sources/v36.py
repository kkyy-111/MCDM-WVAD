"""Selected normal-reference training definitions."""

CONFIG = {
    'version': VERSION, 'scale1': 'exact frozen v29 centers and v32 score T',
    'scale2': 'frozen BN P0 plus two learned 16D AUX; frozen BN variance',
    'trainable_scalars': 32, 'initialization': 'same ORIGINAL initialization as v34, not its final centers',
    'training_and_final_score': 'F=T-max(Delta2-0.05*B1,0); T=exact v32 score',
    'normal_loss': 'normal video-macro mean F',
    'retention_loss': 'weak-anomaly video-macro mean [0.95*T-F]+ on fixed B1 teacher candidates',
    'ranking_loss': 'eligible-video macro mean_anchor max_normal [Gamma_a-Gamma_n]+',
    'Gamma': 'max(Delta2-0.05*B1,0)',
    'teacher_pool': 'exact original v28/v29 full fixed B1 band; normal with MINIMUM Gamma is most dangerous',
    'steps': 300, 'lr': .01, 'adam_beta1': .9, 'adam_beta2': .999, 'adam_epsilon': 1e-8,
    'lambda_push': 10., 'lambda_order': 10., 'rho': .95, 'beta_fixed': .05,
    'sampling': 'exact archived v29 normal/anomaly/ranking_new IDs', 'batch_videos': 8, 'seed': 2025,
    'selection': 'fixed last step300, no checkpoint/weight/threshold/seed search',
    'feature_block': 512, 'planned_new_fits': 1, 'network_forward_runs': 0,
    'formal_GT_used_for_training': False, 'parameters_selected_on_development': False,
    'metric_definition': d.POLICY['metric_definition']}


def evaluate(row, z):
    ev = q.scale2_evaluate(row, z)
    T = r.score_repair(row['b1'], row['s1_score'])
    gamma = np.maximum(ev['scale2_gain'] - CONFIG['beta_fixed'] * row['b1'], 0.)
    F = T - gamma
    require(np.isfinite(F).all() and np.all(F <= T) and np.all(F >= -2e-5), '尺度2独立阈值评分异常')
    ev.update(raw_joint_score=ev['score'], score=F, T=T, gamma=gamma,
              threshold_active=ev['scale2_gain'] > CONFIG['beta_fixed'] * row['b1'])
    return ev


def gradient(row, ev, coeff):
    # Zero subgradient at the exact threshold. The nearest-center gradient is unchanged.
    return q.grad_from_coeff(row, ev, np.asarray(coeff) * ev['threshold_active'])


def ordinary_loss(row, z, push=False):
    ev = evaluate(row, z)
    if push:
        ix = row['candidate_local']
        require(len(ix) > 0, '教师候选为空')
        violation = CONFIG['rho'] * ev['T'][ix] - ev['score'][ix]
        coeff = np.zeros_like(ev['score'])
        np.add.at(coeff, ix, -(violation > 0).astype(float) / len(ix))
        loss = float(np.maximum(violation, 0.).mean())
    else:
        coeff = np.full(len(ev['score']), 1. / len(ev['score']))
        loss = float(ev['score'].mean())
    return loss, gradient(row, ev, coeff)


class NormalBank(q.NormalBank):
    def state(self, z):
        state = super().state(z, False)
        T = r.score_repair(self.b1, self.s1)
        gamma = np.maximum(state['scale2_gain'] - CONFIG['beta_fixed'] * self.b1, 0.)
        score = T - gamma
        require(np.isfinite(score).all() and np.all(score >= -2e-5), '正常库阈值评分异常')
        # argmax(-Gamma) is argmin(Gamma), with the archived canonical tie priority.
        state.update(score=score, T=T, gamma=gamma, tree=v.RangeMaximum(-gamma, self.order), incremental=True)
        return state


def order_loss(a_id, pool, z, get_row, state, evaluated=None):
    require(state['bank'] is pool.bank and state.get('incremental') and np.array_equal(z, state['z']),
            '增量排序参照必须来自相同中心和原固定池')
    evaluated = {} if evaluated is None else evaluated

    def ev(i):
        if i not in evaluated:
            evaluated[i] = evaluate(get_row(i), z)
        return evaluated[i]

    ids = pool.anchor_by_video[a_id]
    chosen = pool.winners(state, ids)
    aa = ev(a_id)
    local = pool.a_local[ids]
    violation = aa['gamma'][local] - state['gamma'][chosen]
    active = (violation > 0).astype(float) / len(ids)
    coeff = np.zeros_like(aa['score'])
    np.add.at(coeff, local, -active)  # dGamma_a = -dF_a
    grad = gradient(get_row(a_id), aa, coeff)
    coefficients = {}
    for j, weight in zip(chosen, active):
        if not weight:
            continue
        i, t = int(pool.bank.video[j]), int(pool.bank.local[j])
        coefficients.setdefault(i, np.zeros_like(ev(i)['score']))[t] += weight  # -dGamma_n = dF_n
        require(math.isclose(ev(i)['gamma'][t], state['gamma'][j], rel_tol=0., abs_tol=1e-12),
                '正常库新增降分与片段新增降分不同')
    for i, coeff in coefficients.items():
        grad += gradient(get_row(i), ev(i), coeff)
    return float(np.maximum(violation, 0.).mean()), grad


def optimize(data, pool, initial, schedule):
    z, first, second = initial.copy(), np.zeros_like(initial), np.zeros_like(initial)
    records = []
    for step in range(1, CONFIG['steps']+1):
        gsum, losses = np.zeros_like(z), {'pull': 0., 'push': 0., 'order': 0.}
        for name, key, weight in (('pull', 'normal', 1.), ('push', 'anomaly', 10.)):
            ids = schedule[key][step-1]
            for i in ids:
                loss, g = ordinary_loss(data.get_row(int(i)), z, name == 'push')
                losses[name] += loss / len(ids)
                gsum += weight*g / len(ids)
        state, evaluated = pool.bank.state(z), {}
        ids = schedule['ranking_new'][step-1]
        for i in ids:
            loss, g = order_loss(int(i), pool, z, data.get_row, state, evaluated)
            losses['order'] += loss / len(ids)
            gsum += 10*g / len(ids)
        require(np.isfinite(gsum).all(), '尺度2梯度非有限')
        first = .9*first + .1*gsum
        second = .999*second + .001*gsum**2
        z -= CONFIG['lr']*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1e-8)
        require(np.isfinite(z).all() and r.array_sha(data.z1) == data.z1_sha, '中心非有限或冻结尺度1改变')
        records.append(dict(step=step, **losses, total=losses['pull']+10*losses['push']+10*losses['order'],
                            gradient_norm=float(np.linalg.norm(gsum)), loss_before_update=True,
                            normal_ids=schedule['normal'][step-1].tolist(), anomaly_ids=schedule['anomaly'][step-1].tolist(),
                            ranking_ids=ids.tolist()))
        if step == 1 or step % 25 == 0:
            say({'stage': 'fit_scale2_incremental', 'step': step, 'steps': CONFIG['steps'],
                 'total': records[-1]['total'], 'gradient_norm': records[-1]['gradient_norm'], 'GT_values_loaded': False})
    return z, records
