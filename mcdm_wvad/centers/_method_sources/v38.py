"""Selected normal-reference training definitions."""

CONFIG = {
    'version': VERSION, 'initialization': 'exact frozen v36 final step300 centers',
    'trainable_scalars': 32, 'scale1_network_BN': 'frozen', 'score': 'exact v36: T_v32-max(Delta2-0.05*B1,0)',
    'unique_definition': 'U_k=F_without_AUXk-F_full; remove center exactly and reapply fixed 5% threshold',
    'unique_scope': 'normal video-macro mean marginal drop; not metric benefit, not additive across AUX',
    'losses': list(LOSS_NAMES), 'core_losses': 'exact v36 LN/LA/LR; rho=.95; same fixed B1 teacher pool',
    'direction': 'minimum-norm convex combination of all nonzero UNIT loss gradients; full train only',
    'solver': 'enumerate at most31 simplex faces; at most6x6 least-squares; certified KKT and actual directional derivatives',
    'max_accepted_steps': 20, 'trust_radius_fraction': .1,
    'trust_radius': '0.1*minimum distance between frozen P0/AUX1/AUX2 in whitened scale2 space',
    'initial_step_length': 'trust_radius/20', 'max_backtracks_per_step': 16,
    'acceptance': 'all five full-training losses nonincrease vs BOTH previous accepted step and v36; '
                  'ranking decreases by more than roundoff bound; exact re-evaluation at every trial',
    'roundoff_multiplier': 64, 'min_common_direction_norm': 1e-8, 'gradient_zero_cutoff': 1e-14,
    'feature_block': 512, 'planned_optimizer_runs': 1, 'network_forward_runs': 0,
    'parameter_search': False, 'development_used_for_update_or_selection': False,
    'formal_GT_used_for_update_or_selection': False,
    'candidate_selection': 'fixed budget final accepted centers; no formal/development checkpoint search',
    'metric_definition': u.CONFIG['metric_definition']}


def forward_all(row, z):
    """Full and exact leave-one-center forwards, using one shared distance tensor."""
    require(z.shape == (2, 16) and np.isfinite(z).all(), '尺度2中心异常')
    h = row['h'][1]
    diff = z[None, None]-h[:, :, None]
    dist = np.concatenate((row['d0'][1][..., None], np.linalg.norm(diff, axis=-1)), -1)
    vectors = np.concatenate((-h[:, :, None], diff), 2)
    T = r.score_repair(row['b1'], row['s1_score'])
    outputs = []
    for removed in (None, 1, 2):
        values = dist if removed is None else dist.copy()
        if removed is not None:
            values[..., removed] = np.inf  # Exact removal; never a finite far-away substitute.
        winner = values.argmin(-1)
        radius = np.take_along_axis(values, winner[..., None], -1)[..., 0]
        selected = np.take_along_axis(vectors, winner[..., None, None], 2)[..., 0, :]
        direction = np.divide(selected, radius[..., None], out=np.zeros_like(selected), where=radius[..., None] > 0)
        raw = (row['a']*(row['d0'][1]-radius)).mean(0)
        gamma = np.maximum(raw-.05*row['b1'], 0.)
        score = T-gamma
        require(np.isfinite(score).all() and np.all(raw >= 0) and np.all(score <= T) and np.all(score >= -2e-5),
                '反事实评分界异常')
        outputs.append({'score': score, 'gamma': gamma, 'T': T, 'scale2_gain': raw, 'winner': winner,
                        'direction': direction, 'threshold_active': raw > .05*row['b1']})
    bound = 64*np.finfo(float).eps*max(1., float(np.abs(T).max()))
    require(all(np.all(ev['score'] >= outputs[0]['score']-bound) for ev in outputs[1:]), '移除原型后降分反而增加')
    return outputs


def unique_contributions(outputs):
    return np.asarray([ev['score']-outputs[0]['score'] for ev in outputs[1:]])


def objective(data, pool, z, split='train', gradients=True):
    normal_ids, anomaly_ids = data.ids(split, 0), data.ids(split, 1)
    require(normal_ids and anomaly_ids, '缺少训练/开发弱标签视频')
    state = pool.bank.state(z)
    terms, G = np.zeros(5), np.zeros((5, 2, 16))
    evaluated, marginal = {}, {}
    usage = np.zeros(3, dtype=np.int64)
    for label, ids in ((0, normal_ids), (1, anomaly_ids)):
        for i in ids:
            row = data.get_row(i); outputs = forward_all(row, z); ev = outputs[0]
            evaluated[i], marginal[i] = ev, unique_contributions(outputs)
            usage += np.bincount(ev['winner'].ravel(), minlength=3)
            if label == 0:
                weight = 1./len(ids)
                coeff = np.full(len(row['b1']), weight/len(row['b1']))
                terms[0] += float(ev['score'].mean())*weight
                terms[3:] -= marginal[i].mean(1)*weight
                if gradients:
                    full_g = u.gradient(row, ev, coeff)
                    G[0] += full_g
                    for k in range(2):
                        G[3+k] += full_g-u.gradient(row, outputs[1+k], coeff)
            else:
                ix = row['candidate_local']
                violation = .95*ev['T'][ix]-ev['score'][ix]
                terms[1] += float(np.maximum(violation, 0.).mean())/len(ids)
                if gradients:
                    coeff = np.zeros(len(row['b1']))
                    np.add.at(coeff, ix, -(violation > 0).astype(float)/(len(ix)*len(ids)))
                    G[1] += u.gradient(row, ev, coeff)
    chosen = pool.winners(state)
    a_gamma = np.asarray([evaluated[int(i)]['gamma'][int(t)] for i, t in zip(pool.a_video, pool.a_local)])
    hinge = np.maximum(a_gamma-state['gamma'][chosen], 0.)
    terms[2] = float(np.dot(pool.weights, hinge))
    if gradients:
        active = (hinge > 0)*pool.weights
        for i, anchor_ids in pool.anchor_by_video.items():
            coeff = np.zeros(len(data.get_row(i)['b1']))
            np.add.at(coeff, pool.a_local[anchor_ids], -active[anchor_ids])
            G[2] += u.gradient(data.get_row(i), evaluated[i], coeff)
        normal_coeff = np.zeros(len(pool.bank.b1))
        np.add.at(normal_coeff, chosen, active)
        for i, (start, end) in pool.bank.starts.items():
            if np.any(normal_coeff[start:end]):
                G[2] += u.gradient(data.get_row(i), evaluated[i], normal_coeff[start:end])
    pair_summary = []
    for k in range(2):
        diff = np.asarray([marginal[int(i)][k, int(t)] for i, t in zip(pool.a_video, pool.a_local)])
        normal_unique = np.concatenate([marginal[i][k] for i in normal_ids])
        diff -= normal_unique[chosen]
        pair_summary.append({'teacher_pairs_with_positive_margin_restoration_on_removal': int(np.count_nonzero(diff > v.EPS)),
                             'teacher_pairs_with_negative_margin_restoration_on_removal': int(np.count_nonzero(diff < -v.EPS)),
                             'margin_restoration_on_removal_video_macro': float(np.dot(pool.weights, diff)),
                             'normal_reference': 'hold full-model chosen normal reference fixed; teacher proxies, not true frames'})
    require(np.isfinite(terms).all() and np.isfinite(G).all(), '完整目标或梯度非有限')
    report = {'losses': dict(zip(LOSS_NAMES, terms.tolist())),
              'normal_unique_drop_video_macro_AUX1_AUX2': (-terms[3:]).tolist(),
              'protected_anchors_with_margin_regression': int(np.count_nonzero(hinge > v.EPS)),
              'protected_anchors': len(hinge), 'eligible_ranking_videos': len(pool.by_video),
              'raw_route_counts_P0_AUX1_AUX2': usage.tolist(), 'per_aux_teacher_margin_diagnostics': pair_summary}
    return terms, G, report


def minnorm_direction(gradients):
    """Tiny simplex QP. Certify KKT; zero gradients still require exact acceptance."""
    flat = np.asarray(gradients, dtype=np.float64).reshape(len(gradients), -1)
    require(np.isfinite(flat).all(), '梯度非有限')
    norms = np.linalg.norm(flat, axis=1)
    ids = np.flatnonzero(norms > CONFIG['gradient_zero_cutoff'])
    if not len(ids) or norms[2] <= CONFIG['gradient_zero_cutoff']:
        return np.zeros_like(gradients[0]), {'supported': False, 'reason': 'ranking_gradient_zero', 'gradient_norms': norms.tolist()}
    unit = flat[ids]/norms[ids, None]
    gram = unit@unit.T
    candidates = []
    for count in range(1, len(ids)+1):
        for face in itertools.combinations(range(len(ids)), count):
            sub = gram[np.ix_(face, face)]
            K = np.block([[sub, np.ones((count, 1))], [np.ones((1, count)), np.zeros((1, 1))]])
            rhs = np.r_[np.zeros(count), 1.]
            solved = np.linalg.lstsq(K, rhs, rcond=1e-12)[0]
            if np.max(np.abs(K@solved-rhs)) > 1e-8 or np.any(solved[:-1] < -1e-9):
                continue
            weights = np.zeros(len(ids)); weights[list(face)] = np.maximum(solved[:-1], 0.)
            weights /= weights.sum()
            qvec = weights@unit; norm2 = float(qvec@qvec)
            residual = float(np.min(gram@weights-norm2))
            if residual >= -2e-8:
                candidates.append((norm2, weights, qvec, residual))
    if not candidates:
        return np.zeros_like(gradients[0]), {'supported': False, 'reason': 'small_QP_numerically_uncertified', 'gradient_norms': norms.tolist()}
    norm2, weights, qvec, residual = min(candidates, key=lambda item: item[0])
    all_weights = np.zeros(len(flat)); all_weights[ids] = weights
    report = {'gradient_norms': norms.tolist(), 'unit_gradient_simplex_weights': all_weights.tolist(),
              'minimum_common_gradient_norm': math.sqrt(max(norm2, 0.)), 'KKT_min_residual': residual,
              'small_QP_dimension': len(ids), 'faces_examined_max': 2**len(ids)-1}
    if norm2 <= CONFIG['min_common_direction_norm']**2:
        report.update(supported=False, reason='near_zero_common_gradient_at_recorded_tolerance')
        return np.zeros_like(gradients[0]), report
    direction = -qvec/math.sqrt(norm2)
    derivatives = unit@direction
    report['directional_derivatives_for_nonzero_unit_gradients'] = derivatives.tolist()
    if np.any(derivatives >= -1e-12):
        report.update(supported=False, reason='no_certified_strict_common_descent')
        return np.zeros_like(gradients[0]), report
    report.update(supported=True, reason='strict_common_descent_for_all_nonzero_training_gradients')
    return direction.reshape(gradients.shape[1:]), report


def bounds(values):
    return CONFIG['roundoff_multiplier']*np.finfo(float).eps*np.maximum(1., np.abs(values))


def acceptable(trial, previous, baseline):
    require(trial.shape == previous.shape == baseline.shape == (5,) and np.isfinite(trial).all(), '试探目标格式异常')
    return bool(np.all(trial <= previous+bounds(previous)) and np.all(trial <= baseline+bounds(baseline)) and
                trial[2] < previous[2]-bounds(previous)[2])


def trust_radius(z):
    distances = [np.linalg.norm(z[0]), np.linalg.norm(z[1]), np.linalg.norm(z[0]-z[1])]
    return CONFIG['trust_radius_fraction']*float(min(distances))


def optimize(data, pool, initial):
    z, radius = initial.copy(), trust_radius(initial)
    baseline, _, _ = objective(data, pool, initial)
    records, reason = [], 'fixed_accepted_step_budget_completed'
    for step in range(1, CONFIG['max_accepted_steps']+1):
        previous, G, _ = objective(data, pool, z)
        direction, certificate = minnorm_direction(G)
        if not certificate['supported'] or radius <= 0:
            reason = certificate['reason'] if radius > 0 else 'zero_trust_radius'
            records.append({'step': step, 'accepted': False, 'reason': reason, 'direction_certificate': certificate})
            break
        trials, accepted = [], False
        for backtrack in range(CONFIG['max_backtracks_per_step']):
            length = radius/CONFIG['max_accepted_steps']/(2**backtrack)
            trial_z = z+length*direction
            trial, _, _ = objective(data, pool, trial_z, gradients=False)
            good = acceptable(trial, previous, baseline)
            trials.append({'backtrack': backtrack, 'step_length': length, 'losses': trial.tolist(), 'accepted': good})
            if good:
                require(np.linalg.norm(trial_z-initial) <= radius+64*np.finfo(float).eps*max(1., radius), '中心超出固定信赖范围')
                z = trial_z; accepted = True
                break
        records.append({'step': step, 'accepted': accepted, 'previous_losses': previous.tolist(),
                        'direction_certificate': certificate, 'trials': trials})
        say({'stage': 'constrained_repair', 'step': step, 'accepted': accepted, 'backtracks': len(trials)-1,
             'losses': dict(zip(LOSS_NAMES, trial.tolist())), 'formal_GT_values_loaded': False})
        if not accepted:
            reason = 'no_trial_passed_exact_constraints_and_strict_rank_decrease'
            break
    return z, {'status': 'complete', 'accepted_steps': sum(bool(x['accepted']) for x in records),
               'stop_reason': reason, 'trust_radius': radius, 'baseline_losses': baseline.tolist(), 'records': records}
