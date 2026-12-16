"""Selected normal-reference training definitions."""

def replay_schedule(normal, anomaly, eligible, steps, batch, seed):
    """Exactly the call order in v28.optimize_arm, in the current NumPy runtime.

    Old logs contain no IDs: this is a reconstruction, NOT verified historical IDs.
    """
    rng = np.random.default_rng(seed)
    arrays = {k: np.empty((steps, batch), dtype=np.int64) for k in ('normal', 'anomaly', 'ranking_old')}
    for step in range(steps):
        for key, ids in zip(arrays, (normal, anomaly, eligible)):
            arrays[key][step] = rng.choice(ids, batch, replace=len(ids) < batch)
    return arrays


def traversal_schedule(eligible, steps, batch, seed):
    ids = np.asarray(eligible, dtype=np.int64)
    require(len(ids) > 0 and len(np.unique(ids)) == len(ids), '排序视频集合为空或重复')
    rng = np.random.default_rng(seed)
    total = steps * batch; stream = []
    while len(stream) < total:
        perm = rng.permutation(ids).tolist()
        # Reorder this full permutation, never discard or redraw a video.
        # The partial previous batch's IDs must not appear in its new prefix.
        tail = len(stream) % batch
        if tail and len(ids) >= batch:
            occupied = set(stream[-tail:]); need = batch - tail
            picked = [i for i, value in enumerate(perm) if value not in occupied][:need]
            require(len(picked) == need, '跨遍历批次修复失败')
            positions = set(picked)
            perm = [perm[i] for i in picked] + [value for i, value in enumerate(perm) if i not in positions]
        stream.extend(perm)
    return np.asarray(stream[:total], dtype=np.int64).reshape(steps, batch)


def hits(ids, schedule):
    index = {int(i): j for j, i in enumerate(ids)}
    result = np.zeros(len(ids), dtype=np.int64)
    for i in np.asarray(schedule).ravel():
        require(int(i) in index, '抽样视频不属于预定集合')
        result[index[int(i)]] += 1
    return result


def schedules(data, pool):
    eligible = np.array(sorted(pool.by_video), dtype=np.int64)
    arrays = replay_schedule(data.ids('train', 0), data.ids('train', 1), eligible,
                             CONFIG['steps'], CONFIG['batch_videos'], CONFIG['seed'])
    arrays['ranking_new'] = traversal_schedule(eligible, CONFIG['steps'], CONFIG['batch_videos'], CONFIG['seed'])
    arrays['eligible'] = eligible
    counts = hits(eligible, arrays['ranking_new']); q, remainder = divmod(counts.sum(), len(eligible))
    require(np.all((counts == q) | (counts == q + 1)) and np.sum(counts == q + 1) == remainder,
            '完整遍历覆盖不符合q/q+1保证')
    if len(eligible) >= CONFIG['batch_videos']:
        require(all(len(np.unique(row)) == len(row) for row in arrays['ranking_new']), '候选排序批次有重复')
    return arrays


def full_objective(data, pool, z, with_gradient=True):
    """Full training video means: no sampling noise, no development/test labels."""
    terms = {}; gradients = {}
    state = pool.bank.state(z)
    for name, ids, weight in (
        ('pull', data.ids('train', 0), 1.),
        ('push', data.ids('train', 1), CONFIG['lambda_push']),
        ('order', sorted(pool.by_video), CONFIG['lambda_order'])):
        value = 0.; gsum = np.zeros_like(z)
        for i in ids:
            if name == 'order':
                loss, g = v.hard_order_loss(i, pool, z, data.get_row, state)
            else:
                loss, g = c.ordinary_loss(data.get_row(i), z, name == 'push', CONFIG['rho'])
            value += loss / len(ids); gsum += weight * g / len(ids)
        terms[name] = value; gradients[name] = gsum
        b.announce({'stage': 'full_training_objective', 'term': name, 'value': value})
    result = {'terms_unweighted': terms, 'total': terms['pull'] + CONFIG['lambda_push'] * terms['push'] +
              CONFIG['lambda_order'] * terms['order'], 'video_macro_weighting': True}
    if with_gradient:
        result['weighted_gradient_norms'] = {k: float(np.linalg.norm(g)) for k, g in gradients.items()}
        result['total_gradient_norm'] = float(np.linalg.norm(sum(gradients.values())))
        result['weighted_gradient_cosines'] = {}
        for left, right in (('pull', 'push'), ('pull', 'order'), ('push', 'order')):
            g1, g2 = gradients[left], gradients[right]; denom = np.linalg.norm(g1) * np.linalg.norm(g2)
            result['weighted_gradient_cosines'][left + '_' + right] = float(np.sum(g1 * g2) / denom) if denom else None
        result['gradient_interpretation'] = 'local selected subgradients of nonsmooth objective; negative cosine alone is not proof of harmful conflict'
    return result


def optimize(data, pool, schedule):
    z = data.initial_z.copy(); first = np.zeros_like(z); second = np.zeros_like(z); records = []; snapshots = {}
    for step in range(1, CONFIG['steps'] + 1):
        nb, ab, pb = (schedule[key][step - 1] for key in ('normal', 'anomaly', 'ranking_new'))
        gradient = np.zeros_like(z); pull = push = order = 0.
        # Arithmetic and Adam operation order exactly follow frozen v28.optimize_arm.
        for i in nb:
            loss, g = c.ordinary_loss(data.get_row(int(i)), z)
            pull += loss / len(nb); gradient += g / len(nb)
        for i in ab:
            loss, g = c.ordinary_loss(data.get_row(int(i)), z, True, CONFIG['rho'])
            push += loss / len(ab); gradient += CONFIG['lambda_push'] * g / len(ab)
        evaluated = {}; state = pool.bank.state(z)
        for i in pb:
            loss, g = v.hard_order_loss(int(i), pool, z, data.get_row, state, evaluated)
            order += loss / len(pb); gradient += CONFIG['lambda_order'] * g / len(pb)
        b.finite(gradient, '训练梯度')
        first = .9 * first + .1 * gradient; second = .999 * second + .001 * gradient ** 2
        z -= CONFIG['lr'] * (first / (1 - .9 ** step)) / (np.sqrt(second / (1 - .999 ** step)) + 1e-8)
        b.finite(z, '训练中心')
        records.append({'step': step, 'pull': pull, 'push': push, 'order': order,
                        'total': pull + CONFIG['lambda_push'] * push + CONFIG['lambda_order'] * order,
                        'gradient_norm': float(np.linalg.norm(gradient)), 'loss_before_update': True,
                        'normal_ids': nb.tolist(), 'anomaly_ids': ab.tolist(), 'ranking_ids': pb.tolist()})
        if step == 1 or step % 25 == 0:
            b.announce({'arm': ARMS[1], 'step': step, 'total': records[-1]['total']})
        if step in (100, 200, CONFIG['steps']):
            snapshots[str(step)] = full_objective(data, pool, z, step == CONFIG['steps'])
    return z, records, snapshots
