"""Selected normal-reference training definitions."""

CONFIG = {'rho': .95, 'lambda_push': 10., 'lambda_order': 10., 'steps': 300,
          'lr': .01, 'batch_videos': 8, 'seed': 2025, 'max_relative_teacher_gap': .1,
          'pair_rule': 'closest strictly lower normal teacher segment; relative gap <= 0.1',
          'pair_weighting': 'mean within eligible weak-anomaly video, then mean over videos',
          'initialization': 'same cached historical scale1 AUX in both arms',
          'trainable_scalars': 64, 'scale2': 'fixed BN P0 only',
          'selection': 'candidate = rank_guard fixed step300; no development/test selection',
          'formal_test_used_for_training': False, 'hyperparameter_search': False}


def stats(values):
    x = np.asarray(values, dtype=np.float64)
    require(np.isfinite(x).all(), '统计输入非有限')
    if x.size == 0:
        return {'count': 0, 'mean': None, 'p50': None, 'p90': None, 'p99': None, 'max': None}
    return {'count': int(x.size), 'mean': float(x.mean()),
            **{f'p{p}': float(np.percentile(x, p)) for p in (50, 90, 99)}, 'max': float(x.max())}


def grad_from_coeff(row, evaluation, coeff):
    """Derivative of sum_t coeff[t]*S(t), hard-min/P0 ties, five crops."""
    gradient = np.zeros((2, 32), dtype=np.float64)
    for k in (1, 2):
        weight = row['a'] * coeff[None, :] / 5 * (evaluation['winner'] == k)
        gradient[k - 1] = np.sum(evaluation['direction'] * weight[..., None], axis=(0, 1))
    return gradient


def evaluate(row, z):
    """S = saved B1 - mean_crop(a*(d0_s1-min(d0_s1,daux1,daux2))).

    This is algebraically the original crop-product formula with scale2=P0.
    Keeping saved B1 as the anchor preserves the existing baseline predictions.
    Training has reconstructed d0; full dev/test caches keep original d0.
    """
    h = row['h'][0]
    diff = z[None, None] - h[:, :, None, :]
    dist = np.linalg.norm(diff, axis=-1)
    d0 = row['d0'][0]
    all_dist = np.concatenate((d0[..., None], dist), axis=-1)
    winner = all_dist.argmin(-1)
    radius = np.take_along_axis(all_dist, winner[..., None], axis=-1)[..., 0]
    selected = np.take_along_axis(np.concatenate((-h[:, :, None], diff), axis=2),
                                  winner[..., None, None], axis=2)[..., 0, :]
    direction = np.divide(selected, radius[..., None], out=np.zeros_like(selected),
                          where=radius[..., None] > 0)
    gain = (row['a'] * (d0 - radius)).mean(0)
    score = row['b1'] - gain
    require(np.isfinite(score).all() and np.all(gain >= 0) and np.all(score >= -2e-5),
            '尺度1评分数值异常')
    return {'score': score, 'gain': gain, 'winner': winner, 'direction': direction}


def ordinary_loss(row, z, push=False, rho=.95):
    ev = evaluate(row, z)
    if push:
        violation = rho * row['b1'] - ev['score']
        loss = np.maximum(violation, 0).mean()
        coeff = -(violation > 0).astype(float) / len(violation)
    else:
        loss = ev['score'].mean()
        coeff = np.full(len(ev['score']), 1 / len(ev['score']))
    return float(loss), grad_from_coeff(row, ev, coeff)


def mine_pairs(data, split, max_gap=.1):
    """Use teacher scores/weak labels only. Tie: lower video and segment index."""
    normal_scores, normal_refs = [], []
    for i in data.ids(split, 0):
        row = data.get_row(i)
        # All normal development segments; selected training segments only.
        for t, score in enumerate(row['b1']):
            normal_scores.append(score)
            normal_refs.append((i, t))
    values = np.asarray(normal_scores)
    require(len(values) > 0, '缺少正常候选')
    order = np.argsort(values, kind='stable')
    sorted_scores = values[order]
    pairs = []
    available = 0
    for i in data.ids(split, 1):
        row = data.get_row(i)
        for t in row['candidate_local']:
            available += 1
            sa = float(row['b1'][t])
            p = int(np.searchsorted(sorted_scores, sa, side='left')) - 1
            if p < 0 or sa <= 0:
                continue
            sn = float(sorted_scores[p])
            gap = (sa - sn) / sa
            if gap > max_gap:
                continue
            # Among equal nearest scores choose first canonical reference.
            p = int(np.searchsorted(sorted_scores, sn, side='left'))
            ni, nt = normal_refs[int(order[p])]
            pairs.append({'a_video': i, 'a_local': int(t), 'n_video': ni, 'n_local': nt,
                          'teacher_margin': sa - sn, 'relative_gap': gap})
    by_video = defaultdict(list)
    for pair in pairs:
        by_video[pair['a_video']].append(pair)
    summary = {'pairs': len(pairs), 'eligible_anomaly_videos': len(by_video),
               'all_anomaly_videos': len(data.ids(split, 1)), 'available_anomaly_candidates': available,
               'candidate_coverage': len(pairs) / available if available else 0.,
               'distinct_matched_normal_videos': len({p['n_video'] for p in pairs}),
               'teacher_margins': stats([p['teacher_margin'] for p in pairs]),
               'relative_gaps': stats([p['relative_gap'] for p in pairs]),
               'labels': 'normal video segments vs weak anomaly candidates, not frame truth'}
    return pairs, dict(by_video), summary
