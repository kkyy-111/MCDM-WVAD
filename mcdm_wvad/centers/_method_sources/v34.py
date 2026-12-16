"""Selected normal-reference training definitions."""

CONFIG = {'version': VERSION, 'scale1': 'frozen v29 s1_balanced_coverage_candidate',
          'scale2': 'fixed BN P0 plus two learned 16D AUX; shared frozen BN variance',
          'trainable_scalars': 32, 'initialization': 'cached historical scale2 AUX, same initialization convention as v29',
          'training_score': 'saved B1 - frozen scale1 drop - learned scale2 drop; before soft threshold',
          'training_objective': 'normal video mean score + 10*weak anomaly mean [0.95*B1-score]+ + 10*current hard normal ranking hinge',
          'teacher_pool': 'original v28/v29 full fixed teacher band and fixed nearest margin',
          'steps': 300, 'lr': .01, 'lambda_push': 10., 'lambda_order': 10., 'rho': .95,
          'batch_videos': 8, 'seed': 2025,
          'sampling': 'exact archived v29 normal/anomaly/full-traversal ranking IDs',
          'final_score': 'min(B1, S_v29-scale2_drop+0.05*B1)', 'beta_fixed': .05,
          'feature_block': 512, 'selection': 'fixed step300; no checkpoint/weight/seed/threshold search',
          'planned_new_fits': 1, 'network_forward_runs': 0, 'uses_v31': False,
          'formal_GT_used_for_training': False, 'metric_definition': d.POLICY['metric_definition']}


def scale2_evaluate(row, z):
    """Gradient is of the RAW joint score; final repair is used only after fit."""
    if z is None:  # Actual single-center control, not a finite far-away surrogate.
        gain = np.zeros_like(row['b1'])
        winner = np.zeros_like(row['a'], dtype=np.int8)
        direction = np.zeros((*row['a'].shape, 16), dtype=np.float64)
    else:
        require(z.shape == (2, 16) and np.isfinite(z).all(), '尺度2中心维度或数值异常')
        h = row['h'][1]
        diff = z[None, None] - h[:, :, None, :]
        distances = np.linalg.norm(diff, axis=-1)
        all_dist = np.concatenate((row['d0'][1][..., None], distances), axis=-1)
        winner = all_dist.argmin(-1)  # P0, AUX1, AUX2 tie priority.
        radius = np.take_along_axis(all_dist, winner[..., None], axis=-1)[..., 0]
        selected = np.take_along_axis(np.concatenate((-h[:, :, None], diff), axis=2),
                                      winner[..., None, None], axis=2)[..., 0, :]
        direction = np.divide(selected, radius[..., None], out=np.zeros_like(selected), where=radius[..., None] > 0)
        gain = (row['a'] * (row['d0'][1] - radius)).mean(0)
    score = row['s1_score'] - gain
    require(np.isfinite(score).all() and np.all(gain >= 0) and np.all(score >= -2e-5), '联合评分数值异常')
    return {'score': score, 'gain': row['b1'] - score, 'scale2_gain': gain,
            'winner': winner, 'direction': direction}


def grad_from_coeff(row, ev, coeff):
    gradient = np.zeros((2, 16), dtype=np.float64)
    for k in (1, 2):
        weight = row['a'] * coeff[None, :] / 5 * (ev['winner'] == k)
        gradient[k - 1] = np.sum(ev['direction'] * weight[..., None], axis=(0, 1))
    return gradient


class NormalBank:
    """Linear-size scale2 bank. Frozen scale1 scores are precomputed once."""
    def __init__(self, data, split):
        self.data, self.split = data, split
        ids = data.ids(split, 0)
        require(ids, '缺少正常视频: ' + split)
        lengths = [len(data.get_row(i)['b1']) for i in ids]
        offsets = np.r_[0, np.cumsum(lengths)]
        n = int(offsets[-1])
        self.h = np.empty((5, n, 16), dtype=np.float64)
        self.a = np.empty((5, n), dtype=np.float64)
        self.d0 = np.empty((5, n), dtype=np.float64)
        self.b1 = np.empty(n, dtype=np.float64)
        self.s1 = np.empty(n, dtype=np.float64)
        self.video = np.empty(n, dtype=np.int64)
        self.local = np.empty(n, dtype=np.int64)
        self.starts = {}
        for j, i in enumerate(ids):
            row = data.get_row(i)
            start, end = int(offsets[j]), int(offsets[j + 1])
            self.starts[i] = (start, end)
            self.h[:, start:end], self.a[:, start:end] = row['h'][1], row['a']
            self.d0[:, start:end] = row['d0'][1]
            self.b1[start:end], self.s1[start:end] = row['b1'], row['s1_score']
            self.video[start:end], self.local[start:end] = i, np.arange(end - start)
        self.order = np.argsort(self.b1, kind='stable')
        self.sorted_b1 = self.b1[self.order]
        self.inverse = np.empty(n, dtype=np.int64)
        self.inverse[self.order] = np.arange(n)
        self.bytes = sum(x.nbytes for x in (self.h, self.a, self.d0, self.b1, self.s1,
                                           self.video, self.local, self.order, self.inverse, self.sorted_b1))

    def canonical(self, video, local):
        require(video in self.starts, '正常参照不属于当前划分')
        start, end = self.starts[video]
        require(0 <= local < end - start, '正常参照片段越界')
        return start + local

    def state(self, z, protected=False):
        gain = np.zeros_like(self.b1)
        if z is not None:
            require(z.shape == (2, 16) and np.isfinite(z).all(), '查询尺度2中心异常')
            for start in range(0, len(gain), CONFIG['feature_block']):
                end = min(len(gain), start + CONFIG['feature_block'])
                diff = z[None, None] - self.h[:, start:end, None, :]
                radius = np.minimum(self.d0[:, start:end], np.linalg.norm(diff, axis=-1).min(-1))
                gain[start:end] = (self.a[:, start:end] * (self.d0[:, start:end] - radius)).mean(0)
        raw = self.s1 - gain
        score = r.score_repair(self.b1, raw) if protected else raw
        require(np.isfinite(score).all() and np.all(gain >= 0), '正常库联合评分异常')
        return {'score': score, 'gain': self.b1 - score, 'scale2_gain': gain,
                'tree': v.RangeMaximum(score, self.order), 'bank': self,
                'z': None if z is None else z.copy(), 'protected': protected}
