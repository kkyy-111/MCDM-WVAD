"""Selected normal-reference training definitions."""

class RangeMaximum:
    """Exact dynamic range max. A score tie selects the lowest canonical ID.

    Leaves follow teacher-score order; IDs retain canonical video/local order.
    No anchor-by-normal score matrix or pair-edge expansion is allocated.
    """
    def __init__(self, scores, teacher_order):
        scores = np.asarray(scores, dtype=np.float64)
        order = np.asarray(teacher_order, dtype=np.int64)
        require(scores.ndim == 1 and len(scores) > 0 and np.isfinite(scores).all() and
                order.shape == scores.shape and np.array_equal(np.sort(order), np.arange(len(scores))),
                '区间最大值输入异常')
        self.n = len(scores)
        self.scores = np.r_[scores, -np.inf]
        self.size = 1 << (self.n - 1).bit_length()
        self.tree = np.full(2 * self.size, self.n, dtype=np.int64)
        self.tree[self.size:self.size + self.n] = order
        width = self.size // 2
        while width:
            left = self.tree[2 * width:4 * width:2]
            right = self.tree[2 * width + 1:4 * width:2]
            self.tree[width:2 * width] = self.better(left, right)
            width //= 2

    def better(self, left, right):
        sl, sr = self.scores[left], self.scores[right]
        return np.where((sl > sr) | ((sl == sr) & (left < right)), left, right)

    def query(self, lower, upper):
        lo = np.asarray(lower)
        hi = np.asarray(upper)
        require(np.issubdtype(lo.dtype, np.integer) and np.issubdtype(hi.dtype, np.integer) and
                lo.shape == hi.shape and lo.ndim == 1 and np.all((0 <= lo) & (lo <= hi) & (hi <= self.n)),
                '区间查询边界异常')
        lo, hi = lo.astype(np.int64) + self.size, hi.astype(np.int64) + self.size
        answer = np.full(len(lo), self.n, dtype=np.int64)
        while np.any(lo < hi):
            active = lo < hi
            left = active & ((lo & 1) == 1)
            right = active & ((hi & 1) == 1)
            answer[left] = self.better(answer[left], self.tree[lo[left]])
            hi[right] -= 1
            answer[right] = self.better(answer[right], self.tree[hi[right]])
            lo[left] += 1
            lo //= 2
            hi //= 2
        return answer


class NormalBank:
    """Only scale1 normal features are retained, in canonical order, float64."""
    def __init__(self, data, split):
        self.data, self.split = data, split
        ids = data.ids(split, 0)
        require(ids, '缺少正常视频: ' + split)
        lengths = [len(data.get_row(i)['b1']) for i in ids]
        offsets = np.r_[0, np.cumsum(lengths)]
        n = int(offsets[-1])
        self.h = np.empty((5, n, 32), dtype=np.float64)
        self.a = np.empty((5, n), dtype=np.float64)
        self.d0 = np.empty((5, n), dtype=np.float64)
        self.b1 = np.empty(n, dtype=np.float64)
        self.video = np.empty(n, dtype=np.int64)
        self.local = np.empty(n, dtype=np.int64)
        self.starts = {}
        for j, i in enumerate(ids):
            row = data.get_row(i)
            start, end = int(offsets[j]), int(offsets[j + 1])
            self.starts[i] = (start, end)
            self.h[:, start:end] = row['h'][0]
            self.a[:, start:end] = row['a']
            self.d0[:, start:end] = row['d0'][0]
            self.b1[start:end] = row['b1']
            self.video[start:end] = i
            self.local[start:end] = np.arange(end - start)
        self.order = np.argsort(self.b1, kind='stable')
        self.sorted_b1 = self.b1[self.order]
        self.inverse = np.empty(n, dtype=np.int64)
        self.inverse[self.order] = np.arange(n)
        require(np.isfinite(self.b1).all() and np.all(self.b1 >= 0), '正常教师分数异常')
        self.bytes = int(sum(x.nbytes for x in (self.h, self.a, self.d0, self.b1,
                          self.video, self.local, self.order, self.inverse, self.sorted_b1)))

    def canonical(self, video, local):
        require(video in self.starts, '正常参照不属于当前划分')
        start, end = self.starts[video]
        require(0 <= local < end - start, '正常参照片段越界')
        return start + local

    def state(self, z):
        require(np.shape(z) == (2, 32) and np.isfinite(z).all(), '查询中心异常')
        gain = np.empty(len(self.b1), dtype=np.float64)
        for start in range(0, len(gain), CONFIG['normal_score_block']):
            end = min(len(gain), start + CONFIG['normal_score_block'])
            diff = z[None, None] - self.h[:, start:end, None, :]
            dist = np.linalg.norm(diff, axis=-1)
            radius = np.minimum(self.d0[:, start:end], dist.min(-1))
            gain[start:end] = (self.a[:, start:end] * (self.d0[:, start:end] - radius)).mean(0)
        scores = self.b1 - gain
        require(np.isfinite(scores).all() and np.all(gain >= 0), '正常库评分异常')
        return {'score': scores, 'gain': gain, 'tree': RangeMaximum(scores, self.order), 'z': z.copy(), 'bank': self}

    def verify_scores(self, z, state):
        c = load_core()
        for i, (start, end) in self.starts.items():
            ev = c.evaluate(self.data.get_row(i), z)
            require(np.array_equal(ev['score'], state['score'][start:end]) and
                    np.array_equal(ev['gain'], state['gain'][start:end]),
                    '正常库分块评分未精确复现v26: ' + str(i))


class Pool:
    def __init__(self, data, split, bank):
        c = load_core()
        near, by_video, support = c.mine_pairs(data, split, OPTIMIZATION['max_relative_teacher_gap'])
        self.near, self.by_video, self.support, self.bank = near, by_video, support, bank
        self.anchor_by_video = defaultdict(list)
        self.a_video = np.array([p['a_video'] for p in near], dtype=np.int64)
        self.a_local = np.array([p['a_local'] for p in near], dtype=np.int64)
        self.teacher = np.array([data.get_row(p['a_video'])['b1'][p['a_local']] for p in near])
        self.old = np.array([bank.canonical(p['n_video'], p['n_local']) for p in near], dtype=np.int64)
        self.upper = np.searchsorted(bank.sorted_b1, self.teacher, side='left')
        # Exact floating predicate used by v26, rather than rounding 0.9*B(a).
        lo = np.zeros(len(near), dtype=np.int64)
        hi = self.upper.copy()
        while np.any(lo < hi):
            active = lo < hi
            mid = (lo[active] + hi[active]) // 2
            ok = ((self.teacher[active] - bank.sorted_b1[mid]) / self.teacher[active]
                  <= OPTIMIZATION['max_relative_teacher_gap'])
            indices = np.flatnonzero(active)
            hi[indices[ok]] = mid[ok]
            lo[indices[~ok]] = mid[~ok] + 1
        self.lower = lo
        self.margin = self.teacher - bank.b1[self.old]
        positions = bank.inverse[self.old]
        require(np.all(self.teacher > 0) and np.all(self.margin > 0) and
                np.all((self.lower <= positions) & (positions < self.upper)),
                '完整候选范围丢失v26原正常参照')
        for a, p in enumerate(near):
            self.anchor_by_video[p['a_video']].append(a)
        self.anchor_by_video = {i: np.array(a, dtype=np.int64) for i, a in self.anchor_by_video.items()}
        self.weights = np.array([1 / (len(by_video) * len(by_video[p['a_video']])) for p in near])
        require(not near or math.isclose(float(self.weights.sum()), 1., abs_tol=1e-12), '锚点权重未归一化')

    def winners(self, state, anchor_ids=None):
        ids = np.arange(len(self.near)) if anchor_ids is None else anchor_ids
        result = state['tree'].query(self.lower[ids], self.upper[ids])
        require(np.all(result < len(self.bank.b1)), '合格锚点的完整候选范围为空')
        return result

    def columns(self):
        return {'a_video': self.a_video, 'a_local': self.a_local, 'teacher': self.teacher,
                'old_normal_canonical': self.old, 'fixed_margin': self.margin,
                'range_lower': self.lower, 'range_upper': self.upper,
                'normal_video': self.bank.video, 'normal_local': self.bank.local,
                'normal_teacher': self.bank.b1, 'normal_teacher_order': self.bank.order}

    def save(self, path):
        with Path(path).with_suffix('.npz.tmp').open('wb') as stream:
            np.savez_compressed(stream, **self.columns())
        Path(path).with_suffix('.npz.tmp').replace(path)

    def verify_saved(self, path):
        with np.load(path, allow_pickle=False) as saved:
            expected = self.columns()
            require(set(saved.files) == set(expected), '完整候选文件字段已改变')
            for key, value in expected.items():
                actual = saved[key]
                require(actual.dtype == value.dtype and np.array_equal(actual, value),
                        '完整候选文件与当前固定教师范围不同: ' + key)


def hard_order_loss(a_id, pool, z, get_row, state, evaluated=None):
    c = load_core()
    require(state['bank'] is pool.bank and np.array_equal(z, state['z']),
            '正常参照分数来自不同候选库或旧中心；必须每步刷新')
    evaluated = {} if evaluated is None else evaluated
    def ev(i):
        if i not in evaluated:
            evaluated[i] = c.evaluate(get_row(i), z)
        return evaluated[i]
    ids = pool.anchor_by_video[a_id]
    ai = pool.a_local[ids]
    chosen = pool.winners(state, ids)
    aa = ev(a_id)
    # Algebraically S(n*) - S(a) + m0, without subtracting large B(a).
    # If n*=n0, this is exactly the original v26 gain difference.
    violation = aa['gain'][ai] - state['gain'][chosen] + (pool.bank.b1[chosen] - pool.bank.b1[pool.old[ids]])
    active = (violation > 0).astype(float) / len(ids)
    coeff_a = np.zeros_like(aa['score'])
    np.add.at(coeff_a, ai, -active)
    gradient = c.grad_from_coeff(get_row(a_id), aa, coeff_a)
    coeffs = {}
    for chosen_id, value in zip(chosen, active):
        if value == 0:
            continue
        i, t = int(pool.bank.video[chosen_id]), int(pool.bank.local[chosen_id])
        if i not in coeffs:
            coeffs[i] = np.zeros_like(ev(i)['score'])
        require(ev(i)['gain'][t] == state['gain'][chosen_id], '当前难例与正常库评分不同')
        coeffs[i][t] += value
    for i, coeff in coeffs.items():
        gradient += c.grad_from_coeff(get_row(i), ev(i), coeff)
    return float(np.maximum(violation, 0).mean()), gradient
