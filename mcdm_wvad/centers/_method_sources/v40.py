"""Selected normal-reference training definitions."""

CONFIG = {
    'version': VERSION, 'new_fits': 0, 'network_forward_runs': 0,
    'formal_GT_loaded': False, 'development_feature_arrays_loaded': False,
    'training_scope': 'frozen v25.6 train top10 only; outside-top10 unavailable',
    'normal_reference': 'frozen v38 nearest-prototype radius; source/video/segment balanced midrank ECDF',
    'reference_exclusion': 'exclude query source from normal reference; frozen model is NOT source-cross-fitted',
    'probe_background': 'mean-radius percentile<=.1 and all five crop-radius percentiles<=.5',
    'probe_event': 'mean-radius percentile>=.9 and all five crop-radius percentiles>=.5',
    'probe_labels': 'normal-like/event-like only; semantic purity unknown',
    'pair_rule': 'one highest-B1 event and one highest-B1 background per eligible weak-A video; '
                 'one cyclic cross-source event per background; canonical tie priority',
    'pair_weight': 'equal background-source mass; equal pair mass within source',
    'probe_loss': 'weighted softplus((F_background-F_event)/max(B1_event,B1_background,1e-12))',
    'projection': 'Euclidean projected steepest direction under nonpositive derivatives of named old losses',
    'finite_probe': 'single step 1e-6*max(1,norm(z)) per certified diagnostic direction; never accepted as a fit',
    'selector_frozen_during_probes': True, 'hyperparameter_search': False,
    'automatic_training_enabled': False,
    'metric_definition': 'historical AUC=ROC area*100; AP=auc(recall,precision)*100; no new metrics in this audit'}


class WeightedReference:
    """Python bisect, source-balanced weighted midranks with exact source exclusion."""
    def __init__(self, records):
        require(records, '清洁正常参照为空')
        grouped = defaultdict(list)
        for source, values in records:
            values = np.asarray(values, dtype=float)
            require(values.ndim == 1 and len(values) and np.isfinite(values).all(), '正常参照半径异常')
            grouped[str(source)].append(values.tolist())
        self.sources = len(grouped); self.by_source = {}; all_pairs = []
        for source, videos in grouped.items():
            pairs = []
            for values in videos:
                weight = 1./(self.sources*len(videos)*len(values))
                pairs.extend((float(x), weight) for x in values)
            self.by_source[source] = self.sorted_prefix(pairs); all_pairs.extend(pairs)
        self.global_reference = self.sorted_prefix(all_pairs)

    @staticmethod
    def sorted_prefix(pairs):
        pairs.sort(key=lambda item: item[0]); values, prefix = [], [0.]
        for value, weight in pairs:
            values.append(value); prefix.append(prefix[-1]+weight)
        return values, prefix

    @staticmethod
    def mid_mass(reference, value):
        values, prefix = reference
        lo, hi = bisect.bisect_left(values, value), bisect.bisect_right(values, value)
        return .5*(prefix[lo]+prefix[hi])

    def percentile(self, source, values):
        own = self.by_source.get(str(source)); reference = self.global_reference
        denominator = reference[1][-1]-(own[1][-1] if own is not None else 0.)
        require(denominator > 1e-12, '排除自身来源后没有清洁正常参照；不能进行来源排除探针')
        result = []
        for x in np.asarray(values, dtype=float).ravel().tolist():
            mass = self.mid_mass(reference, x)-(self.mid_mass(own, x) if own is not None else 0.)
            value = mass/denominator
            require(-1e-9 <= value <= 1+1e-9, '来源排除百分位计算异常')
            result.append(min(1., max(0., value)))
        return np.asarray(result).reshape(np.shape(values))


def projected_direction(target, guards):
    """Small active-set projection: min .5||d+unit(g)||² s.t. unit(G)d<=0.

    KKT sufficient for this convex diagnostic QP. At most 32 faces / 5x5
    solves. A failure at these tolerances is NOT global model infeasibility.
    """
    target = np.asarray(target, dtype=float).ravel(); guards = np.asarray(guards, dtype=float).reshape(-1, len(target))
    require(np.isfinite(target).all() and np.isfinite(guards).all(), '投影梯度非有限')
    norm = float(np.linalg.norm(target)); norms = np.linalg.norm(guards, axis=1)
    if norm <= 1e-14:
        return np.zeros_like(target).reshape(2, 16), {'supported': False, 'reason': 'target_chosen_subgradient_zero'}
    g = target/norm; ids = np.flatnonzero(norms > 1e-14); A = guards[ids]/norms[ids, None]
    solutions = []; faces = 0
    for size in range(len(A)+1):
        for face in itertools.combinations(range(len(A)), size):
            faces += 1; lam = np.zeros(len(A))
            if face:
                sub = A[list(face)]; rhs = -sub@g
                answer = np.linalg.lstsq(sub@sub.T, rhs, rcond=1e-12)[0]
                if np.max(np.abs(sub@sub.T@answer-rhs)) > 2e-9 or np.min(answer) < -2e-9:
                    continue
                lam[list(face)] = np.maximum(answer, 0.)
            d = -g-A.T@lam; derivative = A@d
            if len(A) and (np.max(derivative) > 2e-9 or np.max(np.abs(lam*derivative)) > 2e-8):
                continue
            solutions.append((float(np.sum((d+g)**2)), d, lam, derivative))
    if not solutions:
        return np.zeros_like(target).reshape(2, 16), {'supported': False, 'reason': 'small_projection_numerically_uncertified', 'faces_examined': faces}
    _, d, lam, derivative = min(solutions, key=lambda x: x[0]); dn = float(np.linalg.norm(d))
    info = {'projection_norm': dn, 'target_unit_directional_derivative_before_normalization': float(g@d),
            'faces_examined': faces, 'largest_linear_system': len(A),
            'guard_nonzero_ids': ids.tolist(), 'dual_weights': lam.tolist(),
            'KKT_max_guard_violation': float(max(0., np.max(derivative))) if len(A) else 0.}
    if dn <= 1e-8 or float(g@d) >= -1e-10:
        return np.zeros_like(target).reshape(2, 16), {**info, 'supported': False, 'reason': 'no_certified_target_descent_at_recorded_tolerance'}
    direction = d/dn
    if len(A) and np.max(A@direction) > 2e-8:
        return np.zeros_like(target).reshape(2, 16), {**info, 'supported': False, 'reason': 'normalized_guard_derivative_uncertified'}
    info.update(supported=True, reason='local_target_descent_with_nonpositive_named_guard_derivatives',
                target_unit_directional_derivative=float(g@direction),
                guard_unit_directional_derivatives=(A@direction).tolist())
    return direction.reshape(2, 16), info
