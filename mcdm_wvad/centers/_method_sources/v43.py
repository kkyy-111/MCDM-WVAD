"""Selected normal-reference training definitions."""

CONFIG = {'version': 'v43.0', 'warm_start': 'exact frozen v38 final scale2 centers',
          'changed': 'source-matched normal segment selection for the SAME AUX-only squared-distance objective',
          'network_BN_scale1_classifier': 'frozen', 'scale2_AUX_count': 2, 'trainable_scalars_per_arm': 32,
          'score': 'unchanged v38: T_v32-max(Delta2-0.05*B1,0)',
          'train_scope': 'existing normal training top10 cache only; NOT full normal videos',
          'difficulty': 'frozen v38 mean nearest-radius source-excluded normal-reference percentile>=.9',
          'reference': 'same source/video/segment-balanced weighted midrank as v40/v41; normal labels define normal truth',
          'matching': 'each eligible source: equal selected counts and equal total weight; uniform without replacement within SAME source',
          'control_can_contain_hard_samples': True, 'coverage_weights': 'equal source mass, equal selected-segment mass inside source',
          'uniform_seed': 43001, 'min_hard_sources': 2,
          'guards': 'all five exact frozen v38 full-training quantities nonincrease vs baseline AND previous step',
          'strict_decrease_target': 'selected AUX-only mean squared distance, NOT old ranking loss',
          'direction': 'v40 tiny projected steepest target direction under five nonpositive guard derivatives; exact finite acceptance',
          'max_accepted_steps': 20, 'max_backtracks': 16,
          'radius': 'v38 trust_radius function applied once to frozen v38 final centers; same fixed radius both arms',
          'startup_bound': 'Delta2(z0)+mean(a)*R <= .05*B1 certifies zero final S2 correction throughout the ball (outward roundoff margin)',
          'startup_stops': ['fewer_than_two_hard_sources', 'no_actual_sampling_contrast', 'all_hard_support_certified_inactive'],
          'planned_optimizer_runs_max': 2, 'network_forward_runs': 0,
          'candidate_selection': 'final accepted point of fixed budget for BOTH arms; no winner selection from formal labels',
          'formal_GT_for_fit_or_selection': False, 'development_for_fit_or_selection': False,
          'metric_definition': 'frame ROC AUC*100; AP=trapezoidal auc(recall,precision)*100; 16 frames per segment',
          'formal_evaluation': 'one joint evaluation after BOTH full score arrays are frozen',
          'formal_history_is_exploratory': True, 'independent_generalization_validated': False,
          'metric_roundoff_pp': 1e-10, 'separate_repeat_transfer_experiment_required': False}


def mean_nearest_radius(row, z):
    distance = np.linalg.norm(row['h'][1][:, :, None]-z[None, None], axis=-1)
    return np.minimum(row['d0'][1], distance.min(-1)).mean(0)


def activation_certificate(raw, average_a, B, radius):
    upper = raw+average_a*radius
    margin = 256*np.finfo(float).eps*(1+np.abs(raw)+np.abs(average_a*radius)+np.abs(.05*B))
    # Conservative expansion: equality / near equality is left UNCERTIFIED.
    return upper+margin < .05*B, upper, margin


def build_normal_pools(data, z, a, t):
    records, radii = [], {}
    for i in data.ids('train', 0):
        radii[i] = mean_nearest_radius(data.get_row(i), z)
        records.append((data.rows[i]['source'], radii[i]))
    reference = a.WeightedReference(records)
    radius = t.trust_radius(z)
    all_by_source, hard_by_source = defaultdict(list), defaultdict(list)
    percentiles, certified, upper_bounds = {}, {}, {}
    for i in data.ids('train', 0):
        row, source = data.get_row(i), data.rows[i]['source']
        pm = reference.percentile(source, radii[i]); percentiles[i] = pm
        ev = t.forward_all(row, z)[0]
        blocked, upper, margin = activation_certificate(ev['scale2_gain'], row['a'].mean(0), row['b1'], radius)
        certified[i], upper_bounds[i] = blocked, upper
        for j in range(len(pm)):
            all_by_source[source].append((i, j))
            if pm[j] >= .9:
                hard_by_source[source].append((i, j))
    rng = np.random.default_rng(CONFIG['uniform_seed'])
    selected = {arm: [] for arm in ARMS}; by_source = []
    for source in sorted(hard_by_source):
        hard, full = hard_by_source[source], all_by_source[source]
        indices = sorted(rng.choice(len(full), len(hard), replace=False).tolist())
        uniform = [full[j] for j in indices]
        for arm, pairs in (('uniform_normal', uniform), ('hard_normal', hard)):
            for i, j in pairs:
                selected[arm].append((i, j, 1./(len(hard_by_source)*len(pairs))))
        by_source.append({'source': source, 'available_normal_segments': len(full), 'hard_segments': len(hard),
                          'uniform_selected_segments': len(uniform), 'uniform_hard_segments': sum(percentiles[i][j] >= .9 for i, j in uniform),
                          'symmetric_difference_segments': len(set(hard)^set(uniform)),
                          'hard_segments_certified_inactive': sum(bool(certified[i][j]) for i, j in hard)})
    pools = {}
    for arm, pairs in selected.items():
        pools[arm] = {'video': np.asarray([x[0] for x in pairs], dtype=np.int64),
                      'local': np.asarray([x[1] for x in pairs], dtype=np.int64),
                      'weights': np.asarray([x[2] for x in pairs], dtype=float)}
        if pairs:
            require(abs(float(pools[arm]['weights'].sum())-1.) < 1e-12, '来源权重未闭合')
    hard_count = len(selected['hard_normal']); hard_sources = len(hard_by_source)
    blocked_count = sum(x['hard_segments_certified_inactive'] for x in by_source)
    contrast = sum(x['symmetric_difference_segments'] for x in by_source)
    reason = None
    if hard_sources < CONFIG['min_hard_sources']:
        reason = 'fewer_than_two_hard_sources'
    elif contrast == 0:
        reason = 'no_actual_sampling_contrast'
    elif hard_count == blocked_count:
        reason = 'all_hard_support_certified_inactive'
    report = {'status': 'complete', 'proceed_to_fit': reason is None, 'stop_reason': reason,
              'training_scope': CONFIG['train_scope'], 'normal_reference_sources': reference.sources,
              'hard_sources': hard_sources, 'selected_segments_per_arm': hard_count,
              'hard_segments_certified_inactive': blocked_count, 'hard_segments_not_certified_inactive': hard_count-blocked_count,
              'sampling_symmetric_difference_segments': contrast,
              'uniform_selected_hard_fraction': sum(x['uniform_hard_segments'] for x in by_source)/hard_count if hard_count else None,
              'trust_radius': radius, 'matching_by_source': by_source,
              'source_count_and_weight_matching_verified': all(x['hard_segments'] == x['uniform_selected_segments'] for x in by_source),
              'same_video_matching_claimed': False,
              'normal_labels_are_known_video_labels': True, 'background_transfer_proven': False,
              'bound_pass_is_only_necessary_not_sufficient': True, 'new_optimizer_runs': 0, 'network_forward_runs': 0,
              'formal_or_development_features_loaded': False, 'formal_GT_arrays_loaded': False,
              'source_exclusion_is_not_model_cross_fitting': True,
              'scope_limitation': 'Effect of hard selection conditional on eligible normal sources; uniform control may include hard samples.'}
    geometry = {}
    for key, mapping in (('percentile', percentiles), ('certified_inactive', certified), ('upper_gain', upper_bounds)):
        for i, value in mapping.items():
            geometry[key+'_'+str(i)] = value
    return pools, report, geometry, reference


def coverage_objective(data, pool, z, gradients=True):
    value, gradient = 0., np.zeros((2, 16))
    by_video = defaultdict(list)
    for row_index, (i, local, weight) in enumerate(zip(pool['video'], pool['local'], pool['weights'])):
        by_video[int(i)].append((int(local), float(weight)))
    for i, selected in by_video.items():
        require(data.rows[i]['split'] == 'train' and data.rows[i]['label'] == 0, '覆盖目标必须来自训练正常视频')
        row = data.get_row(i)
        for start in range(0, len(selected), 512):
            part = selected[start:start+512]
            ix = np.asarray([x[0] for x in part]); weights = np.asarray([x[1] for x in part])
            diff = z[None, None]-row['h'][1][:, ix, None]
            squared = np.sum(diff*diff, axis=-1)
            winner = squared.argmin(-1)
            minimum = np.take_along_axis(squared, winner[..., None], -1)[..., 0]
            value += float(np.sum(minimum*weights[None]/5))
            if gradients:
                for k in range(2):
                    gradient[k] += np.sum(diff[:, :, k]*(2*weights[None]*(winner == k)/5)[..., None], axis=(0, 1))
    require(math.isfinite(value) and np.isfinite(gradient).all(), '覆盖目标非有限')
    return value, gradient
