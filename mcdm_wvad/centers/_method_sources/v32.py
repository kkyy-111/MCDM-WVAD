"""Selected normal-reference training definitions."""

CONFIG = {'version': VERSION, 'base': 'frozen v29 s1_balanced_coverage_candidate',
          'rho_inherited': 0.95, 'beta_fixed': BETA,
          'formula': 'Delta_new=max(B1-S_v29-0.05*B1,0); S_new=min(B1,S_v29+0.05*B1)',
          'implementation': 'stable addition to saved v29 score, clipped to saved B1; after five-crop product mean',
          'candidate_selection': 'one fixed beta=0.05; no threshold/center/checkpoint search',
          'new_training_runs': 0, 'network_forward_runs': 0, 'uses_v31': False,
          'formal_GT_used_for_candidate': False, 'metric_definition': d.POLICY['metric_definition'],
          'recall_edges': d.RECALL_EDGES.tolist(), 'feature_block': d.POLICY['feature_block']}


def score_repair(B, S, beta=BETA):
    """A label-free scalar proximal map. Inputs are never mutated.

Stable form preserves the stored S exactly at beta=0 and stored B when
restored. The subtraction expression is used for the decision, not for
subtracting the old score twice. beta is a test-only function argument;
the production CLI always uses the predeclared 0.05.
"""
    B, S = np.asarray(B, dtype=np.float64), np.asarray(S, dtype=np.float64)
    require(B.ndim == 1 and B.shape == S.shape and len(B) > 0 and
            np.isfinite(B).all() and np.isfinite(S).all() and np.all(B >= 0) and
            np.all(S <= B), 'B1/v29分数形状、有限性或单向降分条件不符')
    require(math.isfinite(beta) and 0 <= beta <= 1, '数学自检预算必须在[0,1]')
    if beta == 0:
        return S.copy()
    delta, budget = B - S, beta * B
    result = B.copy()
    active = delta > budget
    # Addition only on active entries also avoids overflow at very large B.
    result[active] = np.minimum(B[active], S[active] + budget[active])
    require(np.isfinite(result).all() and np.all(S <= result) and np.all(result <= B), '软阈值分数界检查失败')
    return result
