"""Selected normal-reference training definitions."""

def bounds(values):
    return 64*np.finfo(float).eps*np.maximum(1., np.abs(values))


def least_norm(A, b):
    A, b = np.asarray(A, dtype=float), np.asarray(b, dtype=float)
    if A.ndim != 2 or b.shape != (len(A),) or len(A) > 5 or not np.isfinite(A).all() or not np.isfinite(b).all():
        raise ValueError('Tiny correction QP shape/nonfinite error')
    if not len(A):
        return np.zeros(A.shape[1]), {'supported': True, 'faces_examined': 1, 'linear_violation': 0.}
    tol = 2e-11*max(1., float(np.abs(b).max()))
    solutions, faces = [], 0
    for count in range(len(A)+1):
        for face in itertools.combinations(range(len(A)), count):
            faces += 1; multipliers = np.zeros(len(A))
            if face:
                active = A[list(face)]; rhs = -b[list(face)]
                values = np.linalg.lstsq(active@active.T, rhs, rcond=1e-12)[0]
                if np.max(np.abs(active@active.T@values-rhs)) > tol or np.min(values) < -tol:
                    continue
                multipliers[list(face)] = np.maximum(values, 0.)
            r = -A.T@multipliers
            violation = A@r-b
            if np.max(violation) > tol or np.max(np.abs(multipliers*violation)) > tol*max(1., float(np.linalg.norm(multipliers))):
                continue
            solutions.append((float(r@r), r, multipliers, violation))
    if not solutions:
        return np.zeros(A.shape[1]), {'supported': False, 'reason': 'linear_restoration_not_certified', 'faces_examined': faces}
    norm2, result, dual, violation = min(solutions, key=lambda item: item[0])
    return result, {'supported': True, 'faces_examined': faces, 'largest_linear_system': len(A),
                    'correction_norm': float(np.sqrt(norm2)), 'linear_violation': float(max(0., violation.max())),
                    'dual': dual.tolist()}


def correction(values, gradients, cap):
    values, gradients, cap = np.asarray(values), np.asarray(gradients), np.asarray(cap)
    if values.shape != cap.shape or gradients.shape != (len(values), 2, 16):
        raise ValueError('Nonlinear restoration input shape')
    flat = gradients.reshape(len(values), -1); norms = np.linalg.norm(flat, axis=1)
    nonzero = norms > 1e-14
    if np.any(values[~nonzero] > cap[~nonzero]+bounds(cap[~nonzero])):
        return np.zeros((2, 16)), {'supported': False, 'reason': 'violated_guard_has_zero_chosen_gradient'}
    A = flat[nonzero]/norms[nonzero, None]
    rhs = (cap[nonzero]-values[nonzero])/norms[nonzero]
    result, certificate = least_norm(A, rhs)
    certificate['guard_nonzero_ids'] = np.flatnonzero(nonzero).tolist()
    return result.reshape(2, 16), certificate


def valid_guards(values, previous, baseline):
    return bool(np.all(values <= previous+bounds(previous)) and np.all(values <= baseline+bounds(baseline)))


def fit(data, old_pool, selected, initial, radius, a, t, coverage, config, say):
    evaluations = [0]
    def objective(point, gradients=True):
        evaluations[0] += 1
        return t.objective(data, old_pool, point, gradients=gradients)
    z = initial.copy(); baseline = objective(initial, gradients=False)[0]
    first_cover = coverage(data, selected, z, False)[0]
    records, reason = [], 'fixed_accepted_step_budget_completed'
    for step in range(1, config['max_accepted_steps']+1):
        if evaluations[0] >= config['max_fit_objective_evaluations']-1:
            reason = 'fixed_training_objective_evaluation_budget_exhausted'; break
        previous, guards, _ = objective(z)
        previous_cover, gradient = coverage(data, selected, z)
        direction, direction_certificate = a.projected_direction(gradient, guards)
        say({'stage': 'soc_fit', 'step': step, 'status': 'started', 'GT_arrays_loaded': False})
        if not direction_certificate['supported'] or radius <= 0:
            reason = direction_certificate.get('reason', 'zero_radius') if radius > 0 else 'zero_radius'
            records.append({'step': step, 'accepted': False, 'reason': reason, 'direction_certificate': direction_certificate})
            break
        cap = np.minimum(previous, baseline)
        trials, accepted = [], False
        for backtrack in range(config['max_backtracks']):
            length = radius/config['max_accepted_steps']/(2**backtrack)
            trial_z = z+length*direction; correction_total = np.zeros_like(z)
            item = {'backtrack': backtrack, 'step_length': length, 'corrections': []}
            for attempt in range(config['max_soc_corrections']+1):
                if evaluations[0] >= config['max_fit_objective_evaluations']-1:
                    item.update(accepted=False, reason='fixed_training_objective_evaluation_budget_exhausted'); break
                values, trial_gradients, _ = objective(trial_z)
                cover = coverage(data, selected, trial_z, False)[0]
                inside = np.linalg.norm(trial_z-initial) <= radius+64*np.finfo(float).eps*max(1., radius)
                guards_ok = valid_guards(values, previous, baseline)
                target_ok = cover < previous_cover-bounds(previous_cover)
                if inside and guards_ok and target_ok:
                    item.update(accepted=True, coverage=cover, guards=values.tolist(),
                                correction_iterations=attempt, correction_norm=float(np.linalg.norm(correction_total)))
                    z = trial_z; accepted = True; break
                if attempt == config['max_soc_corrections'] or guards_ok or not inside:
                    item.update(accepted=False, coverage=cover, guards=values.tolist(),
                                inside=bool(inside), guards_ok=guards_ok, target_ok=bool(target_ok)); break
                delta, cert = correction(values, trial_gradients, cap)
                item['corrections'].append(cert)
                if not cert['supported']:
                    item.update(accepted=False, reason=cert['reason']); break
                correction_total += delta
                if np.linalg.norm(correction_total) > config['max_correction_to_tangent_ratio']*length:
                    item.update(accepted=False, reason='correction_too_large_for_local_SOC'); break
                if np.linalg.norm(delta) <= 8*np.finfo(float).eps*max(1., float(np.linalg.norm(trial_z))):
                    item.update(accepted=False, reason='correction_below_roundoff_resolution'); break
                trial_z = trial_z+delta
            trials.append(item)
            if accepted or evaluations[0] >= config['max_fit_objective_evaluations']-1: break
        records.append({'step': step, 'accepted': accepted, 'coverage_before': previous_cover,
                        'guards_before': previous.tolist(), 'direction_certificate': direction_certificate, 'trials': trials})
        say({'stage': 'soc_fit', 'step': step, 'accepted': accepted, 'backtracks': len(trials)-1,
             'SOC_attempts': sum(len(x['corrections']) for x in trials), 'GT_arrays_loaded': False})
        if not accepted:
            reason = 'fixed_training_objective_evaluation_budget_exhausted' if evaluations[0] >= config['max_fit_objective_evaluations']-1 else 'no_finite_straight_or_corrected_step_passed_original_guards'
            break
    final, _, details = objective(z, gradients=False)
    final_cover = coverage(data, selected, z, False)[0]
    if not valid_guards(final, baseline, baseline) or np.linalg.norm(z-initial) > radius+64*np.finfo(float).eps*max(1., radius):
        raise ValueError('Final original protection/trust-radius check failed')
    return z, {'accepted_steps': sum(bool(x['accepted']) for x in records), 'stop_reason': reason,
               'fit_objective_evaluations': evaluations[0], 'fit_objective_evaluation_budget': config['max_fit_objective_evaluations'],
               'initial_coverage': first_cover, 'final_coverage': final_cover,
               'coverage_decreased': bool(final_cover < first_cover-bounds(first_cover)),
               'baseline_guards': baseline.tolist(), 'final_guards': final.tolist(), 'final_guard_details': details,
               'original_five_training_guards_verified': True, 'center_displacement': float(np.linalg.norm(z-initial)),
               'trust_radius': radius, 'records': records,
               'accepted_steps_using_SOC': sum(bool(x['accepted']) and x['trials'][-1].get('correction_iterations', 0) > 0 for x in records),
               'Maratos_effect_not_assumed_diagnosed': True, 'all_training_protections_are_aggregate_proxies': True}
