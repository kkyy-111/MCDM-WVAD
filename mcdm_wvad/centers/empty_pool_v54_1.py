"""Explicit zero contribution for a fixed EMPTY teacher eligibility set.

The nonempty path delegates to the original v29 scheduling function unchanged.
No wider score band, fabricated reference, or ranking gradient is introduced.
"""
import numpy as np

POLICY = {'version': 'v54.1', 'eligibility_gap_unchanged': 0.1,
    'empty_fixed_teacher_set': 'ranking loss and gradient exactly zero',
    'nonempty_teacher_set': 'original v29 schedule and ranking objective unchanged',
    'normal_and_weak_retention_training': 'unchanged',
    'ranking_mechanism_claimed_active_if_empty': False}


def install(maths):
    original = maths.d.schedules

    def schedules(data, pool):
        if pool.by_video:
            return original(data, pool)
        config = maths.d.CONFIG
        steps, batch = config['steps'], config['batch_videos']
        normal, anomaly = data.ids('train', 0), data.ids('train', 1)
        if not normal or not anomaly or pool.near:
            raise ValueError('Empty-pool extension requires both classes and zero eligible pairs')
        rng = np.random.default_rng(config['seed'])
        result = {k: np.empty((steps, batch), dtype=np.int64) for k in ('normal', 'anomaly')}
        for step in range(steps):
            for key, ids in (('normal', normal), ('anomaly', anomaly)):
                result[key][step] = rng.choice(ids, batch, replace=len(ids) < batch)
        result.update(ranking_old=np.empty((steps, 0), dtype=np.int64),
                      ranking_new=np.empty((steps, 0), dtype=np.int64),
                      eligible=np.empty(0, dtype=np.int64))
        return result

    maths.d.schedules = schedules
    return maths
