"""AS2W side-by-side replay with independent finite-cylinder and rolling diagnostics."""

import numpy as np

from anytask.tasks.parkour import stairs_implicit as base
from anytask.tasks.parkour import stairs_walk_viz as common
from anytask.tasks.parkour.stairs_roll import OUT
from anytask.tasks.parkour.stairs_roll_check import wheels


def measure(r, tr):
    signals = wheels(r, tr)
    # No loaded sample may be counted as support unless geometrically verified.
    adjusted = dict(tr)
    adjusted.update(gap=signals['gap'], contact=signals['contact'])
    stats, rows = common.diagnostics(r, adjusted)
    counts = (signals['contact'] >= 0).sum(axis=1)
    stats.update(
        duration_by_wheel_count_s=[np.diff(tr['t'])[counts[:-1] == k].sum() for k in range(5)],
        tread_ids=[np.unique(leg[leg >= 0]).tolist() for leg in signals['contact'].T],
        rolling_pct=100 * signals['ratio'],
        rolling_m=signals['roll'][-1].mean(),
        wheel_distances_m=signals['roll'][-1].tolist(),
        slip_mps=signals['peak_slip'],
    )
    data = np.column_stack([rows, signals['spin'], signals['roll'], signals['speed'], signals['vx']])
    return stats, data.round(6).tolist()


def page(r):
    for path, name in [(base.OUT / 'as2w', 'original'), (OUT, 'walk')]:
        with np.load(path / 'trajectory_250hz.npz') as tr:
            np.savez_compressed(OUT / (name + '_wheels.npz'), t=tr['t'], **wheels(r, tr))
    common.page(r, OUT, measure)


if __name__ == '__main__':
    r = base.robot('as2w')
    for path, name in [(base.OUT / 'as2w', 'original'), (OUT, 'walk')]:
        common.movie(r, dict(np.load(path / 'trajectory_250hz.npz')), OUT / (name + '.mp4'))
    page(r)
