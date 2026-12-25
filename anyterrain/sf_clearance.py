"""Between-knot clearance for the Tron2 SF sole on rough terrain."""

import casadi as ca
import numpy as np

from .pair_bounds import envelope


def sole_samples():
    """Return left-foot sphere centres and sampled capsule axes in MJCF order."""
    spheres = [(0.110, -0.010), (0.110, -0.069), (-0.075, -0.017), (-0.075, -0.068)]
    for x, y in spheres:
        yield np.array([[x], [y], [-0.06874]]), 0.005
    for y in (-0.022, -0.060):
        x = np.linspace(-0.065, 0.100, 17)
        yield np.vstack([x, np.full_like(x, y), np.full_like(x, -0.06374)]), 0.010


def cubic_weights(s):
    return np.array([(1 - s) ** 3, 4 - 6 * s * s + 3 * s**3, 1 + 3 * s + 3 * s * s - 3 * s**3, s**3]) / 6


def add_clearance(opt, r, t, fn, U, seed):
    """Select near-ground samples from the seed, then constrain the live full-body spline."""
    u = ca.SX.sym('u', r.nv)
    q = fn(u, 0, 0, 0)[0]
    R, _, centers = r.tree.sx_frames_fk(q)
    weights = cubic_weights(np.arange(8) / 8)
    samples = np.lib.stride_tricks.sliding_window_view(seed['U'], 4, axis=1) @ weights
    query, _, _ = envelope(t)
    for i, foot in enumerate(r.ee):
        rot = R[r.tree.frames[foot.frame].parent_joint]
        center = centers[foot.frame]
        a = ca.SX.sym('a', 3)
        point = ca.Function('point', [u, a], [center + rot @ a])
        for local, radius in sole_samples():
            local[1] *= (-1) ** i
            fk = ca.Function('sole', [u], [rot @ local + ca.repmat(center, 1, local.shape[1])])
            xyz = np.asarray(fk(samples.reshape(r.nv, -1))).T.reshape(*samples.shape[1:], -1, 3)
            height, normal = query(xyz)
            gap = (xyz[..., 2] - height) * normal[..., 2] - radius
            # One closest point per primitive and instant, regardless of its load.
            rows, cols = np.nonzero(gap.min(axis=2) < 0.00025)
            if not len(rows):
                continue
            j = gap[rows, cols].argmin(axis=1)

            def clear(l, b, h, d, basis, location, point=point, rad=radius):
                pos = point(ca.horzcat(l, b, h, d) @ basis, location)
                z, normal = t.spline(pos[:2])
                return [((pos[2] - z) * normal[2], rad + 0.00016, np.inf)]

            opt.subject_to(clear, [U[:, rows + k] for k in range(4)], params=[weights[:, cols], local[:, j]])
