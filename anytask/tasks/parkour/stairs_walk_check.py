"""Independent checks on the continuous AS2 and AS2W meshes and the original stair geometry."""

import numpy as np
from scipy.spatial.transform import Rotation

from anytask.tasks.parkour import stairs_implicit as base
from anytask.tasks.parkour.stairs_viz import penetration
from anyto.math import eval_hermite_batch, eval_quad


def controls(left, middle, right):
    return np.stack([left, 2 * middle - 0.5 * (left + right), right])


def motion_bounds(b, h):
    """Per-interval upper bounds on rotation speed and foot-center acceleration."""
    a = b['A']
    ac = controls(a[:, :-1], b['Am'], a[:, 1:])
    # Integral of quadratic acceleration in Bernstein form.
    v0 = b['V'][:, :-1]
    vc = np.concatenate([v0[None], v0 + h / 3 * np.cumsum(ac, axis=0)])
    v, a = np.max(abs(vc), axis=0), np.max(abs(ac), axis=0)

    def norm(u):
        return np.linalg.norm(u, axis=0)

    w, alpha = norm(v[3:6]), norm(a[3:6])
    jerk = norm(np.max(abs(np.diff(ac[:, 3:6], axis=0)), axis=0) * 2 / h)
    # Differentiate the Magnus rotation vector, including the commutator.
    omega = w + (2 * h * w * w + h * h * w * alpha) / 12
    rot_acc = alpha + (2 * w * w + 4 * h * w * alpha + h * h * w * jerk) / 12
    # The rotation exponential has derivative norm <= |phi'| and
    # second derivative norm <= |phi''| + |phi'|^2. Use the product
    # rule down each chain. Wheel spin leaves both axle endpoints fixed.
    joints = v[6:].reshape(4, -1, v.shape[1])
    speed = omega + joints[:, :3].sum(axis=1)
    acc = rot_acc + a[6:].reshape(joints.shape)[:, :3].sum(axis=1)
    # AS2W includes 54.62 mm hub offset and 25.91 mm half-width.
    length = 0.84 if joints.shape[1] == 4 else 0.76
    return omega, norm(a[:3]) + length * (acc + speed**2)


def coverage(r, phase, sub=128):
    """Certify two loaded feet over whole cells, including both sides of each mesh knot."""
    b = phase['bodies']['robot']
    f = phase['contacts']['feet']
    n = b['Q'].shape[1] - 1
    h = phase['T'] / n
    omega, acc = motion_bounds(b, h)
    k = np.repeat(np.arange(n), sub + 1)
    s = np.tile(np.linspace(0, 1, sub + 1), n)
    q, v, _ = eval_hermite_batch(
        b['Q'][:, k].T,
        b['V'][:, k].T,
        b['A'][:, k].T,
        b['Am'][:, k].T,
        b['A'][:, k + 1].T,
        np.full(len(k), h),
        s,
    )
    kin = r.symbolic()
    xy = np.asarray(kin['ee_xy'].map(len(k))(q.T)).T.reshape(n, sub + 1, 4, 2)
    z = np.asarray(kin['kin'].map(len(k))(q.T, v.T)[0]).T.reshape(n, sub + 1, 4)
    # Linear interpolation error <= max acceleration * dt^2/8.
    err = acc.T[:, None, :] * (h / sub) ** 2 / 8 + 1e-9

    def bounds(x):
        return np.minimum(x[:, 1:], x[:, :-1]) - err, np.maximum(x[:, 1:], x[:, :-1]) + err

    xl, xh = bounds(xy[..., 0])
    yl, yh = bounds(xy[..., 1])
    zl, zh = bounds(z)
    radius = r.ee[0].radius
    front = xh
    rise_correction = 0.0
    if r.name == 'as2w':
        from anytask.tasks.parkour.stairs_roll_check import HALF_WIDTH, axes

        # A capsule enclosing both ends bounds every point of the cylinder.
        # At the tread the true lowest point may shift along the axle.
        axis = axes(r, q).reshape(n, sub + 1, 4, 3)
        ax, _, az = np.moveaxis(np.abs(axis), -1, 0)
        xa, za = HALF_WIDTH * ax, HALF_WIDTH * az
        front = bounds(xy[..., 0] + xa)[1]
        zl = bounds(z - za)[0]
        # A unit axis has the same rotation derivative bound as a 1 m link.
        zmax = np.minimum(1, np.maximum(az[:, 1:], az[:, :-1]) + err / 0.84)
        # The radial part of the contact offset deviates horizontally
        # from vertical by radius * |axis_z|.
        xl = bounds(xy[..., 0] - xa)[0] - radius * zmax
        xh = front + radius * zmax
        yl, yh = yl - HALF_WIDTH - radius * zmax, yh + HALF_WIDTH + radius * zmax
        crosses = axis[:, 1:, :, 2] * axis[:, :-1, :, 2] <= 0
        zmin = np.where(crosses, 0, np.maximum(0, np.minimum(az[:, 1:], az[:, :-1]) - err / 0.84))
        rise_correction = radius * (1 - np.sqrt(1 - zmin**2))
        zh = zh + radius * (1 - np.sqrt(1 - zmax**2)) - HALF_WIDTH * zmin
    i = np.searchsorted(base.EDGES, xl, side='right')
    same = (
        (i == np.searchsorted(base.EDGES, xh, side='right'))
        & (xl > -2.0)
        & (xh < 3.1)
        & (yl > -1.0)
        & (yh < 1.0)
    )
    on_tread = same & (zl + rise_correction >= i * base.RISE) & (zh <= i * base.RISE + 0.001)

    # Each solid riser is conservatively extended to the right. Minimize
    # distance over the foot-center box using its lower-right corner.
    clearance = (zl + rise_correction).min()
    for level, edge in enumerate(base.EDGES, 1):
        distance = np.hypot(np.maximum(0, edge - front), np.maximum(0, zl + radius - level * base.RISE))
        vertical = zl + rise_correction - level * base.RISE
        clearance = min(clearance, np.maximum(vertical, distance - radius).min())

    def load(k, s):
        return eval_quad(f['F'][2::3], f['Fm'][2::3], k, s).T

    ends = load(k, s).reshape(n, sub + 1, 4)
    mid = load(np.repeat(np.arange(n), sub), np.tile((np.arange(sub) + 0.5) / sub, n)).reshape(n, sub, 4)
    coeff = controls(ends[:, :-1], mid, ends[:, 1:])
    lower = np.where(on_tread, coeff.min(axis=0), 0)
    total = coeff.sum(axis=-1)
    pitch = abs(Rotation.from_quat(q[:, 3:7]).as_euler('xyz')[:, 1]).reshape(n, sub + 1)
    return {
        'cells': n * sub,
        'foot_clearance_lower_mm': float(1000 * clearance),
        'max_off_tread_N': float(np.where(on_tread, 0, coeff.max(axis=0)).max()),
        'min_support': int((lower > 5).sum(axis=-1).min()),
        'uncertified_cells': int(np.count_nonzero((lower > 5).sum(axis=-1) < 2)),
        'second_N_lower': float(np.sort(lower, axis=-1)[..., -2].min()),
        'max_pitch_bound_deg': float(np.degrees((pitch.max(axis=1) + omega * h / (2 * sub)).max())),
        'min_load_mg': float(total.min() / (r.mass * base.G)),
        'max_load_mg': float(total.max() / (r.mass * base.G)),
        'max_share': float((coeff.max(axis=-1) / total).max()),
    }


def validate(r, phase, model):
    c = coverage(r, phase)
    tr = base.dense(r, phase, 0.001)
    d = penetration(r, model, tr['Q']).max(axis=0) * 1000
    c.update(duration_s=phase['T'], collision_samples=len(tr['t']), environment_mm=d[0], self_mm=d[1])
    if r.name == 'as2w':
        from anytask.tasks.parkour.stairs_roll_check import wheels

        w = wheels(r, tr)
        c.update(
            peak_patch_speed_mps=w['peak_slip'],
            rolling_pct=100 * w['ratio'],
            max_cylinder_gap_mm=1000 * w['gap_peak'],
        )
    return c
