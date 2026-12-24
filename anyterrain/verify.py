"""Independent interval and dense trajectory audits for quadrupeds."""

import json
from pathlib import Path

import casadi as ca
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from anyto import MOTOR_KNEE, G, eval_hermite_batch, eval_quad, export_to_packet

from .solver import dense, endpoints
from .spec import PAIR, load_robot, profile, support_loads
from .terrain import Flat, TerrainSequence
from .wheel import kinematics, rolling_distance


def controls(left, middle, right):
    return np.stack([left, 2 * middle - 0.5 * (left + right), right])


def motion_bounds(r, b, h):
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
    # rule down each chain.
    model = profile(r)
    indices = model.leg_indices
    speed = omega + v[r.iv[indices]].sum(axis=1)
    acc = rot_acc + a[r.iv[indices]].sum(axis=1)
    # Include the hub offset and half width. Wheel spin fixes the axle.
    # Retain the original conservative floors used in the archived audits.
    length = max(0.84 if model.wheel_indices else 0.76, max(s.chain_reach for s in model.supports))
    return omega, norm(a[:3]) + length * (acc + speed**2)


def coverage(task, r, phase, sub=128):
    """Conservative continuous support count, with a common tread for the entire subcell."""
    stairs = task.terrain
    style = task.style
    b = phase['bodies']['robot']
    f = phase['contacts']['feet']
    n = b['Q'].shape[1] - 1
    h = phase['T'] / n
    omega, acc = motion_bounds(r, b, h)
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
    kin = kinematics(r)
    xy = np.asarray(kin['ee_xy'].map(len(k))(q.T)).T.reshape(n, sub + 1, len(r.ee), 2)
    z = np.asarray(kin['kin'].map(len(k))(q.T, v.T)[0]).T.reshape(n, sub + 1, len(r.ee))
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
    if r.spec['continuous']:
        width = r.ee[0].half_width

        # A capsule enclosing both ends bounds every point of the cylinder.
        # At the tread the true lowest point may shift along the axle.
        axis = np.asarray(kin['axes'].map(len(q))(q.T)).T.reshape(n, sub + 1, len(r.ee), 3)
        ax, _, az = np.moveaxis(np.abs(axis), -1, 0)
        xa, za = width * ax, width * az
        front = bounds(xy[..., 0] + xa)[1]
        zl = bounds(z - za)[0]
        # A unit axis has the same rotation derivative bound as a 1 m link.
        zmax = np.minimum(1, np.maximum(az[:, 1:], az[:, :-1]) + err / 0.84)
        # The radial part of the contact offset deviates horizontally
        # from vertical by radius * |axis_z|.
        xl = bounds(xy[..., 0] - xa)[0] - radius * zmax
        xh = front + radius * zmax
        yl, yh = yl - width - radius * zmax, yh + width + radius * zmax
        crosses = axis[:, 1:, :, 2] * axis[:, :-1, :, 2] <= 0
        zmin = np.where(crosses, 0, np.maximum(0, np.minimum(az[:, 1:], az[:, :-1]) - err / 0.84))
        rise_correction = radius * (1 - np.sqrt(1 - zmin**2))
        zh = zh + radius * (1 - np.sqrt(1 - zmax**2)) - width * zmin
    i = np.searchsorted(stairs.edges, xl, side='right')
    same = (
        (i == np.searchsorted(stairs.edges, xh, side='right'))
        & (xl > -2.0)
        & (xh < stairs.length + 1.3)
        & (yl > -stairs.width / 2)
        & (yh < stairs.width / 2)
    )
    on_tread = (
        same
        & (zl + rise_correction >= i * stairs.height)
        & (zh <= i * stairs.height + style.contact_gap_tol_m)
    )

    # Each solid riser is conservatively extended to the right. Minimize
    # distance over the foot-center box using its lower-right corner.
    clearance = (zl + rise_correction).min()
    for level, edge in enumerate(stairs.edges, 1):
        distance = np.hypot(np.maximum(0, edge - front), np.maximum(0, zl + radius - level * stairs.height))
        if r.spec['continuous']:
            # Project onto one separating direction for the entire subcell.
            # Each extreme of the axle lies within err of its chord. Taking
            # both coordinates at the same endpoint keeps their correlation
            # when a wheel rounds the lip. The disk encloses either end.
            dx = edge - (xy[..., 0] + xa)
            dz = z + radius - za - level * stairs.height
            nx = np.maximum(dx[:, 1:] + dx[:, :-1], 0)
            nz = np.maximum(dz[:, 1:] + dz[:, :-1], 0)
            scale = np.maximum(np.hypot(nx, nz), 1e-12)
            projected = np.minimum(nx * dx[:, 1:] + nz * dz[:, 1:], nx * dx[:, :-1] + nz * dz[:, :-1])
            distance = np.maximum(distance, (projected - (nx + nz) * err) / scale)
        vertical = zl + rise_correction - level * stairs.height
        clearance = min(clearance, np.maximum(vertical, distance - radius).min())

    def load(k, s):
        return eval_quad(f['F'][2::3], f['Fm'][2::3], k, s).T

    ends = load(k, s).reshape(n, sub + 1, len(r.ee))
    mid = load(np.repeat(np.arange(n), sub), np.tile((np.arange(sub) + 0.5) / sub, n)).reshape(
        n, sub, len(r.ee)
    )
    coeff = controls(ends[:, :-1], mid, ends[:, 1:])
    lower = np.where(on_tread, coeff.min(axis=0), 0)
    total = coeff.sum(axis=-1)
    pitch = abs(Rotation.from_quat(q[:, 3:7]).as_euler('xyz')[:, 1]).reshape(n, sub + 1)
    return {
        'cells': n * sub,
        'foot_clearance_lower_mm': float(1000 * clearance),
        'max_off_tread_N': float(np.where(on_tread, 0, coeff.max(axis=0)).max()),
        'min_support': int((lower > style.min_normal_force_n).sum(axis=-1).min()),
        'uncertified_cells': int(
            np.count_nonzero((lower > style.min_normal_force_n).sum(axis=-1) < style.min_support)
        ),
        'load_lower_N_by_rank': np.sort(lower, axis=-1)[..., ::-1].min(axis=(0, 1)).tolist(),
        'max_pitch_bound_deg': float(np.degrees((pitch.max(axis=1) + omega * h / (2 * sub)).max())),
        'min_load_mg': float(total.min() / (r.mass * G)),
        'max_load_mg': float(total.max() / (r.mass * G)),
    }


def penetration(r, model, Q):
    data = mj.MjData(model)
    depths = np.zeros((len(Q), 2))
    for k, q in enumerate(Q):
        data.qpos[:] = r.q_to_mj(q)
        mj.mj_fwdPosition(model, data)
        for contact in data.contact:
            col = int(all(model.geom_bodyid[contact.geom]))
            depths[k, col] = max(depths[k, col], -contact.dist)
    return depths


def verify(task, phase, out):
    if task.robot in PAIR:
        from .pair_check import audit

        return audit(task, phase, Path(out))
    if task.terrain.kind != 'stairs':
        from .crossing_check import verify_crossing

        return verify_crossing(task, phase, out)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    r = load_robot(task.robot)
    style = task.style
    stairs = task.terrain
    mu = min(stairs.friction, r.mu)
    # Add the same flat entry and exit platforms used for the interval bounds.
    course = TerrainSequence([Flat(2.0, stairs.width, mu), stairs, Flat(1.3, stairs.width, mu)])
    course.build_mjcf(r, out / 'scene.xml', origin=-2.0)
    model = mj.MjModel.from_xml_path(str(out / 'scene.xml'))
    report = coverage(task, r, phase)
    tr = dense(r, phase, 0.001)
    t, Q, V, A, F = (tr[key] for key in ('t', 'Q', 'V', 'A', 'F'))
    n = len(t)
    k = kinematics(r)
    inv = np.asarray(k['inv_dyn'].map(n)(Q.T, V.T, A.T, F.T)).T
    xy = np.asarray(k['ee_xy'].map(n)(Q.T)).T.reshape(n, len(r.ee), 2)
    z, vel = k['kin'].map(n)(Q.T, V.T)
    patch = np.asarray(vel).T.reshape(n, len(r.ee), 3)
    speed = np.linalg.norm(patch, axis=-1)
    z = np.asarray(z).T
    wheel_data = {}
    if r.spec['continuous']:
        axis = np.asarray(k['axes'].map(n)(Q.T)).T.reshape(n, len(r.ee), 3)
        radius, width = r.ee[0].radius, r.ee[0].half_width
        az = axis[:, :, 2]
        projection = np.sqrt(np.maximum(0, 1 - az**2))
        along = radius * az / np.maximum(projection, 1e-9) - width * np.sign(az)
        hub = np.dstack((xy, z + radius))
        xy = xy + along[:, :, None] * axis[:, :, :2]
        z = z + radius * (1 - projection) - width * abs(az)
        offset = np.asarray(k['offsets'].map(n)(Q.T)).T.reshape(n, len(r.ee), 3)
        wheel_data = {
            'hub_position': hub,
            'wheel_axis': axis,
            'pressure_center': hub + offset,
            'patch_velocity': patch,
        }
    tread = np.searchsorted(stairs.edges, xy[:, :, 0], side='right')
    gap = z - stairs.height * tread
    fz = F[:, 2::3]
    loaded = fz > style.min_normal_force_n
    active, off = support_loads(
        fz[..., None], gap[..., None], abs(xy[:, :, 1, None]) <= stairs.width / 2, style
    )
    report['sampled_off_surface_sum_n'] = off
    count = active.sum(axis=1)
    mg = r.mass * G
    tau = inv[:, r.iv]
    rates = V[:, r.iv] / r.w_max
    torques = tau / r.tau_max
    pitch = Rotation.from_quat(Q[:, 3:7]).as_euler('xyz', degrees=True)[:, 1]
    residual = np.linalg.norm(inv[:, :3], axis=1) / mg
    moment = np.linalg.norm(inv[:, 3:6], axis=1) / (mg * r.stance_q('Q')[2])
    dep = penetration(r, model, Q).max(axis=0) * 1000
    start, finish = endpoints(r, stairs)
    if wheel_data:
        wheels = list(profile(r).wheel_indices)
        finish[r.iq[wheels]] = Q[-1, r.iq[wheels]]
        vx = np.asarray(k['hub'].map(n)(Q.T, V.T)).T[:, ::2]
        roll, ratio = rolling_distance(t, hub[:, :, 0], vx, patch, active)
        wheel_data.update(wheel_speed=V[:, r.iv[wheels]], rolling_distance=roll, hub_speed_x=vx)
        report.update(rolling_fraction=ratio, wheel_distance_m=roll[-1].tolist())
        if task.robot == 'l2w':
            report.update(
                wheel_order=[e.name for e in r.ee],
                wheel_peak_torque_nm=abs(tau[:, wheels]).max(axis=0).tolist(),
                wheel_peak_speed_rad_s=abs(V[:, r.iv[wheels]]).max(axis=0).tolist(),
                wheel_peak_loaded_slip_mps=np.where(active, speed, 0).max(axis=0).tolist(),
                wheel_forward_distance_m=np.maximum(0, np.diff(hub[:, :, 0], axis=0)).sum(axis=0).tolist(),
            )
    target_error = np.max(abs(Q[[0, -1]] - [start, finish]))
    q = ca.SX.sym('q', r.nq)
    com = np.asarray(r.com_fn(q, *r.tree.sx_frames_fk(q)[:2]).map(n)(Q.T)).T
    report.update(
        duration_s=phase['T'],
        samples=n,
        environment_mm=float(dep[0]),
        self_mm=float(dep[1]),
        support_seconds=np.bincount(count[:-1], weights=np.diff(t), minlength=len(r.ee) + 1).tolist(),
        sampled_min=int(count.min()),
        peak_pitch_deg=float(abs(pitch).max()),
        peak_force_bw=float(fz.sum(axis=1).max() / mg),
        max_loaded_gap_mm=float(abs(gap[loaded]).max(initial=0) * 1000),
        peak_loaded_slip_mps=float(speed[loaded].max(initial=0)),
        max_force_residual_bw=float(residual.max()),
        max_moment_residual_bw_height=float(moment.max()),
        max_speed_ratio=float(abs(rates).max()),
        max_torque_ratio=float(abs(torques).max()),
        motor_envelope=float(abs((1 - MOTOR_KNEE) * torques + rates).max()),
        joint_violation_rad=float(max(0, (r.qlo - Q[:, r.iq]).max(), (Q[:, r.iq] - r.qhi).max())),
        friction_violation_n=float(
            max(0, (np.abs(F.reshape(n, len(r.ee), 3)[:, :, :2]).max(axis=2) - mu * fz / np.sqrt(2)).max())
        ),
        endpoint_error=float(target_error),
        endpoint_speed=float(abs(V[[0, -1]]).max()),
        visited={e.name: np.unique(tread[active[:, i], i]).tolist() for i, e in enumerate(r.ee)},
    )
    report['failures'] = audit_failures(task, report, (loaded & ~active).any())
    (out / 'verification.json').write_text(json.dumps(report, indent=2))
    ids = np.unique(np.r_[np.arange(0, n, 4), n - 1])
    extra = {
        'contact_force': F,
        'contact_position': np.dstack((xy, z)),
        **wheel_data,
        'contact_gap': gap,
        'contact_surface_id': np.where(active, tread, -1),
        'support_mask': active,
        'support_count': count,
        'slip_speed': speed,
        'com': com,
        'pitch_deg': pitch,
        'base_residual': inv[:, :6],
        'com_accel_z': G * (fz.sum(axis=1) / mg - 1),
        'force_residual': residual,
    }
    packet = export_to_packet(
        r,
        t[ids],
        Q[ids],
        V[ids],
        A[ids],
        tau[ids],
        np.zeros(len(ids)),
        extra={k: v[ids] for k, v in extra.items()},
    )
    np.savez_compressed(out / 'dense.npz', **packet)
    return report


def audit_failures(task, report, invalid_contact):
    """Apply the same acceptance limits to each transcription."""
    style = task.style
    limit = 1.0 if task.robot in ('l2', 'l2w', *PAIR) else 1.00001
    checks = {
        'support': report['uncertified_cells'] == 0 and report['sampled_min'] >= style.min_support,
        'contact': report['max_off_tread_N'] <= style.min_normal_force_n and not invalid_contact,
        'clearance': report['sampled_min_gap_mm' if task.robot in PAIR else 'foot_clearance_lower_mm'] >= 0
        and max(report['environment_mm'], report['self_mm']) == 0,
        'endpoints': report['endpoint_error'] < 1e-5 and report['endpoint_speed'] < 1e-5,
        'duration': task.duration[0] - 1e-6 <= report['duration_s'] <= task.duration[1] + 1e-6,
        'joints': report['joint_violation_rad'] < 1.0e-6
        and max(report[key] for key in ('max_torque_ratio', 'max_speed_ratio', 'motor_envelope')) <= limit,
        'friction': report['friction_violation_n'] < 1e-5,
        'force': style.max_total_force_bw is None or report['max_load_mg'] <= style.max_total_force_bw + 1e-6,
        'pitch': style.max_pitch_deg is None or report['max_pitch_bound_deg'] <= style.max_pitch_deg + 1e-6,
        'dynamics': max(report['max_force_residual_bw'], report['max_moment_residual_bw_height']) <= 0.02,
    }
    if task.robot in ('l2', 'l2w'):
        checks['flight'] = style.preset == 'free' or report['min_support'] >= 1
    return [key for key, ok in checks.items() if not ok]
