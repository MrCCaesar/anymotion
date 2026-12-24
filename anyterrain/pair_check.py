"""Audit a two-support terrain spline independently of NLP contact proxies."""

import json

import casadi as ca
import mujoco as mj
import numpy as np

from anyto import MOTOR_KNEE, G, export_to_packet

from .crossing_check import interpolate
from .pair import PAD, model
from .pair_bounds import envelope, sloped
from .pair_surface import limits
from .spec import load_robot, profile, support_loads
from .terrain import Flat, TerrainSequence
from .verify import audit_failures, penetration
from .wheel import kinematics, rolling_distance


def bounds(x):
    return np.minimum(x[:-1], x[1:]), np.maximum(x[:-1], x[1:])


def intervals(task, r, phase, sub):
    """Cartesian chord enclosures on subintervals of the actual cubic mesh."""
    t = task.terrain
    spec = profile(r)
    T, U, F = float(phase['T']), phase['U'], phase['F']
    n = F.shape[1] - 1
    times = np.linspace(0, T, n * sub + 1)
    u, v, a, f = interpolate(U, F, T, times)
    dt = T / (n * sub)
    # Quadratic velocity is inside the hull of its Bernstein coefficients.
    rate = np.maximum(bounds(abs(v.T))[1], abs(v.T[:-1] + 0.5 * dt * a.T[:-1]))
    acc = bounds(abs(a.T))[1]
    idx = 6 + spec.leg_indices
    omega = rate[:, 3:6].sum(axis=1, keepdims=True) + rate[:, idx].sum(axis=2)
    alpha = acc[:, 3:6].sum(axis=1, keepdims=True) + acc[:, idx].sum(axis=2)
    # Twice differentiating a product of rotations gives alpha + omega^2.
    angular = (alpha + omega**2) * dt**2 / 8
    reach = max(s.chain_reach for s in spec.supports) + 0.05
    err = angular * reach + np.linalg.norm(acc[:, :3], axis=1, keepdims=True) * dt**2 / 8 + 1e-10
    sym = ca.SX.sym('state', r.nv)
    fn = model(r)
    q, _, _, _, _, pts, _, _ = fn(sym, 0, 0, 0)
    wheel = bool(spec.wheel_indices)
    if wheel:
        kin = kinematics(r)
        radius, width = r.ee[0].radius, r.ee[0].half_width
        hub = ca.vertcat(kin['ee_xy'](q), kin['kin'](q, ca.SX.zeros(r.nv))[0] + radius, kin['axes'](q))
        data = np.array(ca.Function('geometry', [sym], [hub])(u)).T
        xy = data[:, :4].reshape(-1, 2, 2)
        axis = data[:, 6:].reshape(-1, 2, 3)
        z = data[:, 4:6]
        al, ah = bounds(axis[:, :, 2])
        al -= angular
        ah += angular
        amin = np.maximum(0, np.maximum(al, -ah))
        amax = np.minimum(1, np.maximum(-al, ah))
        axis_x = bounds(abs(axis[:, :, 0]))[1] + angular
        zl, zh = bounds(z)
        zl -= err + width * amax + radius * np.sqrt(1 - amin**2)
        zh += err - width * amin - radius * np.sqrt(1 - amax**2)
        xr = err + axis_x * (width + radius * amax / np.sqrt(np.maximum(1 - amax**2, 1e-12)))
        yr = err + width + radius * amax
    else:
        points = np.array(ca.Function('geometry', [sym], [pts])(u)).T.reshape(-1, 4, 3)
        xy = points[:, :, :2]
        xr = yr = err.repeat(2, axis=1)
        zl, zh = bounds(points[:, :, 2])
        zl -= xr
        zh += xr
    xl, xh = bounds(xy[:, :, 0])
    xl -= xr
    xh += xr
    if t.kind in ('ramp', 'rough'):
        if wheel:
            centers = np.dstack([xy, z])
        else:
            centers = points.copy()
            centers[:, :, 2] += 0.005
            radius, width, axis = 0.005, 0, None
            err = err.repeat(2, axis=1)
        patch, lo, hi = sloped(task, centers, axis, radius, width, err, angular, f.T * r.mass * G)
    else:
        if t.kind == 'stairs':
            level = np.searchsorted(t.edges, xl, side='right')
            surface = t.height * level
            patch = (level == np.searchsorted(t.edges, xh, side='right')) & (xl >= -1) & (xh <= t.length + 1)
        else:
            level = np.maximum(0, np.searchsorted(t.edges, xl, side='right') - 1)
            surface = np.asarray(t.heights)[level]
            patch = (xl >= t.edges[level]) & (xh <= t.edges[level] + t.depth)
        patch &= (
            (bounds(abs(xy[:, :, 1]))[1] + yr <= t.width / 2)
            & (zl >= surface)
            & (zh <= surface + task.style.contact_gap_tol_m)
        )
        lo, hi = bounds(f.T[:, 2::3] * r.mass * G)
    load = np.where(patch, lo, 0).reshape(n * sub, 2, -1).sum(axis=2)
    count = (load > task.style.min_normal_force_n).sum(axis=1)
    off = np.where(patch, 0, hi).reshape(n * sub, 2, -1).sum(axis=2)
    return {
        'cells': n * sub,
        'min_support': int(count.min()),
        'uncertified_cells': int((count < task.style.min_support).sum()),
        'max_off_tread_N': float(off.max()),
        'max_pitch_bound_deg': float(np.rad2deg(abs(U[4]).max())),
        'max_load_mg': float(F[2::3].sum(axis=0).max()),
        'min_load_mg': float(F[2::3].sum(axis=0).min()),
    }


def audit(task, phase, out, sub=None):
    if sub is None:
        sub = {'ramp': 64, 'rough': 96 if task.robot == 'beni' else 64}.get(task.terrain.kind, 24)
    t = task.terrain
    r = load_robot(task.robot)
    spec = profile(r)
    T, U, F = float(phase['T']), phase['U'], phase['F']
    mg = r.mass * G
    if not np.isfinite(T) or T <= 0 or not (np.isfinite(U).all() and np.isfinite(F).all()):
        raise ValueError('Invalid spline')
    times = np.r_[np.arange(0, T, 0.001), T]
    n = len(times)
    u, v, a, f = interpolate(U, F, T, times)
    q, V, A, tau, pose, pts, vel, _tilt = [np.array(y).T for y in model(r, t)(u, v, a, f * mg)]
    points = pts.reshape(n, -1, 3)
    force = f.T.reshape(points.shape) * mg
    speed = np.linalg.norm(vel.reshape(points.shape), axis=2)
    extra = {}
    if spec.wheel_indices:
        k = kinematics(r)
        axis = np.array(k['axes'](q.T)).T.reshape(n, 2, 3)
        if t.kind in ('rough', 'ramp'):
            hub = np.dstack(
                (
                    np.array(k['ee_xy'](q.T)).T.reshape(n, 2, 2),
                    np.array(k['kin'](q.T, V.T)[0]).T + r.ee[0].radius,
                )
            )
        else:
            hub = points - np.array(k['offsets'](q.T)).T.reshape(n, 2, 3)
            radius, width = r.ee[0].radius, r.ee[0].half_width
            az = axis[:, :, 2]
            points = hub + axis * (radius * az / np.sqrt(1 - az**2) - width * np.sign(az))[:, :, None]
            points[:, :, 2] = hub[:, :, 2] - radius * np.sqrt(1 - az**2) - width * abs(az)
    inside = abs(points[:, :, 1]) <= t.width / 2
    N = np.zeros_like(points)
    N[:, :, 2] = 1
    if t.kind == 'stairs':
        plane = np.searchsorted(t.edges, points[:, :, 0], side='right')
        gap = points[:, :, 2] - plane * t.height
    elif t.kind == 'step_stone':
        plane = np.maximum(0, np.searchsorted(t.edges, points[:, :, 0], side='right') - 1)
        inside &= (points[:, :, 0] >= 0) & (points[:, :, 0] <= t.edges[plane] + t.depth)
        gap = points[:, :, 2] - np.asarray(t.heights)[plane]
    else:
        plane = np.zeros_like(inside, dtype=int)
        height, N = envelope(t)[0](points)
        gap = (points[:, :, 2] - height) * N[:, :, 2]
        inside &= (points[:, :, 0] >= 0) & (points[:, :, 0] <= t.length)
    normal = (force * N).sum(axis=2)
    fz = normal.reshape(n, 2, -1)
    active, off = support_loads(fz, gap.reshape(fz.shape), inside.reshape(fz.shape), task.style)
    load = force[:, :, 2].reshape(n, 2, -1).sum(axis=2)
    count = active.sum(axis=1)
    centroids = (points.reshape(n, 2, -1, 3) * force[:, :, 2].reshape(n, 2, -1, 1)).sum(axis=2) / np.maximum(
        load[:, :, None], 1e-10
    )
    summed = force.reshape(n, 2, -1, 3).sum(axis=2)
    residual = np.linalg.norm(tau[:, :3], axis=1) / mg
    moment = np.linalg.norm(tau[:, 3:6], axis=1) / (mg * spec.height)
    speed_ratio = V[:, r.iv] / r.w_max
    effort = tau[:, r.iv] / r.tau_max
    out.mkdir(parents=True, exist_ok=True)
    if t.kind == 'stairs':
        terrain = TerrainSequence([Flat(1, t.width, t.friction), t, Flat(1, t.width, t.friction)])
        terrain.build_mjcf(r, out / 'scene.xml', origin=-1.0)
    else:
        t.build_mjcf(r, out / 'scene.xml')
    mjmodel = mj.MjModel.from_xml_path(str(out / 'scene.xml'))
    dep = 1000 * penetration(r, mjmodel, q).max(axis=0)
    report = intervals(task, r, phase, sub)
    endpoints = pose[[0, -1]].reshape(2, 2, -1)
    if t.kind == 'stairs':
        margin = max(0.5 * t.depth, 0.09) if r.name == 'beni' else 0.5 * t.depth
        target = np.array([[-margin, PAD], [t.edges[-1] + margin, t.rise + PAD]])
    else:
        target = np.column_stack(
            [limits(t), np.array([0, t.rise] if t.kind == 'step_stone' else [0, 0]) + PAD]
        )
        extra['normal_force'] = fz.sum(axis=2)
    error = abs(endpoints[:, :, [0, 2]] - target[:, None, :]).max()
    loaded = np.repeat(active, fz.shape[-1], axis=1) & (normal > task.style.min_normal_force_n / fz.shape[-1])
    slip = np.where(loaded, speed, 0).reshape(n, 2, -1).max(axis=2)
    report.update(
        duration_s=T,
        samples=n,
        sampled_min=int(count.min()),
        support_seconds=[float(np.diff(times) @ (count[:-1] == i)) for i in range(3)],
        peak_pitch_deg=float(abs(np.rad2deg(u[4])).max()),
        peak_force_bw=float(load.sum(axis=1).max() / mg),
        max_loaded_gap_mm=float(1000 * abs(gap[loaded]).max(initial=0)),
        max_off_surface_sum_n=off,
        peak_loaded_slip_mps=float(slip.max()),
        max_force_residual_bw=float(residual.max()),
        max_moment_residual_bw_height=float(moment.max()),
        max_speed_ratio=float(abs(speed_ratio).max()),
        max_torque_ratio=float(abs(effort).max()),
        motor_envelope=float(abs(speed_ratio + (1 - MOTOR_KNEE) * effort).max()),
        joint_violation_rad=float(max(0, (r.qlo - q[:, r.iq]).max(), (q[:, r.iq] - r.qhi).max())),
        friction_violation_n=float(
            max(
                0,
                (
                    np.linalg.norm(force - normal[:, :, None] * N, axis=2) - min(t.friction, r.mu) * normal
                ).max(),
                -normal.min(),
            )
        ),
        endpoint_speed=float(abs(V[[0, -1]]).max()),
        endpoint_error=float(error),
        environment_mm=float(dep[0]),
        self_mm=float(dep[1]),
        visited={
            s.name: np.unique(plane.reshape(n, 2, -1)[active[:, i], i]).tolist()
            for i, s in enumerate(spec.supports)
        },
    )
    if spec.wheel_indices:
        wheels = list(spec.wheel_indices)
        vx = np.array(k['hub'](q.T, V.T)).T[:, ::2]
        dist, ratio = rolling_distance(times, hub[:, :, 0], vx, vel.reshape(n, 2, 3), active)
        report.update(
            rolling_fraction=ratio,
            wheel_distance_m=dist[-1].tolist(),
            wheel_peak_torque_nm=abs(tau[:, r.iv[wheels]]).max(axis=0).tolist(),
            wheel_peak_speed_rad_s=abs(V[:, r.iv[wheels]]).max(axis=0).tolist(),
        )
        extra.update(wheel_speed=V[:, r.iv[wheels]], hub_speed_x=vx, rolling_distance=dist, hub_position=hub)
    report['sampled_min_gap_mm'] = float(1000 * gap[inside].min(initial=np.inf))
    # Clearance against risers is measured on the MJCF, including the finite rims.
    report['failures'] = audit_failures(task, report, off > task.style.min_normal_force_n)
    if not active[[0, -1]].all():
        report['failures'].append('boundary supports')
    if task.style.preset != 'free' and report['min_support'] < 1:
        report['failures'].append('flight')
    from .g1 import flight_checks

    com, events = flight_checks(r, q, V, times, load, count)
    report['flights'] = events
    if any(e['peak_com_error_mm'] > 2 for e in events):
        report['failures'].append('ballistics')
    (out / 'verification.json').write_text(json.dumps(report, indent=2))
    ids = np.unique(np.r_[np.arange(0, n, 4), n - 1])

    extra.update(
        com=com,
        com_accel_z=G * (load.sum(axis=1) / mg - 1),
        contact_force=summed.reshape(n, 6),
        point_force=force,
        contact_position=centroids,
        point_position=points,
        support_mask=active,
        support_count=count,
        contact_surface_id=np.where(active, plane.reshape(n, 2, -1)[:, :, 0], -1),
        pitch_deg=np.rad2deg(u[4]),
        force_residual=residual,
        base_residual=tau[:, :6],
        slip_speed=slip,
        contact_gap=gap,
    )
    packet = export_to_packet(
        r,
        times[ids],
        q[ids],
        V[ids],
        A[ids],
        tau[ids][:, r.iv],
        np.zeros(len(ids)),
        extra={k: v[ids] for k, v in extra.items()},
    )
    np.savez_compressed(out / 'dense.npz', **packet)
    return report
