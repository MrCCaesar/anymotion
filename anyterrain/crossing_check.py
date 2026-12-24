"""Evaluate the Cartesian collocation solution independently between knots."""

import json
from pathlib import Path

import casadi as ca
import mujoco as mj
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline

from anyto import MOTOR_KNEE, G, export_to_packet

from .spec import load_robot, support_loads
from .spec import profile as robot_profile
from .terrain import RoughTerrain, StepStone
from .traverse import model, rough_tracks, tracks
from .verify import audit_failures, penetration
from .wheel import rolling_distance

# Vertical margin reserved for the fitted rough tracks. Reject any trial
# exceeding the allowance against the original height field.
TRACK_TOL = 0.00022


def interpolate(U, F, T, t):
    n = F.shape[1] - 1
    curve = BSpline(np.arange(-3, n + 4) * T / n, U.T, 3)
    f = np.vstack([np.interp(t, np.linspace(0, T, n + 1), v) for v in F])
    return curve(t).T, curve(t, 1).T, curve(t, 2).T, f


def evaluate(r, terrain, U, F, T, t):
    u, du, ddu, f = interpolate(U, F, T, t)
    f *= r.mass * G
    fn = model(r, terrain)
    data = []
    for i in range(0, len(t), 512):
        j = slice(i, i + 512)
        data.append([np.asarray(a).T for a in fn(u[:, j], du[:, j], ddu[:, j], f[:, j])])
    q, v, a, tau, N, H, arm, vel, _reach = [np.vstack(d) for d in zip(*data)]
    if r.spec['continuous']:
        q[:, r.iq[list(robot_profile(r).wheel_indices)]] = cumulative_trapezoid(
            v[:, r.iv[list(robot_profile(r).wheel_indices)]], t, axis=0, initial=0.0
        )
    return (
        q,
        v,
        a,
        tau,
        N.reshape(-1, 4, 3),
        H.reshape(-1, 4, 3),
        arm.reshape(-1, 4, 3),
        vel.reshape(-1, 4, 3),
        u.T,
        du.T,
        f.T,
    )


def spans(y, err=0):
    return np.minimum(y[:-1], y[1:]) - err, np.maximum(y[:-1], y[1:]) + err


def coverage(task, r, U, F, T):
    # Bound the cubic's deviation from each chord by ||f''|| h^2/8.
    # The acceleration is linear between knots. Force is affine throughout.
    n = F.shape[1] - 1
    sub = 96
    terrain = task.terrain
    t = np.linspace(0, T, n * sub + 1)
    u, _, _, f = interpolate(U, F, T, t)
    f = f.T.reshape(-1, 4, 3) * r.mass * G
    error = np.max(abs(np.diff(U, n=2, axis=1)), axis=1) / (8 * sub**2)
    xl, xh = spans(u[4:8].T, error[4:8])
    zl, zh = spans(u[8:].T, error[8:])
    force_lo, force_hi = spans(f[:, :, 2])
    if isinstance(terrain, StepStone):
        clearance = np.full_like(xl, np.inf)
        valid = np.zeros_like(xl, dtype=bool)
        radius = r.ee[0].radius
        for edge, height in zip(terrain.edges, terrain.heights):
            dx = np.maximum(0, np.maximum(edge - xh, xl - edge - terrain.depth))
            dz = np.maximum(0, zl + radius - height)
            clearance = np.minimum(clearance, np.hypot(dx, dz) - radius)
            valid |= (
                (xl >= edge)
                & (xh <= edge + terrain.depth)
                & (zl >= height)
                & (zh <= height + task.style.contact_gap_tol_m)
            )
    else:
        from .traverse import profile

        normals = []
        for i, fn in enumerate(profile(r, terrain)):
            normals.append(np.asarray(fn(u[4 + i].reshape(1, -1))[2]).T)
        N = np.stack(normals, axis=1)
        force_lo, force_hi = spans(np.sum(f * N, axis=2))
        margin = 0.0
        if isinstance(terrain, RoughTerrain):
            # Bounds on slope derivatives via the derivative spline control polygon.
            from scipy.interpolate import make_interp_spline

            for i, (grid, _, _, _, sx, sy) in enumerate(rough_tracks(terrain, r)):
                stride = 2 if r.name == 'l2w' else 8
                slopes = make_interp_spline(grid[::stride], np.stack([sx, sy], axis=1)[::stride], k=5)
                lip = np.max(np.linalg.norm(slopes.derivative().c, axis=1))
                for j in (i, i + 2):
                    change = lip * (xh[:, j] - xl[:, j]) * spans(np.linalg.norm(f[:, j], axis=1))[1]
                    force_lo[:, j] -= change
                    force_hi[:, j] += change
            margin = TRACK_TOL
        clearance = zl - margin
        valid = (
            (xl >= 0)
            & (xh <= terrain.length)
            & (clearance >= 0)
            & (zh + margin <= task.style.contact_gap_tol_m)
        )
    valid &= np.abs(tracks(r)) <= terrain.width / 2
    count = (valid & (force_lo > task.style.min_normal_force_n)).sum(axis=1)
    return {
        'min_support': int(count.min()),
        'uncertified_cells': int(np.sum(count < task.style.min_support)),
        'cells': len(count),
        'max_off_tread_N': float(force_hi[~valid].max(initial=0)),
        'foot_clearance_lower_mm': float(clearance.min() * 1000),
        'max_load_mg': float(F[2::3].sum(axis=0).max()),
        'max_pitch_bound_deg': float(np.rad2deg(abs(U[3]).max())),
    }


def verify_crossing(task, phase, out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    r = load_robot(task.robot)
    style = task.style
    terrain = task.terrain
    T, U, forces = phase['T'], phase['U'], phase['F']
    report = coverage(task, r, U, forces, T)
    terrain.build_mjcf(r, out / 'scene.xml')
    scene = mj.MjModel.from_xml_path(str(out / 'scene.xml'))
    t = np.linspace(0, T, int(np.ceil(T * 1000)) + 1)
    Q, V, A, inv, N, H, arm, patch, u, du, F = evaluate(r, terrain, U, forces, T, t)
    dep = penetration(r, scene, Q).max(axis=0) * 1000
    n = len(t)
    mg = r.mass * G
    kin = r.symbolic()
    # Independent forward kinematics catches clipping on the analytic IK branch.
    xy = np.array(kin['ee_xy'](Q.T)).T.reshape(n, 4, 2)
    z = np.array(kin['kin'](Q.T, V.T)[0]).T + r.ee[0].radius
    report['fk_error_m'] = float(np.max(abs(H - np.dstack((xy, z)))))
    if r.spec['continuous']:
        report['patch_width_excess_m'] = float(max(0, np.max(abs(arm[:, :, 1])) - r.ee[0].half_width))
    speed = np.linalg.norm(patch, axis=2)
    x, y = (H + arm)[:, :, :2].transpose(2, 0, 1)
    tread = np.zeros_like(x, dtype=int)
    inside = (x >= 0) & (x <= terrain.length) & (abs(y) <= terrain.width / 2)
    gap = u[:, 8:] * N[:, :, 2]
    if isinstance(terrain, StepStone):
        tread = np.maximum(0, np.searchsorted(terrain.edges, x, side='right') - 1)
        inside &= x <= terrain.edges[tread] + terrain.depth
        gap = u[:, 8:] - np.array(terrain.heights)[tread]
    if isinstance(terrain, RoughTerrain):
        # Audit the actual 2D terrain at the moving pressure point, independently
        # of the one-dimensional wheel/foot track fitted for collocation.
        height, normals = terrain.spline(np.vstack([x.ravel(), y.ravel()]))
        N = np.array(normals).T.reshape(n, 4, 3)
        vertical = (H + arm)[:, :, 2] - np.array(height).reshape(n, 4)
        report['max_track_error_m'] = float(abs(vertical - u[:, 8:]).max())
        gap = vertical * N[:, :, 2]
    normal = (N * F.reshape(n, 4, 3)).sum(axis=2)
    loaded = normal > style.min_normal_force_n
    active, _ = support_loads(normal[..., None], gap[..., None], inside[..., None], style)
    count = active.sum(axis=1)
    fz = F[:, 2::3]
    tau = inv[:, r.iv]
    torques = tau / r.tau_max
    rates = V[:, r.iv] / r.w_max
    pitch = np.degrees(u[:, 3])
    residual = np.linalg.norm(inv[:, :3], axis=1) / mg
    moment = np.linalg.norm(inv[:, 3:6], axis=1) / (mg * r.stance_q('Q')[2])
    wheel_data = {}
    if r.spec['continuous']:
        vx = du[:, 4:8]
        roll, ratio = rolling_distance(t, H[:, :, 0], vx, patch, active)
        wheel_data.update(
            wheel_speed=V[:, r.iv[list(robot_profile(r).wheel_indices)]],
            rolling_distance=roll,
            hub_speed_x=vx,
            hub_position=H,
            patch_velocity=patch,
        )
        report.update(rolling_fraction=ratio, wheel_distance_m=roll[-1].tolist())
    endpoints = terrain.depth / 2 if isinstance(terrain, StepStone) else 0.25
    target_error = abs(H[[0, -1], :, 0].mean(axis=1) - [endpoints, terrain.length - endpoints]).max()
    tangent = F.reshape(n, 4, 3) - normal[:, :, None] * N
    mu = min(terrain.friction, r.mu)
    q = ca.SX.sym('q', r.nq)
    com = np.asarray(r.com_fn(q, *r.tree.sx_frames_fk(q)[:2]).map(n)(Q.T)).T
    report.update(
        duration_s=phase['T'],
        samples=n,
        environment_mm=float(dep[0]),
        self_mm=float(dep[1]),
        support_seconds=np.bincount(count[:-1], weights=np.diff(t), minlength=5).tolist(),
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
        friction_violation_n=float(max(0, (np.linalg.norm(tangent, axis=2) - mu * normal).max())),
        endpoint_error=float(target_error),
        endpoint_speed=float(abs(V[[0, -1]]).max()),
        visited={e.name: np.unique(tread[active[:, i], i]).tolist() for i, e in enumerate(r.ee)},
    )
    report['failures'] = audit_failures(task, report, (loaded & ~active).any())
    if (
        report['fk_error_m'] >= 1e-7
        or report.get('patch_width_excess_m', 0) >= 1e-8
        or report.get('max_track_error_m', 0) > TRACK_TOL
    ):
        report['failures'].append('geometry')
    (out / 'verification.json').write_text(json.dumps(report, indent=2))
    ids = np.unique(np.r_[np.arange(0, n, 4), n - 1])
    extra = {
        'contact_force': F,
        'contact_position': H + arm,
        'normal_force': normal,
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
