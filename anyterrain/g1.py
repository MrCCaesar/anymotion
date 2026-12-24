"""AnyTerrain G1 presets, solving and physical verification."""

import json
from pathlib import Path

import casadi as ca
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from anyto import MOTOR_KNEE, G, export_to_packet
from anyto.collocation import run_ipopt_nlp

from . import biped
from .crossing_check import interpolate
from .spec import MotionStyle, SolverConfig, TerrainTask, load_robot, support_loads
from .terrain import Flat, Poles, Stairs, TerrainSequence
from .traverse import course
from .verify import penetration

ROOT = Path('outputs/anyterrain/phase4')


def g1_task(kind, style='free', ordered=False, warm_start=None):
    if style not in ('free', 'walk', 'stable'):
        raise ValueError('G1 styles are Free, Walk and Stable')
    if ordered and kind != 'poles':
        raise ValueError('Ordered jumping uses G1 poles Free')
    if kind not in ('poles', 'stairs', 'rough', 'ramp'):
        raise ValueError('G1 courses are poles, stairs, rough and ramp')
    i = ('free', 'walk', 'stable').index(style)
    terrain = Poles(ordered) if kind == 'poles' else Stairs() if kind == 'stairs' else course(kind)
    if kind == 'poles':
        T, n = 6, 42
    else:
        T = {'ramp': [9, 11, 14], 'rough': [8, 10, 13], 'stairs': [18, 20, 22]}[kind][i]
        n = 416 if kind == 'stairs' else 130
    folder = ROOT / kind / ('ordered' if ordered else style)
    seed = folder / 'seed.npz'
    if warm_start is None and seed.exists():
        warm_start = str(seed)
    return TerrainTask(
        'g1',
        terrain,
        MotionStyle(style, int(i > 0)),
        (2.35 if kind == 'poles' else 1.5, T),
        SolverConfig(n, warm_start),
    )


def packet(out, r, t, q, v, a, tau, com, f, points, normal, gap, surface, active, residual, report):
    count = active.sum(axis=1)
    pitch = Rotation.from_quat(q[:, 3:7]).as_euler('xyz', degrees=True)[:, 1]
    report.update(
        weight_N=float(r.mass * G),
        duration_s=float(t[-1]),
        sample_count=len(t),
        min_support=int(count.min()),
        double_fraction=float(np.diff(t) @ (count[:-1] == 2) / t[-1]),
        peak_pitch_deg=float(abs(pitch).max()),
        peak_force_bw=float(f[:, :, :, 2].sum(axis=(1, 2)).max() / (r.mass * G)),
        max_loaded_gap_mm=float(abs(gap[active]).max(initial=0) * 1e3),
        max_force_residual_bw=float(residual.max()),
    )
    centroid = (points * f[:, :, :, 2:3]).sum(axis=2) / np.maximum(
        f[:, :, :, 2].sum(axis=2)[:, :, None], 1e-9
    )
    extra = {
        'com': com,
        'point_force': f,
        'point_position': points,
        'contact_force': f.sum(axis=2).reshape(len(t), 6),
        'contact_position': centroid,
        'normal_force': normal,
        'contact_gap': gap,
        'support_count': count,
        'support_mask': active,
        'contact_surface_id': np.where(active, surface, -1),
        'pitch_deg': pitch,
        'force_residual': residual,
    }
    np.savez_compressed(
        out / 'dense.npz', **export_to_packet(r, t, q, v, a, tau, np.zeros(len(t)), extra=extra)
    )
    (out / 'verification.json').write_text(json.dumps(report, indent=2))
    return report


def jump_packet(out):
    r = load_robot('g1')
    tr = np.load(out / 'trajectory.npz')
    report = json.loads((out / 'audit.json').read_text())
    w = tr['fz_N']
    heights = np.array([h for h, _, _ in Poles().surfaces(0, 0)])
    gaps = tr['sole_points'][:, :, :3, 2] - heights[tr['nearest']][:, :, None]
    loads = tr['F_foot'].reshape(-1, 2, 3, 3)[:, :, :, 2]
    report['max_loaded_point_gap_mm'] = float(np.max(abs(gaps[loads > 5]), initial=0) * 1000)
    active, report['max_off_surface_n'] = support_loads(loads, gaps, True, MotionStyle())
    failures = []
    if report['max_off_surface_n'] > 5:
        failures.append('point contact')
    if not np.array_equal(active, w > 5) or report['min_cap_margin_mm'] < 0:
        failures.append('support')
    if (
        max(report[k] for k in ['max_mujoco_env_pen_mm', 'max_mujoco_self_pen_mm', 'joint_violation_rad'])
        > 1e-6
    ):
        failures.append('collision or limits')
    if (
        report['max_base_wrench_mg'] > 0.02
        or max(report[k] for k in ['max_tau_ratio', 'max_vel_ratio', 'max_pmsm_ratio']) > 1.00001
        or report['max_cone_viol_mg'] > 1e-5
    ):
        failures.append('dynamics')
    if any(f['peak_com_error_mm'] > 2 or f['peak_total_normal_N'] > 10 for f in report['flights']):
        failures.append('ballistics')
    if not np.all(active[-1]) or not np.all(tr['nearest'][-1] == 3) or report['final_speed_inf'] > 1e-5:
        failures.append('goal')
    report.update(
        failures=failures,
        environment_mm=report['max_mujoco_env_pen_mm'],
        self_mm=report['max_mujoco_self_pen_mm'],
    )
    return packet(
        out,
        r,
        tr['t'],
        tr['Q'],
        tr['V'],
        tr['A'],
        tr['tau_ff'],
        tr['com'],
        tr['F_foot'].reshape(-1, 2, 3, 3),
        tr['sole_points'][:, :, :3],
        w,
        tr['gap_m'],
        tr['nearest'],
        active,
        tr['base_wrench_mg'],
        report,
    )


def stair_forces(f, residual, mu, cap):
    """Interpolate reactions using net acceleration, preserving the pressure shares.

    Inputs are in world coordinates and normalized by robot weight. Project
    to the cone and force limit before independently recomputing inverse dynamics.
    """
    points = f.T.reshape(-1, 8, 3)
    w = np.maximum(points[:, :, 2], 0)
    shares = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    new = points + shares[:, :, None] * residual[:, None, :]
    new[:, :, 2] = np.maximum(0, new[:, :, 2])
    shear = np.linalg.norm(new[:, :, :2], axis=2)
    new[:, :, :2] *= np.minimum(1, mu * new[:, :, 2] / np.maximum(shear, 1e-12))[:, :, None]
    new *= np.minimum(1, cap / np.maximum(new[:, :, 2].sum(axis=1), 1e-12))[:, None, None]
    return new.reshape(-1, 24).T


def flight_checks(r, q, v, t, load, count):
    sym = ca.SX.sym('q', r.nq)
    vel = ca.SX.sym('v', r.nv)
    dv = ca.SX.sym('dv', r.nv)
    pos = r.com_fn(sym, *r.tree.sx_frames_fk(sym)[:2])(sym)
    dq = ca.substitute(ca.jtimes(r.tree.sx_integrate(sym, dv), dv, vel), dv, ca.SX.zeros(r.nv))
    fk = ca.Function('com', [sym, vel], [pos, ca.jtimes(pos, sym, dq)])
    com, velocity = [np.asarray(x).T for x in fk(q.T, v.T)]
    events = []
    bounds = np.flatnonzero(np.diff(np.r_[False, count == 0, False]))
    for start, stop in bounds.reshape(-1, 2):
        dt = (t[start:stop] - t[start])[:, None]
        ballistic = com[start] + velocity[start] * dt - 0.5 * G * dt**2 * np.array([0, 0, 1])
        events.append(
            {
                'start_s': float(t[start]),
                'end_s': float(t[stop - 1]),
                'samples': int(stop - start),
                'peak_com_error_mm': float(1000 * np.linalg.norm(com[start:stop] - ballistic, axis=1).max()),
                'peak_total_normal_N': float(load[start:stop].sum(axis=1).max()),
            }
        )
    return com, events


def audit_walk(task, phase, out):
    r = load_robot('g1')
    terrain = task.terrain
    T, U, F = phase['T'], phase['U'], phase['F']
    times = np.linspace(0, T, int(np.ceil(T * 250)) + 1)
    u, v, a, f = interpolate(U, F, T, times)
    rough = terrain.kind == 'rough'
    args = []
    if rough:
        anchors = phase['patch']
        args = [np.stack([np.interp(times, np.linspace(0, T, len(w)), w) for w in anchors])]
    mg = r.mass * G
    q, V, A, tau, pose, pts, vel = [np.asarray(x).T for x in biped.robot_fn(r, rough)(u, v, a, f * mg, *args)]
    interpolation = {}
    if terrain.kind == 'stairs':
        raw = tau[:, :3] / mg
        corrected = stair_forces(f, raw, terrain.friction, task.style.max_total_force_bw or 2.0)
        interpolation = {
            'linear_force_residual_bw': float(np.linalg.norm(raw, axis=1).max()),
            'max_interpolation_delta_n': float(abs(f - corrected).max() * mg),
        }
        f = corrected
        tau = np.asarray(biped.robot_fn(r)(u, v, a, f * mg)[3]).T
    pts = pts.reshape(-1, 2, 4, 3)
    forces = f.T.reshape(-1, 2, 4, 3) * mg
    x, y, z = pts.transpose(3, 0, 1, 2)
    scene = terrain
    origin = 0.0
    normal = np.zeros_like(pts)
    normal[:, :, :, 2] = 1
    index = np.zeros_like(x, dtype=int)
    if terrain.kind == 'stairs':
        index = np.searchsorted(terrain.edges, x)
        gap = z - terrain.height * index
        scene = TerrainSequence([Flat(1.0), terrain, Flat(1.0)])
        origin = -1.0
    elif rough:
        h, N = terrain.spline(np.vstack([x.ravel(), y.ravel()]))
        normal = np.asarray(N).T.reshape(pts.shape)
        gap = (z - np.array(h).reshape(z.shape)) * normal[:, :, :, 2]
    else:
        angle = np.deg2rad(terrain.angle_deg)
        normal[:] = [-np.sin(angle), 0, np.cos(angle)]
        gap = (pts * normal).sum(axis=3)
    scene.build_mjcf(r, out / 'scene.xml', origin=origin)
    model = mj.MjModel.from_xml_path(str(out / 'scene.xml'))
    dep = penetration(r, model, q).max(axis=0) * 1000
    w = (normal * forces).sum(axis=3)
    tangential = np.linalg.norm(forces - w[:, :, :, None] * normal, axis=3)
    load = w.sum(axis=2)
    inside = abs(y) <= terrain.width / 2
    if terrain.kind != 'stairs':
        inside &= (x >= 0) & (x <= terrain.length)
    active, off = support_loads(w, gap, inside, task.style)
    count = active.sum(axis=1)
    torque = tau[:, r.iv] / r.tau_max
    speed = V[:, r.iv] / r.w_max
    residual = np.linalg.norm(tau[:, :3], axis=1) / mg
    moment = np.linalg.norm(tau[:, 3:6], axis=1) / mg / 0.75
    target = 1.65 if terrain.kind == 'stairs' else terrain.length - 0.22
    report = dict(
        max_loaded_point_gap_mm=float(abs(gap[w > 5]).max(initial=0) * 1000),
        environment_mm=float(dep[0]),
        self_mm=float(dep[1]),
        max_off_surface_n=off,
        max_moment_residual_bw_height=float(moment.max()),
        max_torque_ratio=float(abs(torque).max()),
        max_speed_ratio=float(abs(speed).max()),
        max_motor_ratio=float(
            np.where(torque * speed > 0, (1 - MOTOR_KNEE) * abs(torque) + abs(speed), abs(torque)).max()
        ),
        friction_violation_n=float(max(0, (tangential - terrain.friction * w).max())),
        joint_violation_rad=float(max(0, (r.qlo - q[:, r.iq]).max(), (q[:, r.iq] - r.qhi).max())),
        endpoint_error_m=float(abs(pose[-1, [0, 6]] - target).max()),
        endpoint_speed=float(abs(V[[0, -1]]).max()),
        peak_loaded_slip_mps=float(np.linalg.norm(vel.reshape(-1, 2, 4, 3), axis=3)[w > 5].max(initial=0)),
        **interpolation,
    )
    checks = {
        'support': count.min() >= task.style.min_support and off <= 5,
        'collision': dep.max() == 0,
        'dynamics': max(residual.max(), moment.max()) <= 0.02,
        'friction': report['friction_violation_n'] < 1.0e-4,
        'limits': report['joint_violation_rad'] < 1e-6
        and max(report[k] for k in ('max_torque_ratio', 'max_speed_ratio', 'max_motor_ratio')) <= 1.00001,
        'endpoint': report['endpoint_error_m'] < 1.0e-5 and report['endpoint_speed'] < 1.0e-5,
    }
    if task.style.max_total_force_bw is not None:
        checks['total_force'] = (
            forces[:, :, :, 2].sum(axis=(1, 2)).max() <= task.style.max_total_force_bw * mg + 1e-5
        )
    if task.style.max_pitch_deg is not None:
        checks['pitch'] = np.rad2deg(abs(u[3]).max()) <= task.style.max_pitch_deg
    com, events = flight_checks(r, q, V, times, load, count)
    report['flights'] = events
    checks['ballistics'] = all(
        e['samples'] >= 3 and e['peak_com_error_mm'] <= 2 and e['peak_total_normal_N'] <= 10 for e in events
    )
    report['unsupported_samples'] = int(np.count_nonzero(count == 0))
    best = np.argmax(w, axis=2)[:, :, None]
    surface = np.take_along_axis(index, best, axis=2)[:, :, 0]
    foot_gap = np.take_along_axis(gap, best, axis=2)[:, :, 0]
    report['failures'] = [k for k, ok in checks.items() if not ok]
    return packet(
        out,
        r,
        times,
        q,
        V,
        A,
        tau[:, r.iv],
        com,
        forces,
        pts,
        load,
        foot_gap,
        surface,
        active,
        residual,
        report,
    )


def validate(task):
    kind = task.terrain.kind
    if task.style.preset not in ('free', 'walk', 'stable') or task.style.min_support not in (0, 1):
        raise ValueError('G1 requires Free, Walk or Stable with minimum 0 or 1')
    if (task.style.preset == 'free') != (task.style.min_support == 0):
        raise ValueError('G1 Free uses 0 and Walk/Stable use 1')
    if kind not in ('ramp', 'stairs', 'rough', 'poles'):
        raise NotImplementedError(kind)
    if kind == 'poles':
        if task.solver.intervals != 42 or task.duration != (2.35, 6):
            raise ValueError('Use the original 42-interval G1 jump horizon')
        if task.style != MotionStyle(min_support=0, min_normal_force_n=5.0):
            raise ValueError('G1 poles only supports Free with 5 N and 1 mm support tolerances')
    if kind == 'stairs' and task.terrain != Stairs():
        raise NotImplementedError('G1 stair preset uses the six 30 cm by 15 cm steps')


def compile_g1(task, n, eps, previous=None):
    validate(task)
    kind = task.terrain.kind
    if kind == 'poles':
        from .g1_jump import load_seed, problem

        return problem(task.terrain.ordered, load_seed(task.solver.warm_start))
    patch = None
    if kind == 'rough':
        if previous is not None and 'patch' in previous:
            patch = previous['patch']
        else:
            _, target = biped.reference(task.terrain, biped.robot_fn(load_robot('g1')), n)
            patch = biped.patches(task.terrain, np.pad(target[[0, 6]], ((0, 0), (1, 1)), mode='edge'))
    opt, z, u, p, f, w = biped.build(task.terrain, task.style.preset, n, task.duration[1], eps, patch)
    if previous is not None:
        z = previous['x']
        if kind == 'stairs':
            opt.minimize(lambda u, prior: 100 * ca.sumsqr(u - prior), [u], params=[z[u]])
    return opt, z, u, p, f, w, patch


def solve_g1(task, out):
    validate(task)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    (out / 'config.json').write_text(json.dumps(task.config(), indent=2))
    kind = task.terrain.kind
    if kind == 'poles':
        from .g1_jump import solve_jump

        solve_jump(out, task.terrain.ordered, task.solver.warm_start, task.solver.max_iter)
        return jump_packet(out)
    previous = None
    if task.solver.warm_start:
        with np.load(task.solver.warm_start) as saved:
            previous = {k: saved[k] for k in saved.files}
    n = task.solver.intervals
    last = 7.0e-6 if kind == 'stairs' else 2.0e-6
    levels = [last] if previous is not None else [0.003, 0.0002, last]
    history = []
    for eps in levels:
        opt, z, u, p, f, _w, patch = compile_g1(task, n, eps, previous)
        opts = {
            'ipopt.mu_strategy': 'adaptive',
            'ipopt.bound_relax_factor': 1.0e-10,
            'ipopt.mu_max': min(0.0004, eps),
            'ipopt.bound_push': 1.0e-6,
            'ipopt.slack_bound_push': 1.0e-6,
        }
        if kind == 'stairs':
            opts.update(
                {'ipopt.mu_max': 1.0e-7, 'ipopt.bound_push': 1.0e-8, 'ipopt.slack_bound_push': 1.0e-8}
            )
        x, info = run_ipopt_nlp(
            opt, z, max_iter=task.solver.max_iter, tol=2e-6 if kind == 'stairs' else 1.0e-6, ipopt=opts
        )
        history.append(dict(info, epsilon=eps))
        (out / 'history.json').write_text(json.dumps(history, indent=2))
        previous = {'x': x}
        if kind == 'rough':
            previous['patch'] = biped.patches(task.terrain, x[p])
        if not info['ok']:
            np.savez_compressed(out / 'candidate.npz', x=x, U=x[u], F=x[f], T=task.duration[1])
            raise RuntimeError(f'Unconverged G1 {kind} candidate. See {out}/history.json')
    phase = {'U': x[u], 'F': x[f], 'T': task.duration[1], 'P': x[p]}
    if kind == 'rough':
        phase['patch'] = patch
    np.savez_compressed(out / 'solution.npz', **phase)
    return audit_walk(task, phase, out)


def verify_g1(task, out):
    validate(task)
    if task.terrain.kind == 'poles':
        from .g1_jump import audit, problem

        x = np.load(out / 'solution.npz')['x']
        audit(out, task.terrain.ordered, x, *problem(task.terrain.ordered, x))
        return jump_packet(out)
    with np.load(out / 'solution.npz') as saved:
        phase = {k: saved[k] for k in saved.files}
        phase['T'] = float(phase['T'])
    return audit_walk(task, phase, out)
