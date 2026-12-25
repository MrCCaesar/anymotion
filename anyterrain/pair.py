"""AnyTO full-body terrain collocation for two-support robots."""

import casadi as ca
import numpy as np

from anyto import MOTOR_KNEE, G
from anyto.collocation import run_ipopt_nlp
from anyto.nlp import NLP

from .pair_surface import ground, guess, rim, stones
from .spec import load_robot, profile
from .traverse import spline
from .wheel import kinematics

PAD = 0.00042


def model(r, terrain=None):
    """Euler spline derivatives mapped to AnyTO's local angular velocity."""
    sloped = terrain is not None and terrain.kind in ('rough', 'ramp')
    u, v, a = [ca.SX.sym(k, r.nv) for k in ('u', 'v', 'a')]
    sf = r.name == 'tron2_sf'
    f = ca.SX.sym('f', 12 if sf else 6)
    roll, pitch, _yaw = ca.vertsplit(u[3:6])
    x, y, z = ca.vertsplit(ca.sin(u[3:6] / 2))
    w, b, c = ca.vertsplit(ca.cos(u[3:6] / 2))
    quat = ca.vertcat(
        x * b * c - w * y * z, w * y * c + x * b * z, w * b * z - x * y * c, w * b * c + x * y * z
    )
    q = ca.vertcat(u[:3], quat, u[6:])
    omega = ca.vertcat(
        v[3] - v[5] * ca.sin(pitch),
        v[4] * ca.cos(roll) + v[5] * ca.sin(roll) * ca.cos(pitch),
        -v[4] * ca.sin(roll) + v[5] * ca.cos(roll) * ca.cos(pitch),
    )
    V = ca.vertcat(v[:3], omega, v[6:])
    A = ca.jtimes(V, v, a) + ca.jtimes(V, u, v)
    tree = r.tree
    R, O, P = tree.sx_frames_fk(q)
    xyz = []
    vel = []
    pose = []
    tilt = []
    if sf:
        tau = tree.sx_rnea(q, V, A)
        for j, e in enumerate(r.ee):
            sign = (-1) ** j
            rot = R[tree.frames[e.frame].parent_joint]
            tilt.append(sign * rot[2, 1])
            # Outer toe/heel spheres of the MJCF sole. Their world vertical
            # support points remain valid when the leg leans inwards.
            for i, (dx, dy) in enumerate(((0.110, -0.010), (-0.075, -0.017))):
                center = P[e.frame] + rot @ ca.DM([dx, sign * dy, -0.06874])
                p = center - (0.005 * ground(terrain, center)[1] if sloped else ca.vertcat(0, 0, 0.005))
                J = tree.sx_frame_jacobian_lwa(R, O, p, e.frame)[:3, :]
                tau -= J.T @ f[6 * j + 3 * i : 6 * j + 3 * i + 3]
                xyz.append(p)
                vel.append(J @ V)
            toe, heel = xyz[-2:]
            if sloped:
                toe = ca.vertcat(toe[:2], toe[2] - ground(terrain, toe)[0])
                heel = ca.vertcat(heel[:2], heel[2] - ground(terrain, heel)[0])
            pose.append(ca.vertcat((toe + heel) / 2, (toe - heel)[1:]))
    else:
        k = kinematics(r)
        tau = tree.sx_rnea(q, V, A) if sloped else k['inv_dyn'](q, V, A, f)
        axes = k['axes'](q)
        arm = k['offsets'](q)
        speed = k['kin'](q, V)[1]
        for j, e in enumerate(r.ee):
            sl = slice(j * 3, j * 3 + 3)
            axis = axes[sl]
            if sloped:
                hub = P[e.frame]
                offset, foot, lean = rim(terrain, hub, axis, e)
                J = tree.sx_frame_jacobian_lwa(R, O, hub, e.frame)
                tau -= J.T @ ca.vertcat(f[sl], ca.cross(offset, f[sl]))
                vel.append(J[:3, :] @ V + ca.cross(J[3:, :] @ V, offset))
                xyz.append(hub + offset)
                pose.append(foot)
                tilt.append((-1) ** j * lean)
                continue
            tilt.append((-1) ** j * axis[2])
            p = P[e.frame] + arm[sl]
            xyz.append(p)
            vel.append(speed[sl])
            pose.append(ca.vertcat(p, axis[0]))
    return ca.Function(
        'pair',
        [u, v, a, f],
        [q, V, A, tau, ca.vertcat(*pose), ca.vertcat(*xyz), ca.vertcat(*vel), ca.vertcat(*tilt)],
    )


def initial(r, t, fn, n, free):
    sf = r.name == 'tron2_sf'
    s = np.linspace(0, 1, n + 1)
    if t.kind != 'stairs':
        U, pos = guess(r, t, n, free, PAD)
        if r.name == 'beni':
            return U, pos
        xs, z = pos[:2], pos[2:]
    elif r.name == 'beni':
        run = max(0.5 * t.depth, 0.09)
        x = -run + s * ((t.steps - 1) * t.depth + 2 * run)
        xs = np.tile(x, (2, 1))
        if not free:
            xs += np.array([[1], [-1]]) * 0.22 * t.depth * (1 - np.cos(t.steps * 2 * np.pi * s))
            xs = np.maximum.accumulate(np.clip(xs, x[0], x[-1]), axis=1)
        d = xs[:, :, None] - t.edges
        z = t.height * np.clip((d + 0.057) / 0.048, 0, 1).sum(axis=2) + PAD
        U = np.zeros((r.nv, n + 1))
        U[0] = x + 0.016
        U[2] = np.mean(z, axis=0) + 0.11
        U[6:] = r.stance_q('stand')[7:, None]
        U[[8, 11]] = -(xs - x[0]) / 0.038
        return U, np.vstack((xs, z))
    else:
        x = t.length * s - t.depth / 2
        xs = x + np.array([[1], [-1]]) * 0.232 * t.depth * (1 - np.cos(t.steps * 2 * np.pi * s))
        xs = np.maximum.accumulate(np.clip(xs, x[0], x[-1]), axis=1)
        xs = xs - t.depth * (0.95 if sf else 0.7) * np.sin(2 * np.pi * (xs / t.depth + 0.5)) / (2 * np.pi)
        dz = xs[:, :, None] - t.edges
        z = t.height * np.clip((dz + 0.146) / 0.046, 0, 1).sum(axis=2) + PAD
        U = np.zeros((r.nv, n + 1))
        U[0] = x + (-0.034 if sf else 0.045)
        U[2] = x * t.height / t.depth + t.height / 2 + 0.59
        U[4] = 0.12
        U[6:] = r.stance_q('stand')[7:, None]
        U[[6, 9, 11, 14]] = np.tile([-1.0, 1.35] if sf else [0.78, -1.35], 2)[:, None]
        if not sf:
            U[[10, 15]] = xs / 0.1
    lane = 0.146 if sf else 0.18
    target = np.zeros(((5 if sf else 4) * 2, n + 1))
    for i, part in enumerate(np.split(target, 2)):
        part[:3] = np.array([xs[i], np.full(n + 1, (-1) ** i * lane), z[i]])
        if sf:
            part[3] = 0.007 * (-1) ** i
    indices = 6 + profile(r).leg_indices.ravel()
    u = ca.SX.sym('u', r.nv)
    p = fn(u, 0, 0, 0)[4]
    ik = ca.Function('ik', [u], [p, ca.jacobian(p, u)[:, indices]])
    for _ in range(16):
        y, J = ik(U)
        A = np.array(J).reshape(len(target), n + 1, -1).transpose(1, 0, 2)
        step = np.linalg.solve(A, (target - y.full()).T[:, :, None])[:, :, 0].T
        U[indices] += step / np.maximum(1, np.max(abs(step), axis=0) / 0.18)
        U[[9, 14]] = (1 if sf else -1) * np.maximum(0.18, abs(U[[9, 14]]))
    return U, np.vstack((xs, z))


def build(task, n, T, eps, seed=None):
    r = load_robot(task.robot)
    sf = r.name == 'tron2_sf'
    t = task.terrain
    m = 2 if sf else 1
    fn = model(r, t)
    stone = t.kind == 'step_stone'
    flat_param = t.kind in ('rough', 'ramp')
    rough_sole = sf and t.kind == 'rough'
    style = task.style
    stable = style.preset == 'stable'
    mg = r.mass * G
    dt = T / n
    beni = r.name == 'beni'
    field = stones(t, sf, beni) if stone else None
    ref, pos = initial(r, t, fn, n, style.preset == 'free')
    opt = NLP()
    U = opt.var(r.nv, n + 3)
    P = opt.var(4, n + 3)
    W = opt.var(2, n + 1, lb=0, ub=5)
    F = opt.var(6 * m, n + 1, lb=-5, ub=5)
    opt.bound(F[2::3], 0, 5)
    threshold = style.min_normal_force_n / mg
    if not beni:
        opt.bound(W[:, [0, -1]], max(0.023, threshold * 1.1), 2)
    if style.min_support == 2:
        opt.bound(W, 1.1 * threshold, 2)
    minimum = max(0.034 if beni else 0.52, 2.1 * threshold) if style.min_support else 0
    opt.bound(U[6:], r.qlo[:, None] + 0.001, r.qhi[:, None] - 0.001)
    opt.bound(U[1], -0.24, 0.24)
    angle = 1.05 if beni and t.kind == 'stairs' and t.height > 0.05 and not style.min_support else 0.48
    opt.bound(U[3:6], -angle, angle)
    if style.max_pitch_deg is not None:
        limit = np.deg2rad(style.max_pitch_deg)
        opt.bound(U[4], -limit, limit)
    opt.bound(P[:2], pos[0, 0], pos[0, -1])
    if stone:
        opt.bound(P[2:], min(t.heights) + PAD, max(t.heights) + 0.2)
    else:
        opt.bound(P[2:], PAD, 0.2 if flat_param else t.rise + 0.2)
    for i in [0, -1]:
        end = pos[:, i, None]
        opt.bound(P[:, :3] if i == 0 else P[:, -3:], end, end)
    opt.subject_to(lambda l, h: [(l - h, 0, 0)], [U[:, [0, -3]], U[:, [2, -1]]])
    if not sf:
        opt.bound(U[6 + np.array(profile(r).wheel_indices), 1], 0, 0)
    if beni:
        opt.bound(U[[3, 5]], -0.55, 0.55)
        opt.bound(U[[7, 10]], -0.78, 0.60)
        opt.bound(U[1, [1, -2]], 0, 0)
        if flat_param:
            opt.bound(U[[1, 3, 5]], 0, 0)

    def constraints(l, b, h, p1, p2, p3, f, w):
        u, v, a = spline(l, b, h, dt)
        q, V, _, tau, pose, _xyz, vel, tilt = fn(u, v, a, f * mg)
        p = (p1 + 4 * p2 + p3) / 6
        parts = ca.horzsplit(ca.reshape(pose, -1, 2))
        points = ca.reshape(f, 3, -1)
        loads = ca.sum1(ca.reshape(points[2, :], m, 2)).T
        if flat_param:
            local = []
            for point, force in zip(ca.horzsplit(ca.reshape(_xyz, 3, -1)), ca.horzsplit(points)):
                _, N = ground(t, point)
                T = ca.vertcat(N[2], 0, -N[0])
                T /= ca.norm_2(T)
                local.append(ca.horzcat(T, ca.cross(N, T), N).T @ force)
            points = ca.horzcat(*local)
        normal = points[2, :]
        shear = points[:2, :]
        cone = ca.vertcat(
            *[
                (0.48 if rough_sole else 0.55) * normal
                - np.cos(angle) * shear[0, :]
                - np.sin(angle) * shear[1, :]
                for angle in np.arange(8) * np.pi / 4
            ]
        )
        rates = V[r.iv] / r.w_max
        effort = tau[r.iv] / r.tau_max
        eq = []
        lateral = []
        for j, d in enumerate(parts):
            side = (-1) ** j
            if sf and t.kind != 'stairs':
                eq.append(d[[0, 2, 3, 4]] - ca.vertcat(p[j], p[j + 2], 0.007 * side, 0))
                lateral.extend([(side * d[1], 0.095, 0.22), (vel[6 * j + 1] * w[j], -0.003, 0.003)])
                continue
            if beni:
                eq.append(d[[0, 2]] - p[[j, j + 2]])
                continue
            eq.append(
                d
                - ca.vertcat(
                    p[j], side * (0.146 if sf else 0.18), p[j + 2], ca.DM([0.007 * side, 0]) if sf else 0
                )
            )
        rows = [
            *lateral,
            (ca.vertcat(*eq), 0, 0),
            (tau[:6] / mg, 0, 0),
            (w - loads, 0, 0),
            (ca.sum1(w), minimum, style.max_total_force_bw or (7 if beni else 2)),
            (cone, 0, np.inf),
            (rates, -0.94, 0.94),
            (effort, -0.95, 0.95),
            (rates + (1 - MOTOR_KNEE) * effort, -0.96, 0.96),
        ]
        if rough_sole:
            R, _, centers = r.tree.sx_frames_fk(q)
            for i, foot in enumerate(r.ee):
                rot = R[r.tree.frames[foot.frame].parent_joint]
                for dx, dy, rad in [
                    (0.11, -0.069, 0.005),
                    (-0.075, -0.068, 0.005),
                    (0.0175, -0.022, 0.01),
                    (0.0175, -0.060, 0.01),
                ]:
                    xyz = centers[foot.frame] + rot @ ca.DM([dx, (-1) ** i * dy, rad - 0.07374])
                    height, N = ground(t, xyz)
                    rows.append(((xyz[2] - height) * N[2], rad + 0.00020, np.inf))
        if not sf:
            tol = 0.003 if beni else 0.0005
            rows.append((vel[::3], -tol, tol))
        if beni:
            if not flat_param:
                rows.append((vel[1::3] * w, -0.003, 0.003))
            if t.kind != 'stairs':
                return rows
            # Keep both lower corners of the chassis above nearby treads.
            for bx in [-0.08, 0.07]:
                x = u[0] + bx * ca.cos(u[4]) - 0.035 * ca.sin(u[4])
                z = u[2] - bx * ca.sin(u[4]) - 0.035 * ca.cos(u[4])
                floor = 0
                for i, edge in enumerate(t.edges):
                    floor = ca.fmax(floor, t.height * (i + 1) - 250 * ca.fmax(0, edge - x - 0.005) ** 2)
                rows.append((z - floor, 0.003, np.inf))
        else:
            rows.append((tilt, -0.6, 0 if sf else -0.035))
        return rows

    args = [U[:, :-2], U[:, 1:-1], U[:, 2:], P[:, :-2], P[:, 1:-1], P[:, 2:], F, W]
    opt.subject_to(constraints, args)

    if rough_sole and seed is not None and eps <= 1e-5:
        from .sf_clearance import add_clearance

        add_clearance(opt, r, t, fn, U, seed)

    if sf and t.kind != 'stairs' and eps <= 1.0e-5:

        def center(a, b, c, d, l, h):
            u = (a + 23 * b + 23 * c + d) / 48
            v = (-a - 5 * b + 5 * c + d) / (8 * dt)
            acc = (a - b - c + d) / (2 * dt**2)
            f = (l + h) / 2
            _, _, _, tau, _, _, vel, _ = fn(u, v, acc, mg * f)
            slip = ca.reshape(vel, 3, -1) @ ca.diag(f[2::3])
            return 850 * ca.sumsqr(tau[:6] / mg) + 8 * ca.sumsqr(slip)

        opt.minimize(center, [U[:, :-3], U[:, 1:-2], U[:, 2:-1], U[:, 3:], F[:, :-1], F[:, 1:]])

    def support(p, *weights):
        x, z = p[:2], p[2:] - PAD
        if flat_param:
            # Only three knot heights contain this cubic control point.
            if rough_sole:
                weights = weights[1:-1]
            return [(sum(weights) * z, -np.inf, eps)]
        if stone:
            dist = field(ca.vertcat(x, z))[0]
            return [(sum(weights) * (ca.sqrt(dist + 1e-8) - 1e-4), -np.inf, eps)]
        margin = 0.039 if beni and style.min_support else 0.041 if beni else 0.115
        outside = ca.fmax(0, x + margin)
        dist = z**2 + outside**2
        for i, edge in enumerate(t.edges):
            outside = ca.fmax(0, edge + (0.11 if sf else 0.002) - x) + ca.fmax(0, x - edge - t.depth + margin)
            if i == t.steps - 1:
                outside = ca.fmax(0, edge + (0.11 if sf else 0.002) - x)
            dist = ca.fmin(dist, (z - (i + 1) * t.height) ** 2 + outside**2)
        if beni and style.min_support:
            weights = weights[1:-1]
        return [(sum(weights) * (ca.sqrt(dist + 1e-8) - 1e-4), -np.inf, eps)]

    opt.subject_to(support, [P[:, 3:-3], *[W[:, j : n - 3 + j] for j in range(5)]])
    if (sf or (beni and style.min_support)) and eps > 1e-5 and (t.kind == 'stairs' or seed is None):

        def pressure(p, *w):
            return (850 if sf else 75) * ca.sum1(support(p, *w)[0][0])

        opt.minimize(pressure, [P[:, 3:-3], *[W[:, j : n - 3 + j] for j in range(5)]])
        if sf:
            opt.minimize(
                lambda a, b, *w: 500 * ca.dot(b - a, sum(w)),
                [P[:2, 2:-3], P[:2, 3:-2], *[W[:, j : n - 2 + j] for j in range(4)]],
            )

    def clear(a, b, c, d):
        rows = []
        # A heel can cross the edge of a higher platform between quarter points.
        samples = 8 if sf and stone else 4
        for s in np.arange(samples) / samples:
            p = (
                (1 - s) ** 3 * a
                + (4 - 6 * s * s + 3 * s**3) * b
                + (1 + 3 * s + 3 * s * s - 3 * s**3) * c
                + s**3 * d
            ) / 6
            x, z = p[:2], p[2:]
            if stone:
                rows.append((z - field(p)[1], 0.00032, np.inf))
                continue
            lower = 0 * x
            for i, edge in enumerate(t.edges):
                dx = x - edge
                if beni:
                    lower = ca.fmax(lower, t.height * (i + 1) - 860 * ca.fmax(0, -dx - 0.029) ** 2)
                else:
                    lower = ca.fmax(
                        lower,
                        t.height * (i + 1)
                        - (170 if sf else 119) * ca.fmax(0, -dx - (0.103 if sf else 0.068)) ** 2,
                    )
            rows.append((z - lower, 0.00032, np.inf))
        return rows

    if not flat_param:
        opt.subject_to(clear, [P[:, :-3], P[:, 1:-2], P[:, 2:-1], P[:, 3:]])

    def move(a, b, *w):
        rows = [(b - a, -0.02 if beni and style.min_support else 0, 0.11)]
        if sf:
            rows.append(((b - a) * sum(w), -np.inf, eps))
        return rows

    opt.subject_to(move, [P[:2, 2:-3], P[:2, 3:-2], *[W[:, j : n - 2 + j] for j in range(4)]])
    if seed is not None and not beni:
        # Keep the clearance samples local to the warm trajectory.
        weight = 2070 if rough_sole and eps <= 1e-5 else 70
        if sf and stone and eps <= 1e-5:
            # Local full-body correction. No load or foothold is fixed to the seed.
            weight += 1000
            opt.minimize(lambda f, ref: 10 * ca.sumsqr(f - ref), [F], params=[seed['F']])
        opt.minimize(lambda u, ref: weight * ca.sumsqr(u - ref), [U], params=[seed['U']])

    def cost(l, b, h, prior):
        u, v, a = spline(l, b, h, dt)
        if beni:
            return (
                65 * ca.sumsqr(u[:3] - prior[:3])
                + (2 if stable else 0.3) * ca.sumsqr(u[3:6])
                + 0.000008 * ca.sumsqr(v)
                + 0.000000005 * ca.sumsqr(a)
                + 0.00002 * ca.sumsqr(a[:3])
            )
        return (
            15 * ca.sumsqr(u[:3] - prior[:3])
            + (9 if stable else 1) * ca.sumsqr(u[3:6])
            + 0.0008 * ca.sumsqr(v)
            + 0.000006 * ca.sumsqr(a)
            + (0.004 if stable else 0.0005) * ca.sumsqr(a[:6])
        )

    opt.minimize(cost, args[:3], params=[ref])
    opt.minimize(lambda l, h: (0.3 if stable else 0.04) * ca.sumsqr(h - l), [F[:, :-1], F[:, 1:]])
    opt.minimize(
        lambda w, f: (0.16 if stable else 0.009) * ca.sumsqr(w[0] - w[1]) + 0.008 * ca.sumsqr(f), [W, F]
    )

    def path(p, x):
        if t.kind != 'stairs':
            return 5 * ca.sumsqr(p[:2] - x) + (8 if flat_param else 1) * ca.sumsqr(p[2:] - PAD)
        return 5 * ca.sumsqr(p[:2] - x) + 15 * ca.sumsqr(p[2:] - (p[:2] + 0.5 * t.depth) * t.height / t.depth)

    opt.minimize(path, [P[:, 1:-1]], params=[ref[:1] + (-0.016 if beni else 0.034 if sf else -0.045)])
    x0 = np.zeros(opt.nx)
    x0[U] = np.pad(ref, ((0, 0), (1, 1)), mode='edge')
    x0[P] = np.pad(pos, ((0, 0), (1, 1)), mode='edge')
    x0[W] = 0.5
    x0[F[2::3]] = 0.5 / m
    ids = {'U': U, 'P': P, 'F': F, 'W': W}
    if seed is not None:
        for k, i in ids.items():
            x0[i] = seed[k]
    return opt, x0, ids


def optimize_pair(task, out):
    """Solve a chosen horizon, then reduce between-knot dynamics defects."""
    import json

    from .pair_check import audit
    from .pair_refine import correct_wheel_loads, refine

    r = load_robot(task.robot)
    config = task.solver
    T = task.duration[1]
    n = config.intervals
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(task.config(), indent=2))
    seed = None
    if config.warm_start:
        with np.load(config.warm_start) as data:
            seed = {k: data[k] for k in ('U', 'F', 'W', 'P')}
        if seed['U'].shape != (r.nv, n + 3) or seed['F'].shape != (12 if r.name == 'tron2_sf' else 6, n + 1):
            raise ValueError('Initial guess must use the selected robot and interval count')
    final = {'tron2_sf': (5e-6, 5e-7), 'tron2_wf': (3e-6, 1e-6), 'beni': (5e-6, 2e-7)}
    stages = [] if seed is not None else [(5e-3, 5e-5), (1e-4, 2e-6)]
    polish = r.name == 'beni' and task.style.min_support and task.course_id == 'stairs_03'
    if task.terrain.kind in ('rough', 'ramp') and seed is None and r.name != 'tron2_sf':
        stages = [(5e-4, 1e-4)] if r.name == 'beni' else [(2e-4, 1e-5)]
    standard_jump = task.robot == 'beni' and task.course_id == 'step_stone' and task.style.preset == 'free'
    capped_stones = (
        task.robot == 'beni'
        and task.course_id == 'step_stone_03'
        and task.style.min_support
        and task.style.max_total_force_bw is not None
    )
    sf_stones = r.name == 'tron2_sf' and task.terrain.kind == 'step_stone'
    history = []
    for eps, mu in stages + [final[r.name]]:
        opt, x0, ids = build(task, n, T, eps, seed)
        opts = {'ipopt.mu_strategy': 'adaptive', 'ipopt.mu_max': mu, 'ipopt.bound_relax_factor': 1e-10}
        for k in ('bound_push', 'bound_frac', 'slack_bound_push', 'slack_bound_frac'):
            opts['ipopt.' + k] = min(mu, 0.0001)
        if sf_stones and seed is not None and eps <= 1e-5:
            opts['ipopt.slack_bound_push'] = opts['ipopt.slack_bound_frac'] = 2e-5
        x, info = run_ipopt_nlp(opt, x0, max_iter=config.max_iter, tol=1e-6, ipopt=opts)
        seed = {k: x[idx] for k, idx in ids.items()}
        history.append(dict(info, n=n, epsilon=eps, T=T))
        (out / 'history.json').write_text(json.dumps(history, indent=2))
        # An iteration-limited warm iterate can seed the feasibility solve.
        # Never report it as converged. The corrected mesh must pass every gate.
        recoverable = info['status'] == 'Maximum_Iterations_Exceeded' and (
            (polish and info['inf_pr_last'] < 0.0003) or (capped_stones and info['inf_pr_last'] < 0.0005)
        )
        if not info['ok'] and not recoverable and (eps == final[r.name][0] or info['inf_pr_last'] > 0.02):
            np.savez_compressed(out / 'candidate.npz', T=T, **seed)
            raise RuntimeError(f'Unconverged traversal candidate. See {out}/history.json')
    levels = {'tron2_sf': 2, 'tron2_wf': 3, 'beni': 3 if polish else 4}[r.name]
    if task.terrain.kind in ('ramp', 'rough'):
        levels = 0 if r.name == 'tron2_sf' else 2
    if sf_stones:
        levels = 1
    if standard_jump:
        levels = 5
    history[-1]['subdivisions'] = levels
    (out / 'history.json').write_text(json.dumps(history, indent=2))
    phase = dict(seed, T=T)
    np.savez_compressed(out / 'coarse.npz', **phase)
    if levels:
        phase = refine(
            r,
            phase,
            levels,
            iterations=10 if standard_jump or capped_stones else 9 if polish else 3,
            support_task=task if polish or standard_jump or capped_stones else None,
            terrain=task.terrain,
        )
    if capped_stones:
        phase = correct_wheel_loads(r, task, phase)
    report = audit(task, phase, out)
    history[-1]['physical_acceptance'] = not report['failures']
    (out / 'history.json').write_text(json.dumps(history, indent=2))
    name = 'candidate' if report['failures'] else 'solution'
    np.savez_compressed(out / (name + '.npz'), **phase)
    return report
