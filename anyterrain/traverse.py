"""Cubic spline collocation in Cartesian leg coordinates for straight crossings."""

import json
from pathlib import Path

import casadi as ca
import numpy as np
from scipy.interpolate import RectBivariateSpline

from anyto.collocation import run_ipopt_nlp
from anyto.dynamics import G
from anyto.nlp import NLP

from .spec import MotionStyle, SolverConfig, TerrainTask, load_robot
from .spec import profile as robot_profile
from .terrain import Ramp, RoughTerrain, StepStone


def course(kind, scale=1.0):
    if scale == 0.3:
        t = StepStone()
        return {
            'ramp': Ramp(length=0.9, width=0.6, angle_deg=25),
            'rough': RoughTerrain(
                length=0.9, width=0.6, amplitude=0.03, correlation_length=0.09, resolution=0.9 / 240, seed=9
            ),
            'step_stone': StepStone(
                depth=0.135, width=0.3, gap=0.045, heights=tuple(h * scale for h in t.heights)
            ),
        }[kind]
    if scale != 1:
        raise ValueError('Invalid course scale')
    return {
        'ramp': Ramp(length=3.0, angle_deg=25),
        'rough': RoughTerrain(length=3.0, amplitude=0.10, correlation_length=0.30, resolution=0.0125, seed=9),
        'step_stone': StepStone(),
    }[kind]


def crossing_task(robot, kind, style=None, warm_start=None, max_time=None, scale=1.0):
    """Reference meshes and fixed horizons, ordered by requested support style."""
    from .spec import PAIR

    style = style or MotionStyle('hybrid' if robot in ('as2w', 'l2w', 'tron2_wf', 'beni') else 'walk')
    if scale != 1 and robot != 'beni':
        raise ValueError('Only Beni supports scaled courses')
    if robot in (*PAIR, 'l2', 'l2w'):
        if style.preset not in robot_profile(load_robot(robot)).styles:
            raise ValueError('Invalid crossing style for this robot')
        key = kind + ('_03' if scale == 0.3 else '')
        saved = Path('outputs/anyterrain/phase5') / robot / key / style.preset / 'config.json'
        if warm_start is None and saved.exists():
            previous = TerrainTask.read(saved)
            if previous.terrain == course(kind, scale) and Path(saved.parent / 'seed.npz').exists():
                return TerrainTask(
                    robot, previous.terrain, style, (1.5, max_time or previous.duration[1]), previous.solver
                )
    if robot in PAIR:
        idx = {'free': 0, 'walk': 1, 'hybrid': 1, 'stable': 2}[style.preset]
        if robot == 'tron2_sf':
            n, T = (360, 13) if kind == 'step_stone' else (216, 8.5)
        elif kind == 'step_stone':
            n, T = (240, 9) if robot == 'tron2_wf' else (192, 3.6 if scale == 0.3 else 6.5)
        else:
            n, T = (
                68 if kind == 'ramp' else 100,
                5.2 if robot == 'tron2_wf' else 2.1 if scale == 0.3 else 4.3,
            )
        if warm_start:
            with np.load(warm_start) as initial:
                n = initial['U'].shape[1] - 3
        return TerrainTask(
            robot,
            course(kind, scale),
            style,
            (1.5, max_time or round(T * (0.9 + idx * 0.1), 3)),
            SolverConfig(n, warm_start),
        )
    presets = {
        ('as2', 'ramp'): ((136, 9), (148, 15), (246, 28)),
        ('as2', 'rough'): ((136, 9), (148, 15), (246, 24)),
        ('as2', 'step_stone'): ((204, 16), (212, 20), (448, 38)),
        ('as2w', 'ramp'): ((60, 5.4), (56, 6.5), (62, 9)),
        ('as2w', 'rough'): ((54, 4.6), (60, 6.5), (64, 9)),
        ('as2w', 'step_stone'): ((168, 13), (188, 17), (336, 31)),
    }
    idx = {'free': 0, 'walk': 1, 'hybrid': 1, 'crawl': 2}[style.preset]
    source = {'l2': 'as2', 'l2w': 'as2w'}.get(robot, robot)
    n, T = presets[source, kind][idx]
    seed = Path('outputs/anyterrain/phase3') / robot / kind / style.preset / 'seed.npz'
    if source != robot:
        seed = Path('outputs/anyterrain/phase3') / source / kind / style.preset / 'solution.npz'
    if warm_start is None and seed.is_file():
        warm_start = str(seed)
    return TerrainTask(
        robot, course(kind), style, (1.5, T if max_time is None else max_time), SolverConfig(n, warm_start)
    )


def tracks(r):
    return np.array(r.symbolic()['ee_xy'](r.stance_q('Q'))).ravel()[1::2]


def rough_tracks(terrain, r):
    # Sweep the sphere / horizontal finite cylinder along each wheel track.
    gx, gy, h = terrain.grid
    surf = RectBivariateSpline(gx, gy, h)
    x = np.linspace(0, terrain.length, 601)
    rad = r.ee[0].radius
    for y in tracks(r)[:2]:
        a, b = x.copy(), np.full_like(x, y)
        for _ in range(12):
            sx = surf.ev(a, b, dx=1)
            sy = surf.ev(a, b, dy=1)
            if bool(r.spec['continuous']):
                if r.name == 'l2w':
                    sy = surf.ev(a, np.full_like(a, y), dy=1)
                b = y + r.ee[0].half_width * np.tanh(sy / 0.018)
                a = x + rad * sx / np.sqrt(1 + sx * sx)
            else:
                den = np.sqrt(1 + sx * sx + sy * sy)
                a, b = x + rad * sx / den, y + rad * sy / den
        height = surf.ev(a, b) + np.sqrt(
            rad**2 - (a - x) ** 2 - (0 if bool(r.spec['continuous']) else (b - y) ** 2)
        )
        yield np.vstack([x, height, a - x, b - y, surf.ev(a, b, dx=1), surf.ev(a, b, dy=1)])


def profile(r, t):
    x = ca.SX.sym('x')
    if isinstance(t, StepStone):
        rad = r.ee[0].radius
        fn = ca.Function('platform', [x], [rad, ca.vertcat(0.0, 0.0, -rad), ca.vertcat(0, 0, 1.0)])
        return [fn] * 4
    if isinstance(t, Ramp):
        a = np.deg2rad(t.angle_deg)
        radius = r.ee[0].radius
        h = x * np.tan(a) + radius / np.cos(a)
        fn = ca.Function(
            'slope',
            [x],
            [h, ca.vertcat(radius * np.sin(a), 0, -radius * np.cos(a)), ca.vertcat(-np.sin(a), 0, np.cos(a))],
        )
        return [fn] * 4
    if isinstance(t, RoughTerrain):
        result = []
        for grid, h, dx, dy, sx, sy in rough_tracks(t, r):

            def field(y, grid=grid):
                stride = 2 if r.name == 'l2w' else 8
                return ca.interpolant('field', 'bspline', [grid[::stride]], y[::stride], {'degree': [5]})(x)

            height = field(h)
            vec = ca.vertcat(-field(sx), -field(sy), 1.0)
            u = field(dx)
            v = r.ee[0].half_width * ca.tanh(field(sy) / 0.018) if r.name == 'as2w' else field(dy)
            w = -ca.sqrt(r.ee[0].radius ** 2 - u**2 - (v**2 if not r.spec['continuous'] else 0.0))
            result.append(ca.Function('track', [x], [height, ca.vertcat(u, v, w), vec / ca.norm_2(vec)]))
        return result * 2
    raise ValueError(t)


def model(r, t):
    # Each evaluation includes the floating base, every joint and all four
    # force wrenches. Eliminate leg angles using the analytic bent-knee branch.
    wheeled = bool(r.spec['continuous'])
    profiles = profile(r, t)
    u, du, ddu = [ca.SX.sym(k, 12) for k in ('u', 'du', 'ddu')]
    rpy = u[3]
    c, s = ca.cos(rpy), ca.sin(rpy)
    p = ca.vertcat(u[:3], 0, ca.sin(rpy / 2), 0, ca.cos(rpy / 2))
    joints = []
    arms = []
    normals = []
    hubs = []
    reach = []
    spins = []
    lanes = tracks(r)
    for i, e in enumerate(r.ee):
        x = u[4 + i]
        height, arm, normal = profiles[i](x)
        z = height + u[8 + i]
        y = lanes[i]
        point = ca.vertcat(x, y, z)
        vec = point - u[:3]
        j = r.tree.frames[e.frame].parent_joint - int(wheeled)
        hip, thigh, calf = r.tree.joints[j - 2 : j + 1]
        dx = c * vec[0] - s * vec[2] - hip.p[0]
        dy = vec[1] - hip.p[1]
        dz = s * vec[0] + c * vec[2]
        off = thigh.p[1] + (r.tree.frames[e.frame].p[1] if wheeled else 0.0)
        l1 = -calf.p[2]
        l2 = -(r.tree.joints[j + 1].p[2] if wheeled else r.tree.frames[e.frame].p[2])
        down = ca.sqrt(ca.fmax(0.001, dy**2 + dz**2 - off**2))
        roll = ca.atan2(dy, -dz) - ca.atan2(off, down)
        cosine = (dx * dx + dy * dy + dz * dz - off**2 - l1 * l1 - l2 * l2) / (2 * l1 * l2)
        knee = -ca.acos(ca.fmin(0.9999, ca.fmax(-0.9999, cosine)))
        pitch = ca.atan2(-dx, down) - ca.atan2(l2 * ca.sin(knee), l1 + l2 * ca.cos(knee))
        joints.extend([roll, pitch, knee])
        if wheeled:
            joints.append(0.0)
            spins.append(ca.sqrt(1 + ca.jacobian(height, u)[4 + i] ** 2) * du[4 + i] / e.radius)
        arms.append(arm)
        normals.append(normal)
        hubs.append(point)
        reach.extend([cosine, -dz])
    mapping = robot_profile(r)
    order = [k for foot in mapping.supports for k in foot.joint_indices]
    q = ca.vertcat(p, *[joints[k] for k in np.argsort(order)])
    dq = ca.jtimes(q, u, du)
    v = ca.vertcat(du[:3], 0, du[3], 0, dq[7:])
    if wheeled:
        for i, k in enumerate(r.iv[list(mapping.wheel_indices)]):
            v[k] = spins[i] - du[3] - v[k - 2] - v[k - 1]
    a = ca.jtimes(v, u, du) + ca.jtimes(v, du, ddu)
    force = ca.SX.sym('F', 12)
    tau = r.tree.sx_rnea(q, v, a)
    R, O, P = r.tree.sx_frames_fk(q)
    velocities = []
    for i, e in enumerate(r.ee):
        J = r.tree.sx_frame_jacobian_lwa(R, O, P[e.frame], e.frame)
        fi = force[3 * i : 3 * i + 3]
        tau -= J.T @ ca.vertcat(fi, ca.cross(arms[i], fi))
        velocities.append(J[:3, :] @ v + ca.cross(J[3:, :] @ v, arms[i]))
    return ca.Function(
        'body',
        [u, du, ddu, force],
        [
            q,
            v,
            a,
            tau,
            ca.vertcat(*normals),
            ca.vertcat(*hubs),
            ca.vertcat(*arms),
            ca.vertcat(*velocities),
            ca.vertcat(*reach),
        ],
    )


def spline(l, m, h, dt):
    return (l + 4 * m + h) / 6, (h - l) / (2 * dt), (h - 2 * m + l) / dt**2


def clearance(task):
    # Leave room for the full tyre across concave lateral terrain profiles.
    return 0.00059 if task.robot == 'l2w' and task.terrain.kind == 'rough' else 0.00032


def build(task, ref, dt, eps):
    r = load_robot(task.robot)
    terrain = task.terrain
    wheel = bool(r.spec['continuous'])
    fn = model(r, terrain)
    n = ref.shape[1] - 1
    mg = r.mass * G
    # U: base xyz and pitch, four world x coordinates, then four
    # hub height offsets. F: one free 3D force per limb in body weights.
    opt = NLP()
    U = opt.var(12, n + 3)
    F = opt.var(12, n + 1, lb=-1.6, ub=1.6)
    stones = isinstance(terrain, StepStone)
    if stones:
        opt.bound(U[8:], min(terrain.heights) + 0.00032, max(terrain.heights) + 0.12)
    else:
        opt.bound(U[8:], clearance(task), 0.12)
    opt.bound(U[4:8], 0.015, terrain.length - 0.015)
    opt.bound(U[1], -0.12, 0.12)
    if wheel:
        opt.bound(U[1], 0, 0)
    opt.bound(U[3], -0.60, 0.45)
    for j in [0, -1]:
        ids = U[:, :3] if j == 0 else U[:, -3:]
        opt.bound(ids, ref[:, j, None], ref[:, j, None])
    opt.bound(F[2::3], 0, 1.5)

    # Inscribe an octagonal friction cone in the local frame.
    def rows(l, m, h, f):
        u, v, a = spline(l, m, h, dt)
        _q, dq, _, tau, N, _, _, _, reach = fn(u, v, a, f * mg)
        load = f[2::3]
        normal = ca.sum1(ca.reshape(f * N, 3, 4)).T
        cone = []
        for i in range(4):
            ni = N[3 * i : 3 * i + 3]
            tangent = ca.vertcat(ni[2], 0, -ni[0])
            tangent /= ca.norm_2(tangent)
            lateral = ca.cross(ni, tangent)
            tx = ca.dot(tangent, f[3 * i : 3 * i + 3])
            ty = ca.dot(lateral, f[3 * i : 3 * i + 3])
            cone.extend(
                0.91 * terrain.friction * normal[i] - tx * np.cos(theta) - ty * np.sin(theta)
                for theta in np.arange(8) * np.pi / 4
            )
        friction = ca.vertcat(*cone)
        result = [
            (tau[:6] / mg, 0, 0),
            (tau[r.iv] / r.tau_max, -0.92, 0.92),
            (dq[r.iv] / r.w_max, -0.92, 0.92),
            (reach[::2], -0.91, 0.54),
            (reach[1::2], 0.09, 0.46),
            (normal, 0, np.inf),
            (friction, -1e-10, np.inf),
            (ca.sum1(load), 0, task.style.max_total_force_bw or 2.0),
        ]
        if r.name in ('l2', 'l2w'):
            result.append((_q[r.iq], r.qlo + 0.018, r.qhi - 0.018))
        if stones and r.name == 'l2' and task.style.min_support >= 3:
            # Enclose the proximal cross section of each shank's MJCF box
            # in a sphere. Keep it clear of the lip on descending steps.
            R, O, _ = r.tree.sx_frames_fk(_q)
            for e in r.ee:
                j = r.tree.frames[e.frame].parent_joint
                tip = O[j] + R[j] @ ca.DM([-0.006254, 0, -0.007456])
                lower = min(terrain.heights)
                for left, height in zip(terrain.edges, terrain.heights):
                    dx = ca.fabs(tip[0] - left - terrain.depth / 2) - terrain.depth / 2
                    lower = ca.fmax(lower, height - 180 * ca.fmax(0, dx - 0.008) ** 2)
                result.append((tip[2] - lower, 0.013, np.inf))
        if task.style.min_support:
            from itertools import combinations

            size = 5 - task.style.min_support
            comb = ca.vertcat(*[sum(normal[i] for i in ids) for ids in combinations(range(4), size)])
            result.append((comb, size * (task.style.min_normal_force_n + 3.0) / mg, np.inf))
        return result

    args = [U[:, :-2], U[:, 1:-1], U[:, 2:], F]
    opt.subject_to(rows, args)

    def cost(l, m, h, f, prior):
        _u, v, a = spline(l, m, h, dt)
        return (
            15 * ca.sumsqr(m[:3] - prior[:3])
            + 1.2 * (m[3] - prior[3]) ** 2
            + 2 * ca.sumsqr(m[4:8] - prior[4:8])
            + 0.015 * ca.sumsqr(v[:4])
            + 0.01 * ca.sumsqr(a[:4])
            + 0.00025 * ca.sumsqr(a[4:])
            + 0.04 * ca.sumsqr(v[4:])
            + 0.08 * ca.sumsqr(f)
            + 25 * ca.sumsqr(m[8:] - 0.00035)
        )

    opt.minimize(cost, args, params=[ref])
    opt.minimize(lambda l, h: 0.14 * ca.sumsqr(h - l), [F[:, :-1], F[:, 1:]])
    if stones:
        field = stone_field(terrain, r)

        def ground(x, z):
            height, void = field(x)
            return [(z - height - 0.45 * void, 0.00032, np.inf)]

        opt.subject_to(ground, [U[4:8], U[8:]])

        def stones_contact(x, z, f1, f2, f3, f4, f5):
            height, void = field(x)
            w = f1 + f2 + f3 + f4 + f5
            return [(w * (z - height - 0.00032 + void), -np.inf, eps)]

        opt.subject_to(
            stones_contact, [U[4:8, 3:-3], U[8:, 3:-3], *[F[2::3, i : n - 3 + i] for i in range(5)]]
        )

        def air(l, h):
            height, void = field(l[4:8])
            target = 0.00032 + 0.66 * void + (0.08 if wheel else 0.27) * (h[4:8] - l[4:8])
            return 180 * ca.sumsqr(l[8:] - height - target)

        opt.minimize(air, [U[:, :-1], U[:, 1:]])
        if wheel:
            opt.subject_to(
                lambda front, rear: [(front - rear, 2 * r.ee[0].radius + 0.007, np.inf)], [U[4:6], U[6:8]]
            )
            opt.subject_to(lambda l, h: [(h - l, 0, 0.115)], [U[4:8, 2:-3], U[4:8, 3:-2]])
    if wheel and not stones:
        opt.subject_to(lambda l, h: [(h - l, 0, 0.14)], [U[4:8, 2:-3], U[4:8, 3:-2]])
        opt.subject_to(lambda g, f: [((g - clearance(task)) * f, -np.inf, eps)], [U[8:, 1:-1], F[2::3]])
        opt.minimize(lambda g, f: 1000 * ca.dot(g, f), [U[8:, 1:-1], F[2::3]])
    if not wheel:
        # Four neighbouring force knots overlap the support of each spline increment.
        def move(l, h, f1, f2, f3, f4):
            delta = h[4:8] - l[4:8]
            w = f1 + f2 + f3 + f4
            return [(delta, 0, 0.129 if stones else 0.24), (delta * w, -np.inf, eps)]

        opt.subject_to(
            move, [U[:, 2:-3], U[:, 3:-2], F[2::3, :-3], F[2::3, 1:-2], F[2::3, 2:-1], F[2::3, 3:]]
        )
    if not wheel and not stones:
        opt.minimize(
            lambda l, h: 150 * ca.sumsqr(0.5 * (h[8:] + l[8:]) - 0.00032 - 0.31 * (h[4:8] - l[4:8])),
            [U[:, :-1], U[:, 1:]],
        )

        def gap(g, f1, f2, f3, f4, f5):
            return [((g - 0.00032) * (f1 + f2 + f3 + f4 + f5), -np.inf, eps)]

        opt.subject_to(gap, [U[8:, 3:-3], *[F[2::3, i : n - 3 + i] for i in range(5)]])
    return opt, U, F


def start(task, n):
    if task.solver.warm_start:
        with np.load(task.solver.warm_start) as saved:
            if task.robot in ('l2', 'l2w') and 'U' in saved and saved['U'].shape == (12, n + 3):
                ref = saved['U'][:, 1:-1]
                if task.terrain.kind != 'step_stone':
                    ref[8:] = np.maximum(clearance(task), ref[8:])
                return ref
            if 'reference' in saved:
                if saved['reference'].shape != (12, n + 1):
                    raise ValueError('Reference mesh size differs from requested intervals')
                return saved['reference']
    t = task.terrain
    r = load_robot(task.robot)
    tracks_fn = profile(r, t)
    u = np.zeros((12, n + 1))
    s = np.linspace(0, 1, n + 1)
    x = 0.25 + (t.length - 0.5) * s
    u[0] = x
    u[4:8] = x + np.array([0.19, 0.19, -0.19, -0.19])[:, None]
    if isinstance(t, StepStone):
        u[0] = t.depth / 2 + (t.length - t.depth) * s
        u[4:8] = u[0] + np.array([0.153, 0.153, -0.153, -0.153])[:, None]
        return stone_seed(task, u)
    prev = (
        Path('outputs/anyterrain/as2/stairs')
        / ('crawl' if task.style.min_support == 3 else 'walk')
        / 'dense.npz'
    )
    if not r.spec['continuous'] and prev.exists():
        with np.load(prev) as seed:
            path = seed['contact_position'][:, :, 0].T
        for i, v in enumerate(path):
            a = np.maximum.accumulate(v)
            u[4 + i] = u[4 + i, 0] + (x[-1] - x[0]) * np.interp(
                s, np.linspace(0, 1, len(a)), (a - a[0]) / (a[-1] - a[0])
            )
        from scipy.ndimage import gaussian_filter1d

        # Distribute the previous spatial path along the new traversal.
        arc = u[4:8].mean(axis=0)
        ss = gaussian_filter1d(arc, 3.0)
        ss = (ss - ss[0]) / (ss[-1] - ss[0])
        for i in range(4):
            u[4 + i] = 0.75 * np.interp(s, ss, u[4 + i]) + 0.25 * (x + u[4 + i, 0] - x[0])
    H = np.array([np.asarray(fn.map(n + 1)(l)[0]).ravel() for fn, l in zip(tracks_fn, u[4:8])])
    pitch = -np.arctan((H[:2].mean(0) - H[2:].mean(0)) / 0.38)
    u[3] = pitch
    u[2] = H.mean(0) + 0.256 / np.cos(pitch)
    if isinstance(t, Ramp):
        u[3] = -np.deg2rad(t.angle_deg)
        u[0] = x - 0.046
        u[2] = u[0] * np.tan(-u[3]) + (0.237 + r.ee[0].radius) / np.cos(u[3])
    u[8:] = clearance(task) if bool(r.spec['continuous']) else 0.00038
    return u


def stage(task, n, duration, eps, limit, guess=None):
    ref = start(task, n)
    opt, U, F = build(task, ref, duration / n, eps)
    z = np.zeros(opt.nx)
    if guess is None:
        z[U] = np.pad(ref, ((0, 0), (1, 1)), mode='edge')
        z[F[2::3]] = 0.25
    else:
        z[U], z[F] = guess
    if isinstance(task.terrain, StepStone) and guess is not None:
        opt.minimize(lambda u, prior: 18 * ca.sumsqr(u - prior), [U], params=[guess[0]])
    if eps < 1.0e-5 and (
        isinstance(task.terrain, StepStone)
        or task.robot in ('as2', 'l2')
        and task.style.min_support >= 3
        and isinstance(task.terrain, Ramp)
    ):
        robot = load_robot(task.robot)
        fn = model(robot, task.terrain)
        mg = robot.mass * G
        dt = duration / n

        def center(a, b, c, d, l, h):
            u = (a + 23 * b + 23 * c + d) / 48
            v = (-a - 5 * b + 5 * c + d) / (8 * dt)
            acc = (a - b - c + d) / 2 / dt**2
            w = fn(u, v, acc, mg * (l + h) / 2)[3][:6] / mg
            return (15 if isinstance(task.terrain, StepStone) else 1) * (
                50 * ca.sumsqr(w[:3]) + 450 * ca.sumsqr(w[3:])
            )

        opt.minimize(center, [U[:, :-3], U[:, 1:-2], U[:, 2:-1], U[:, 3:], F[:, :-1], F[:, 1:]])
    opts = {
        'ipopt.mu_strategy': 'adaptive',
        'ipopt.bound_relax_factor': 1e-10,
        'ipopt.mu_max': 0.001,
        'ipopt.bound_push': 0.00001,
        'ipopt.slack_bound_push': 0.00001,
    }
    if isinstance(task.terrain, StepStone):
        opts['ipopt.mu_max'] = 0.00003 if eps > 0.00001 else 0.000002
    x, info = run_ipopt_nlp(opt, z, max_iter=limit, tol=1e-6, ipopt=opts)

    return (x[U], x[F]), info


def stone_field(t, r):
    # A smooth height extension is only used for the clearance constraints.
    # A separate inequality excludes the entire void from load bearing.
    x = ca.SX.sym('x', 4)
    wheel = bool(r.spec['continuous'])
    rise = t.heights[0]
    void = ca.SX.zeros(4)
    for left, z, h in zip(t.edges, t.heights, t.heights[1:]):
        a = left + t.depth
        b = a + t.gap
        pad = 0.05 if wheel else 0.031
        lo, hi = (a - pad, b + 0.013) if h >= z else (a - 0.013, b + pad)
        dist = (x - lo) * (hi - x) / (hi - lo)
        void += (ca.fmax(dist, 0) ** 2 - ca.fmax(dist - 0.012, 0) ** 2) / 0.024
        reach = r.ee[0].radius + 0.01 if wheel else 0.081
        start, end = (a - pad, b - reach) if h >= z else (a + reach, b + pad)
        s = ca.fmin(1, ca.fmax(0, (x - start) / (end - start)))
        rise += (h - z) * s**3 * (10 - 15 * s + 6 * s**2)
    return ca.Function('stone_field', [x], [rise, void])


def stone_seed(task, ref):
    # Repeat the middle of an optimized unconstrained-foot path spatially.
    # Only floating point states are reused. No contact flags are read.
    t = task.terrain
    robot = load_robot(task.robot)
    n = ref.shape[1] - 1
    source = ref
    if task.solver.warm_start:
        with np.load(task.solver.warm_start) as saved:
            source = saved['U'][:, 1:-1]
    from scipy.ndimage import gaussian_filter1d

    arc = gaussian_filter1d(source[4:8].mean(axis=0), 4)
    x = ref[0]
    pos = np.empty_like(ref[4:8])
    for i, y in enumerate(source[4:8]):
        # Blend overlapping copies along the direction of travel.
        left = np.interp(x + 0.025, arc, y) - 0.025
        right = np.interp(x - 1.125, arc, y) + 1.125
        w = np.clip((x - 1.48) / 1.05, 0, 1)
        pos[i] = left * (1 - w) + right * w
        pos[i] = np.clip(pos[i], ref[4 + i, 0], ref[4 + i, -1])
    # Retract the spatial seed away from narrow edges on either side of a gap.
    for edge, h0, h1 in zip(t.edges, t.heights, t.heights[1:]):
        a = edge + t.depth
        b = a + t.gap
        margin = 0.075 if bool(robot.spec['continuous']) else 0.036
        l = a - (margin if h1 > h0 else 0.025)
        h = b + (0.025 if h1 > h0 else margin)
        pos = np.where((pos > l) & (pos < h), np.where(pos < (l + h) / 2, l, h), pos)
    pos[:, 0] = ref[4:8, 0]
    pos[:, -1] = ref[4:8, -1]
    pos = np.maximum.accumulate(pos, axis=1)
    if bool(robot.spec['continuous']):
        pos = 0.8 * pos + 0.2 * ref[4:8]
    field = stone_field(t, robot)
    height, void = map(np.array, field.map(n + 1)(pos))
    ref[4:8] = pos
    ref[8:] = height + 0.00036 + 0.65 * void
    ref[2] = gaussian_filter1d(height.mean(axis=0), 4) + robot.ee[0].radius + 0.24
    ref[3] = gaussian_filter1d(-np.arctan((height[:2].mean(0) - height[2:].mean(0)) / 0.36), 4)
    ref[3, [0, -1]] = 0
    return ref


def optimize_crossing(task, out):
    if not isinstance(task.terrain, (Ramp, RoughTerrain, StepStone)):
        raise NotImplementedError(task.terrain.kind)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'config.json').write_text(json.dumps(task.config(), indent=2))
    n = task.solver.intervals
    T = task.duration[1]
    guess = None
    if task.solver.warm_start:
        with np.load(task.solver.warm_start) as saved:
            if saved['U'].shape == (12, n + 3) and saved['F'].shape == (12, n + 1):
                guess = saved['U'], saved['F']
    history = []
    for eps in [2e-6] if guess is not None else [4e-4, 3e-5, 2e-6]:
        guess, info = stage(task, n, T, eps, task.solver.max_iter, guess)
        history.append(dict(info, epsilon=eps))
        (out / 'history.json').write_text(json.dumps(history, indent=2))
    if not history[-1]['ok']:
        np.savez_compressed(out / 'candidate.npz', U=guess[0], F=guess[1], T=T)
        raise RuntimeError(f'Unconverged crossing. See {out / "history.json"}')
    return {'U': guess[0], 'F': guess[1], 'T': T}
