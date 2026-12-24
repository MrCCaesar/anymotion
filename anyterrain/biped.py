"""Full-body G1 collocation with independent point loads and spline coordinates."""

import casadi as ca
import numpy as np
from scipy.ndimage import gaussian_filter1d

from anyto import G
from anyto.nlp import NLP

from .g1_rough import table, track
from .spec import load_robot
from .traverse import spline

PAD = 0.0004
# Sphere centre samples on actual G1 sole capsule axes.
POINTS = np.array([[-0.083, -0.018], [-0.083, 0.018], [0.084, -0.018], [0.084, 0.018]])
LANE = 0.076


def robot_fn(r, rough=False):
    offsets = ca.SX.sym('offsets', 16) if rough else ca.DM(np.tile(POINTS.ravel(), 2))
    u, v, a = [ca.SX.sym(k, 20) for k in ('u', 'v', 'a')]
    f = ca.SX.sym('f', 24)
    q = ca.SX(r.stance_q('stand'))
    if rough:
        q[23], q[30] = 0.40, -0.40
    q[:3] = u[:3]
    q[4] = ca.sin(u[3] / 2)
    q[6] = ca.cos(u[3] / 2)
    idx = r.iq[np.r_[0:12, 13, 14, 15, 22]]
    q[idx] = u[4:]
    dq = ca.jtimes(q, u, v)
    V = ca.vertcat(v[:3], 0, v[3], 0, dq[7:])
    A = ca.jtimes(V, v, a)
    R, O, P = r.tree.sx_frames_fk(q)
    tau = r.tree.sx_rnea(q, V, A)
    pose = []
    patches = []
    vel = []
    for i, e in enumerate(r.ee[:2]):
        M = R[r.tree.frames[e.frame].parent_joint]
        center = P[e.frame] + M @ ca.DM([0.039, 0, -0.025])
        pose.append(ca.vertcat(center, M[1, 0], M[2, 0], M[2, 1]))
        J = r.tree.sx_frame_jacobian_lwa(R, O, center, e.frame)
        wrench = ca.SX.zeros(6)
        for j, (x, y) in enumerate(POINTS):
            k = i * 8 + j * 2
            d = M @ ca.vertcat(offsets[k : k + 2], -0.01)
            p = center + d
            fi = f[12 * i + 3 * j : 12 * i + 3 * j + 3]
            wrench += ca.vertcat(fi, ca.cross(d, fi))
            patches.append(p)
            vel.append(J[:3, :] @ V + ca.cross(J[3:, :] @ V, d))
        tau -= J.T @ wrench
    return ca.Function(
        'g1',
        [u, v, a, f] + ([offsets] if rough else []),
        [q, V, A, tau, ca.vertcat(*pose), ca.vertcat(*patches), ca.vertcat(*vel)],
    )


def kinematics(fn):
    u = ca.SX.sym('q', 20)
    y = fn(u, 0, 0, 0)[4]
    return ca.Function('ik', [u], [y, ca.jacobian(y, u)[:, 4:16]])


def ik(fn, q, targets):
    fun = kinematics(fn)
    q = q.copy()
    for _ in range(14):
        y, j = fun(q)
        delta = np.asarray(j).reshape(12, -1, 12).transpose(1, 0, 2)
        diff = (targets - np.asarray(y)).T
        if np.max(abs(diff)) < 1e-10:
            break
        step = np.linalg.solve(delta, diff[:, :, None])[:, :, 0].T
        q[4:16] += step / np.maximum(1, np.max(abs(step), axis=0) / 0.24)
        q[[7, 13]] = np.maximum(0.10, q[[7, 13]])
    return q


def surface(t, i=0):
    if t.kind == 'rough':
        return track(t, LANE * (-1) ** i)
    x = ca.SX.sym('x')
    if t.kind == 'ramp':
        a = np.deg2rad(t.angle_deg)
        z = x * np.tan(a) + 0.010 / np.cos(a)
        return ca.Function('hill', [x], [z, np.sin(a), 0.0, 0.0])
    if t.kind == 'stairs':
        z = 0.010
        air = 0.0
        for edge in t.edges:
            d = x - edge
            s = ca.fmin(1, ca.fmax(0, (d + 0.141) / 0.030))
            z += t.height * s**3 * (10 - 15 * s + 6 * s**2)
            air += ca.fmax(0, 1 - (d / 0.143) ** 2) ** 2
        return ca.Function('steps', [x], [z, 0.0, 0.0, air])
    raise ValueError(t.kind)


def reference(t, fn, n):
    s = np.linspace(0, 1, n + 1)
    steps = t.kind == 'stairs'
    left, right = (-0.15, 1.65) if steps else (0.22, t.length - 0.22)
    x = left + (right - left) * s
    xs = np.tile(x, (2, 1))
    # Smooth, asymmetric spatial perturbation of the straight path.
    for i in range(2):
        xs[i] += (-1) ** i * (0.065 if steps else 0.082) * np.sin(np.pi * 12 * s)
    xs = np.maximum.accumulate(np.clip(xs, left, right), axis=1)
    if steps:
        xs -= 0.3 * np.sin(2 * np.pi * (xs + 0.15) / 0.3) / (2 * np.pi)
    target = []
    ref = np.zeros((20, n + 1))
    ref[0] = x - 0.042
    ref[3] = 0.19 if steps else 0.36
    ref[18:] = 0.22
    ref[4:16] = np.tile([-0.78, 0.0, 0.0, 0.86, -0.35, 0.0], 2)[:, None]
    for i, X in enumerate(xs):
        surf = surface(t, i)
        z, p, b, _ = [np.array(v).ravel() for v in surf.map(n + 1)(X)]
        target.extend([X, np.full(n + 1, (-1) ** i * LANE), z + PAD, np.zeros(n + 1), p, b])
    target = np.asarray(target)
    ref[2] = (target[2] + target[8]) / 2 + (0.679 if steps else 0.717)
    if steps:
        ref[2] = gaussian_filter1d(ref[2], 2)
    ref = ik(fn, ref, target)
    return ref, target


def build(t, style, n, T, eps, patch=None):
    r = load_robot('g1')
    fn = robot_fn(r)
    ref, target = reference(t, fn, n)
    steps = t.kind == 'stairs'
    rough = t.kind == 'rough'
    if rough:
        fn = robot_fn(r, True)
    opt = NLP()
    U = opt.var(20, n + 3)
    P = opt.var(4, n + 3)
    F = opt.var(24, n + 1, lb=-1.5, ub=1.5)
    opt.bound(F[2::3], 0, 1.4)
    opt.bound(U[1], -0.14, 0.14)
    opt.bound(U[3], -0.10, 0.70)
    opt.bound(U[4:16], r.qlo[:12, None] + 0.002, r.qhi[:12, None] - 0.002)
    opt.bound(U[16:18], -0.38, 0.38)
    opt.bound(U[18:], -0.60, 0.95)
    opt.bound(P[:2], target[0, 0], target[0, -1])
    opt.bound(P[2:], 0.010 + PAD if steps else PAD, 1.12 if steps else 0.14)
    for j in (0, -1):
        x = target[0, j]
        z = target[2, j] if steps else PAD
        a = np.array([x, x, z, z])[:, None]
        opt.bound(P[:, :3] if j == 0 else P[:, -3:], a, a)
    opt.subject_to(lambda a, b: [(a - b, 0, 0)], [U[:, [0, -3]], U[:, [2, -1]]])
    surfaces = [surface(t, i) for i in range(2)]
    dt = T / n
    mg = r.mass * G
    angle = np.deg2rad(t.angle_deg) if t.kind == 'ramp' else 0.0
    normal = ca.DM([-np.sin(angle), 0, np.cos(angle)])
    right = ca.DM([np.cos(angle), 0, np.sin(angle)])

    def rows(l, m, h, pl, pm, ph, f, *anchors):
        u, v, a = spline(l, m, h, dt)
        _q, V, _, tau, y, _, _ = fn(u, v, a, f * mg, *anchors)
        p = (pl + 4 * pm + ph) / 6
        errors = []
        for i in range(2):
            z, s, b, _ = surfaces[i](p[i])
            errors.append(
                y[6 * i : 6 * i + 6]
                - ca.vertcat(p[i], (-1) ** i * LANE, p[2 + i] + (0 if steps else z), 0, s, b)
            )
        forces = ca.reshape(f, 3, 8)
        pressure = normal.T @ forces
        fx = right.T @ forces
        fy = forces[1, :]
        # A square inscribed in the friction cone, rotated to favour ascent.
        cone = ca.vertcat(
            *[
                (0.28 if rough else 0.55) * pressure - s * fx * np.cos(th) - s * fy * np.sin(th)
                for th in np.arange(4) * np.pi / 4
                for s in (1, -1)
            ]
        )
        return [
            (ca.vertcat(*errors), 0, 0),
            (tau[:6] / mg, 0, 0),
            (tau[r.iv] / r.tau_max, -0.94, 0.94),
            (V[r.iv] / r.w_max, -0.93, 0.93),
            (cone, -1e-10, np.inf),
            (ca.sum1(f[2::3]), 0 if style == 'free' else 0.63, 2.0 if style == 'free' else 1.4),
        ]

    opt.subject_to(
        rows,
        [U[:, :-2], U[:, 1:-1], U[:, 2:], P[:, :-2], P[:, 1:-1], P[:, 2:], F],
        params=[patch] if rough else None,
    )
    if steps:

        def interior(a, b, c, d):
            rows = []
            for s in (0, 0.25, 0.5, 0.75):
                p = (
                    (1 - s) ** 3 * a
                    + (4 - 6 * s * s + 3 * s**3) * b
                    + (1 + 3 * s + 3 * s * s - 3 * s**3) * c
                    + s**3 * d
                ) / 6
                lower = 0 * p[:2] + 0.010
                for k, edge in enumerate(t.edges):
                    dx = p[:2] - edge
                    lift = 0.022 * ca.fmax(0, 1 - ((dx + 0.084) / 0.091) ** 2) ** 2
                    lower = ca.fmax(
                        lower, 0.010 + t.height * (k + 1) + lift - 240 * ca.fmax(0, -0.112 - dx) ** 2
                    )
                rows.append((p[2:] - lower, 0.00032, np.inf))
            return rows

        opt.subject_to(interior, [P[:, :-3], P[:, 1:-2], P[:, 2:-1], P[:, 3:]])
        if eps < 0.00001:

            def center(a, b, c, d, l, h):
                u = (a + 23 * b + 23 * c + d) / 48
                v = (-a - 5 * b + 5 * c + d) / (8 * dt)
                acc = (a - b - c + d) / 2 / dt**2
                residual = fn(u, v, acc, mg * (l + h) / 2)[3][:6] / mg
                return (55 if n >= 350 else 340) * ca.sumsqr(residual)

            opt.minimize(center, [U[:, :-3], U[:, 1:-2], U[:, 2:-1], U[:, 3:], F[:, :-1], F[:, 1:]])
    W = opt.var(2, n + 1, lb=0, ub=1.6)
    opt.subject_to(lambda w, f: [(w - ca.vertcat(ca.sum1(f[2:12:3]), ca.sum1(f[14::3])), 0, 0)], [W, F])

    def move(a, b, f1, f2, f3, f4):
        d = b - a
        return [(d, 0, 0.10 if steps else 0.15), (d * (f1 + f2 + f3 + f4), -np.inf, eps)]

    opt.subject_to(move, [P[:2, 2:-3], P[:2, 3:-2], *[W[:, i : n - 2 + i] for i in range(4)]])

    def contact(p, *weights):
        w = sum(weights)
        g = p[2:] - PAD
        if steps:
            x = p[:2]
            lower = 0 * x + 0.010
            dist = ca.fabs(g - 0.010) + ca.fmax(0, x + 0.135)
            for k, edge in enumerate(t.edges):
                h = 0.010 + t.height * (k + 1)
                lower = ca.fmax(lower, h - 190 * ca.fmax(0, edge - 0.118 - x) ** 2)
                outside = ca.fmax(0, ca.fabs(x - edge - 0.15) - 0.015)
                dist = ca.fmin(dist, ca.sqrt((g - h) ** 2 + outside**2 + 1.0e-16))
            if n >= 350:
                return [(w * (ca.sqrt(dist**2 + 1.0e-8) - 0.0001), -np.inf, eps)]
            return [(g - lower, 0, np.inf), (w * dist, -np.inf, eps)]
        return [(w * g, -np.inf, eps)]

    opt.subject_to(contact, [P[:, 3:-3], *[W[:, i : n - 3 + i] for i in range(5)]])
    stable = style == 'stable'

    def cost(l, m, h, prior):
        u, v, a = spline(l, m, h, dt)
        return (
            20 * ca.sumsqr(u[:3] - prior[:3])
            + (4 if stable else 0.5) * ca.sumsqr(u[3])
            + 1.5 * ca.sumsqr(u[16:18])
            + 0.16 * ca.sumsqr(u[18:] - 0.22)
            + 0.001 * ca.sumsqr(v)
            + 0.000008 * ca.sumsqr(a)
            + 0.002 * ca.sumsqr(a[:4])
            + 0.003 * ca.sumsqr(u[4:16] - prior[4:16])
        )

    opt.minimize(cost, [U[:, :-2], U[:, 1:-1], U[:, 2:]], params=[ref])

    def stride(p, h, prior):
        g = p[2:] - PAD
        if steps:
            g -= 0.010 + 0.5 * (p[:2] + 0.15)
        return 4 * ca.sumsqr(p[:2] - prior) + 140 * ca.sumsqr(g - 0.36 * (h[:2] - p[:2]))

    opt.minimize(stride, [P[:, 1:-1], P[:, 2:]], params=[target[[0, 6]]])
    opt.minimize(
        lambda w, f: (0.26 if stable else 0.016) * ca.sumsqr(w[0] - w[1]) + 0.02 * ca.sumsqr(f), [W, F]
    )
    opt.minimize(lambda l, h: 0.18 * ca.sumsqr(l - h), [F[:, :-1], F[:, 1:]])
    x = np.zeros(opt.nx)
    x[U] = np.pad(ref, ((0, 0), (1, 1)), mode='edge')
    pos = target[[0, 6, 2, 8]].copy()
    if not steps:
        pos[2:] = PAD
    x[P] = np.pad(pos, ((0, 0), (1, 1)), mode='edge')
    x[F[2::3]] = 0.125
    x[W] = 0.5
    return opt, x, U, P, F, W


def patches(t, pos):
    out = []
    for i in range(2):
        grid, data = table(t, LANE * (-1) ** i)
        x = (pos[i, :-2] + 4 * pos[i, 1:-1] + pos[i, 2:]) / 6
        out.append(
            data[3:, np.clip(np.rint((x - grid[0]) / (grid[1] - grid[0])).astype(int), 0, len(grid) - 1)]
        )
    return np.vstack(out)
