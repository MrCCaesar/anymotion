"""One full-body AnyTO mesh. Adapted from the AS2 stairs_implicit and stairs_walk experiments."""

import json
from itertools import combinations
from pathlib import Path

import casadi as ca
import numpy as np

from anyto.collocation import fd_vel_acc, run_ipopt_nlp
from anyto.dynamics import G
from anyto.math import (
    RING_NODES,
    eval_hermite_batch,
    eval_quad,
    friction_pyramid,
    poly,
    quad,
)
from anyto.unified import (
    BodySpec,
    ClearanceSpec,
    ContactSpec,
    DimensionlessCostCfg,
    MotionSpec,
    PhaseSpec,
    StateFix,
    compile_motion,
    pack_initial_guess,
    unpack_motion,
)

from .spec import load_robot, profile
from .wheel import axle, kinematics, rim_clearance

PAD = 0.00015
START = -0.40


def endpoints(r, stairs):
    a = r.stance_q('Q')
    a[0] = START
    a[2] += PAD
    b = a.copy()
    b[0] = stairs.length + 0.28
    b[2] += stairs.rise
    return a, b


def seed(r, n, task):
    stairs = task.terrain
    a, b = endpoints(r, stairs)
    t = np.linspace(0, 1, n + 1)
    u = t - 0.54 * np.sin(2 * np.pi * t) / (2 * np.pi)
    Q = a[:, None] + (b - a)[:, None] * u
    x = Q[0]
    bump = np.clip(np.minimum(x - START, b[0] - x) / 0.45, 0, 1)
    pitch = -0.4 * bump
    Q[4], Q[6] = np.sin(0.5 * pitch), np.cos(0.5 * pitch)
    Q[2] = a[2] + np.clip((x + 0.18) * stairs.height / stairs.depth, 0, stairs.rise) + 0.055 * bump
    model = profile(r)
    if task.style.preset != 'free':
        Q[r.iq[model.leg_indices[:, 1]]] += np.array([0.01, 0.50, 0.44, -0.08])[:, None] * bump
    if model.wheel_indices:
        for i, support in zip(model.wheel_indices, model.supports):
            Q[r.iq[i]] = (x - START) * support.axis[1] / support.radius
    T = np.clip(3.3 if task.style.preset == 'free' else 7.8, *task.duration)
    V, A = fd_vel_acc(r.tree, Q, T * t, v0=0.0, v1=0.0)
    F = np.zeros((3 * len(model.supports), n + 1))
    F[2::3] = r.mass * G / len(model.supports)
    return [{'T': T, 'bodies': {'robot': {'Q': Q, 'V': V, 'A': A}}, 'contacts': {'feet': {'F': F}}}]


def clearance(stairs, x, z, radius):
    # Smooth the corner of the axis-aligned clearance proxy for each solid step.
    d = z
    for i, edge in enumerate(stairs.edges):
        a, b = edge - x, z - (i + 1) * stairs.height
        # Round the max only in a narrow band around the corner.
        m = ca.fmax(a, b) + ca.fmax(0.018 - ca.fabs(a - b), 0) ** 2 / 0.072
        d = ca.fmin(d, m)
    return d - radius


def geometry(r, stairs, transition=0.045, round_rim=False):
    q = ca.SX.sym('q', r.nq)
    rotations, _, pts = r.tree.sx_frames_fk(q)
    round_rim = round_rim and bool(r.spec['continuous'])
    gaps, feet, body = [], [], []
    for ee in r.ee:
        x, _, z = ca.vertsplit(pts[ee.frame])
        # Use a smooth ramp *inside* each tread for the load-gap product.
        # The separate clearance check includes the vertical riser.
        height = 0
        for edge in stairs.edges:
            s = ca.fmin(1, ca.fmax((x - edge) / transition, 0))
            height += stairs.height * s * s * (3 - 2 * s)
        if r.spec['continuous']:
            axis = axle(r, rotations, ee)
            reach = ee.half_width * ca.sqrt(axis**2 + 4e-6)
            x += reach[0]
            correction = ee.radius * (1 - ca.sqrt(1 - axis[2] ** 2 + 1e-10))
            if round_rim:
                feet.append(rim_clearance(stairs, x, z - reach[2], correction, ee.radius))
            z += correction - reach[2]
        if not round_rim:
            feet.append(clearance(stairs, x, z, ee.radius))
        gaps.append(z - ee.radius - height)
    foot_links = {r.tree.frames[e.frame].name for e in r.ee}
    foot_links.update(e['frame'] for e in r.spec['end_effectors'])
    for (fid, rad, _), link in zip(r.spheres, r.sphere_links):
        if link not in foot_links:
            p = pts[fid]
            body.append(clearance(stairs, p[0], p[2], rad))
    return (
        ca.Function('feet', [q], [ca.vertcat(*feet), ca.vertcat(*gaps)]),
        ca.Function('links', [q], [ca.vertcat(*body)]),
    )


def compile_terrain(task, n=None, eps=1.6e-5, penalty=80, interior=True):
    n = task.solver.intervals if n is None else n
    if task.robot == 'g1':
        from .g1 import compile_g1

        return compile_g1(task, n, eps)
    from .spec import PAIR

    if task.robot in PAIR:
        from .pair import build

        return build(task, n, task.duration[1], eps)
    if task.robot not in ('as2', 'as2w', 'l2', 'l2w'):
        raise NotImplementedError(task.robot)
    if task.terrain.kind != 'stairs':
        from .traverse import build, start

        return build(task, start(task, n), task.duration[1] / n, eps)
    r = load_robot(task.robot)
    stairs = task.terrain
    r.mu = min(r.mu, stairs.friction)
    style = task.style
    a, b = endpoints(r, stairs)
    mg = r.mass * G
    kin = kinematics(r)
    rolling = bool(r.spec['continuous'])
    fine = rolling and eps < 5e-5
    # Three supports leave little room to lift a wheel above a box proxy.
    feet, links = geometry(r, stairs, round_rim=rolling and style.min_support >= 3)
    interior = RING_NODES if interior else ()
    cost = DimensionlessCostCfg(int_nodes=interior, w_res_int=4000.0, w_hub=0.0)
    if style.preset != 'free':
        cost = DimensionlessCostCfg(
            int_nodes=interior,
            w_res_int=4000.0,
            w_hub=0.0,
            w_sym_q=0.002,
            w_sym_v=0.0003,
            w_time=0.018,
            w_base_w_contact=0.07,
            w_df=0.085,
        )
    body = BodySpec('robot', r, q_nom=a, h_ref=a[2])
    goals = (StateFix('robot', q=a, v=np.zeros(r.nv)), StateFix('robot', v=np.zeros(r.nv), at='end'))

    # A surface provides the friction cone. Replace its fixed support rows
    # by complementary gap and slip limits at all knots and midpoints.
    def empty(*args):
        return ca.SX.zeros(0, 1)

    def wrench(q, f):
        v = ca.SX.zeros(r.nv)
        return kin['inv_dyn'](q, v, v, ca.SX.zeros(3 * len(r.ee))) - kin['inv_dyn'](q, v, v, f)

    contact = ContactSpec(
        'feet',
        'robot',
        'surface',
        friction=r.mu,
        frame_ids=tuple(e.frame for e in r.ee),
        wrench_fn=wrench,
        surface_pos_fn=empty,
        surface_vel_fn=empty,
    )
    checks = (
        ClearanceSpec(('robot',), kin['selfcol'], r.self_margin, at='both'),
        ClearanceSpec(('robot',), links, 0.004, at='both'),
    )
    phase = PhaseSpec('traverse', n, task.duration, (contact,), checks, goals)
    c = compile_motion(MotionSpec('stairs', (body,), (phase,), cost))
    p = c.phases[0]
    d, f = p['bodies']['robot'], p['contacts']['feet']
    c.nlp.bound(d['As'][:, [0, -1]], 0.0, 0.0)
    # Quaternion norm follows from integration.
    fixed = np.r_[np.arange(6), r.iq[np.isfinite(r.qlo)]]
    c.nlp.bound(d['Q'][fixed, -1], b[fixed], b[fixed])

    def stick(q, vs, force):
        cv = kin['kin'](q, body.sv * vs)[1]
        loads = force[2::3] * body.sl / mg
        if rolling and eps < 0.0003:
            limit = eps * 20 / 0.013 if fine else 0.10
            loads = loads / (1 + loads / limit)
        return ca.reshape(cv, 3, len(r.ee)) @ ca.diag(loads)

    def implicit(q, vs, force):
        gap, dz = feet(q)
        return [
            (gap, PAD * 0.5, np.inf),
            (force[2::3] * body.sl / mg * (dz - 0.00025), -np.inf, eps),
            (stick(q, vs, force), -eps * 20, eps * 20),
        ]

    def preference(q, vs, force):
        v = ca.reshape(kin['kin'](q, body.sv * vs)[1], 3, len(r.ee))
        return penalty * ca.dot(force[2::3] * body.sl / mg, feet(q)[1] + 0.06 * ca.sum1(v * v).T) / (2 * n)

    for q, v, key in [('Q', 'Vs', 'F'), ('Qm', 'Vms', 'Fm')]:
        if penalty:
            c.nlp.minimize(preference, [d[q], d[v], f[key]])
        c.nlp.subject_to(implicit, [d[q], d[v], f[key]])
    # The middle Bernstein coefficient must also lie in the friction cone.
    c.nlp.subject_to(
        lambda a, m, b: [(friction_pyramid(2 * m - 0.5 * (a + b), r.mu), 0, np.inf)],
        [f['F'][:, :-1], f['Fm'], f['F'][:, 1:]],
    )
    # Any nonzero interior load implies a positive midpoint load. Bound
    # endpoint patch velocities under that load to avoid hidden sliding.
    for ix in (slice(None, -1), slice(1, None)):
        c.nlp.subject_to(
            lambda q, v, f: [(stick(q, v, f), -eps * 20, eps * 20)], [d['Q'][:, ix], d['Vs'][:, ix], f['Fm']]
        )
    # Refine geometric/contact guards independently of extra dynamics points.
    guard = bool(interior) or (rolling and eps < 1.5e-5)
    if guard:
        # Bound the three inner Bernstein coefficients of each joint quartic.
        fin = np.isfinite(r.qlo)
        Q, V = d['Q'][r.iq[fin]], d['Vs'][r.iv[fin]]

        def box(left, vl, m, rgt, vr, T):
            dx = T * body.sv / (4 * n)
            c1, c3 = left + dx * vl, rgt - dx * vr
            c2 = (16 * m - left - rgt - 4 * (c1 + c3)) / 6
            return [(x, r.qlo[fin], r.qhi[fin]) for x in (c1, c2, c3)]

        c.nlp.subject_to(box, [Q[:, :-1], V[:, :-1], d['Qm'][r.iq[fin]], Q[:, 1:], V[:, 1:], p['T']])
    if interior or eps < 0.001:
        integ = c.body_syms['robot']['integ']
        args = [d['Q'][:, :-1], d['Vs'][:, :-1], d['As'][:, :-1], d['Ams'], d['As'][:, 1:], p['T']]

        def sample(q, v, a, am, ae, T, s):
            return poly(q, body.sv * v, body.sa * a, body.sa * am, body.sa * ae, T / n, s, integ)

        def protect(q, v, a, am, ae, T, s):
            qi = sample(q, v, a, am, ae, T, s)[0]
            return [(feet(qi)[0], PAD * 0.5, np.inf)]

        fractions = [0.25, 0.75] if not guard else [j / 12 for j in range(1, 12) if j != 6]
        c.nlp.subject_to(
            protect,
            [np.tile(x, (1, len(fractions))) if x.ndim == 2 else x for x in args],
            params=[np.repeat(fractions, n)[None]],
        )

        def ring(q, v, a, am, ae, T, fl, fm, fe, s):
            qi, vi, _ = sample(q, v, a, am, ae, T, s)
            slip = stick(qi, vi / body.sv, quad(fl, fm, fe, s))
            cost = (500 if guard else 20) * ca.sumsqr(slip)
            if r.name == 'l2w' and style.preset == 'free' and fine:
                # Smoothly gate by the same normal-load saturation as stick().
                # Penalize between-knot velocity peaks, leaving unloaded spin free.
                speed = ca.sqrt(ca.sum1(slip**2) + 1e-16) / (eps * 20 / 0.013)
                cost += 450 * ca.sumsqr(ca.fmax(speed - 0.036, 0))
            return cost

        args.extend([f['F'][:, :-1], f['Fm'], f['F'][:, 1:]])
        if fine and guard:
            # Force starts growing between nodes. Check the load-gap product
            # inside each half interval as well as at the collocation sites.
            # Interpolated loads can legitimately start closer to the lip
            # than at mesh sites. Keep a short positive margin on the tread.
            contact_gap = geometry(r, stairs, transition=0.015)[0]

            def check_load(q, v, a, am, ae, T, fl, fm, fe, s):
                qi = sample(q, v, a, am, ae, T, s)[0]
                loads = quad(fl, fm, fe, s)[2::3] * body.sl / mg
                return [(loads * (contact_gap(qi)[1] - 0.00025), -np.inf, eps)]

            c.nlp.subject_to(
                check_load,
                [np.tile(x, (1, 2)) if x.ndim == 2 else x for x in args],
                params=[np.repeat([0.25, 0.75], n)[None]],
            )
        c.nlp.minimize(
            ring,
            [np.tile(x, (1, 2)) if x.ndim == 2 else x for x in args],
            params=[np.repeat(RING_NODES, n)[None]],
        )

    for q in ('Q', 'Qm'):

        def sides(q):
            return [(kin['ee_xy'](q)[1::2], -stairs.width / 2 + 0.028, stairs.width / 2 - 0.028)]

        c.nlp.subject_to(sides, [d[q]])
    add_style(c, style, stairs, n, eps)
    return c


def support_rows(load, style, mg):
    # Every complement of K-1 feet must carry enough for at least one
    # remaining foot to exceed the audit threshold. No chosen stance legs.
    k = style.support_count(load.numel())
    total = ca.sum1(load)
    rows = []
    if k or style.max_total_force_bw:
        rows.append((total, 0.8 if k and style.preset != 'free' else 0.0, style.max_total_force_bw or np.inf))
    if k > load.numel():
        raise ValueError('Too many supports')
    if k:
        m = load.numel() - k + 1
        subset = ca.vertcat(*[sum(load[i] for i in ids) for ids in combinations(range(load.numel()), m)])
        rows.append((subset, m * (style.load_threshold(mg) + min(1.5, 0.01 * mg)) / mg, np.inf))
    if load.numel() == 4 and k >= 2 and style.preset != 'free':
        rows.append((0.65 * total - load, 0.0, np.inf))
    return rows


def add_style(c, style, stairs, n, eps):
    p = c.phases[0]
    b, f = p['bodies']['robot'], p['contacts']['feet']
    body = c.spec.bodies[0]
    r = body.robot
    mg = r.mass * G
    wheels = list(profile(r).wheel_indices)
    scale = body.sl / mg
    if style.min_support or style.max_total_force_bw:

        def support(z):
            return support_rows(z * scale, style, mg)

        z = f['F'][2::3]
        c.nlp.subject_to(support, [z])
        c.nlp.subject_to(lambda l, m, h: support(2 * m - 0.5 * (l + h)), [z[:, :-1], f['Fm'][2::3], z[:, 1:]])
    if style.max_pitch_deg:
        lim = np.sin(np.deg2rad(style.max_pitch_deg))
        for key in ('Q', 'Qm'):
            c.nlp.subject_to(lambda q: [(2 * (q[3] * q[5] - q[4] * q[6]), -lim, lim)], [b[key]])
    if r.spec['continuous']:
        hub = r.symbolic()['hub']

        def rolling_cost(q, v, F):
            vel = v * body.sv
            speed = hub(q, vel)
            load = scale * F[2::3]
            vx = speed[::2]
            unloaded = 1 / (1 + (load / 0.035) ** 2)
            # In Crawl, reward advance even on the lightly loaded third
            # wheel. Limit reversing and rapid swings without pinning hubs.
            advance = 8 * ca.dot(load, (vx - 0.255) ** 2)
            if style.preset == 'crawl':
                advance += (
                    48 * ca.dot(load / (0.045 + load), (vx - 0.145) ** 2)
                    + 12 * ca.sumsqr(ca.fmin(vx, 0))
                    + 5 * ca.sumsqr(ca.fmax(vx - 0.14, 0))
                )
            return (
                advance
                + 2 * ca.sumsqr(ca.fmin(vx, 0))
                + 0.12 * ca.sumsqr(speed[1::2])
                + 0.0006 * ca.dot(0.15 + unloaded, vel[r.iv[wheels]] ** 2)
            ) / (2 * n)

        for q, v, key in [('Q', 'Vs', 'F'), ('Qm', 'Vms', 'Fm')]:
            c.nlp.minimize(rolling_cost, [b[q], b[v], f[key]])
    if style.preset == 'free':
        return

    def posture(q, v, F):
        load = scale * F[2::3]
        total = ca.sum1(load)
        groups = ca.vertcat(load[0] + load[1], load[2] + load[3], load[0] + load[2], load[1] + load[3])
        share = ca.sumsqr(ca.fmax(0.32 * total - groups, 0))
        pitch = 2 * (q[3] * q[5] - q[4] * q[6])
        slope = 0.20 * (ca.tanh((q[0] + 0.10) / 0.21) - ca.tanh((q[0] - (stairs.edges[-1] + 0.14)) / 0.21))
        return (
            25 * (total - 1) ** 2
            + 75 * share
            + 6 * (pitch - slope) ** 2
            + 24 * (q[3] ** 2 + q[5] ** 2)
            + 0.22 * ca.sumsqr(body.sv * v[3:6])
            + 3 * q[1] ** 2
        ) / (2 * n)

    for q, v, key in [('Q', 'Vs', 'F'), ('Qm', 'Vms', 'Fm')]:
        c.nlp.minimize(posture, [b[q], b[v], f[key]])

    def changes(l, m, h, T):
        return 0.002 * scale**2 * n / T * (ca.sumsqr(h - l) + (16 / 3) * ca.sumsqr(m - 0.5 * (l + h)))

    c.nlp.minimize(changes, [f['F'][:, :-1], f['Fm'], f['F'][:, 1:], p['T']])
    if eps < 0.0008 and not r.spec['continuous']:
        # Accumulate horizontal excursion during unloading. A smooth load gate
        # resets the displacement on stance, without prescribing switch times.
        xy = r.symbolic()['ee_xy']
        excursion = p['excursion'] = c.nlp.var(2 * len(r.ee), n + 1)
        c.nlp.bound(excursion[:, 0], 0.0, 0.0)

        def stride(prev, nxt, ql, qr, fz):
            keep = 1 / (1 + (body.sl * fz / 12.0) ** 4)
            delta = ca.reshape(prev + xy(qr) - xy(ql), 2, len(r.ee))
            return [(nxt - ca.vec(delta @ ca.diag(keep)), 0.0, 0.0)]

        def length_cost(u):
            delta = ca.reshape(u, 2, len(r.ee))
            length = ca.sqrt(ca.sum1(delta**2) + 1e-8)
            target = 0.39 if eps < 2e-5 else 0.416
            return 600 / n * ca.sumsqr(ca.fmax(length - target, 0))

        c.nlp.subject_to(
            stride, [excursion[:, :-1], excursion[:, 1:], b['Q'][:, :-1], b['Q'][:, 1:], f['Fm'][2::3]]
        )
        c.nlp.minimize(length_cost, [excursion[:, 1:]])


def dense(r, phase, dt=0.004):
    from anyto.collocation import sample_coupled_250hz

    item = dict(name='mesh', T=phase['T'], **phase['bodies']['robot'], **phase['contacts']['feet'])
    data = sample_coupled_250hz(
        [item],
        [('', r.tree, 'Q', 'V', 'A', 'Am', False)],
        dt=dt,
        force_specs=[('F', 'F', 'Fm', 3 * len(r.ee))],
    )
    return {key: data[key] for key in ('t', 'Q', 'V', 'A', 'F')}


def subdivide(r, phase, n):
    tr = dense(r, phase, phase['T'] / (2 * n))
    b = {k: tr[k][::2].T for k in ('Q', 'V', 'A')}
    b['Am'] = tr['A'][1::2].T
    return [
        {
            'T': phase['T'],
            'bodies': {'robot': b},
            'contacts': {'feet': {'F': tr['F'][::2].T, 'Fm': tr['F'][1::2].T}},
        }
    ]


def stabilize(c, guess, crawl=False):
    # A proximal step on the previous full state. All normal forces remain free.
    d = c.phases[0]['bodies']['robot']
    state = guess[0]['bodies']['robot']
    sv = c.spec.bodies[0].sv

    r = c.spec.bodies[0].robot
    qscale, vscale = np.ones(r.nq), np.ones(r.nv)
    wheels = list(profile(r).wheel_indices)
    if wheels:
        qscale[r.iq[wheels]] = vscale[r.iv[wheels]] = r.ee[0].radius

    wq, wv = 0.35, 0.08
    if r.spec['continuous'] and crawl:
        # Do not discourage accumulated wheel turns on a long traverse.
        qscale[r.iq[wheels]] = 0
        wq, wv = 1.0, 0.4

    def deviation(q, v, qr, vr):
        return wq * ca.sumsqr(qscale * (q - qr)) + wv * ca.sumsqr(vscale * (v - vr))

    c.nlp.minimize(deviation, [d['Q'], d['Vs']], params=[state['Q'], state['V'] / sv])


def interior_residuals(r, phase, height):
    """Recover the normalized base residuals omitted from a saved uniform stair mesh."""
    body, feet = phase['bodies']['robot'], phase['contacts']['feet']
    n = body['Q'].shape[1] - 1
    i = np.tile(np.arange(n), len(RING_NODES))
    s = np.repeat(RING_NODES, n)
    q, v, a = eval_hermite_batch(
        body['Q'][:, i].T,
        body['V'][:, i].T,
        body['A'][:, i].T,
        body['Am'][:, i].T,
        body['A'][:, i + 1].T,
        np.full(len(i), phase['T'] / n),
        s,
    )
    force = eval_quad(feet['F'], feet['Fm'], i, s)
    dyn = kinematics(r)['inv_dyn'].map(len(i))
    residuals = np.asarray(dyn(q.T, v.T, a.T, force))[:6] / (r.mass * G)
    residuals[3:] /= height
    return residuals


def stage(task, r, guess, eps, penalty, limit, interior=False, mu=0.001, cold=False):
    n = guess[0]['bodies']['robot']['Q'].shape[1] - 1
    c = compile_terrain(task, n, eps, penalty, interior)
    if eps < 0.0008:
        stabilize(c, guess, task.style.preset == 'crawl')
    x0 = pack_initial_guess(c, guess, u_clip=0.95)
    # A warm Free mesh may have appreciable off-node residuals. Initialize
    # them from its actual dynamics rather than a fictitious perfect balance.
    rolling_free = r.name == 'l2w' and task.style.preset == 'free' and interior
    if rolling_free:
        idx = c.phases[0]['bodies']['robot']['R_int']
        x0[idx] = interior_residuals(r, guess[0], c.spec.bodies[0].h_ref)
    if 'excursion' in c.phases[0]:
        idx = c.phases[0]['excursion']
        xy = np.asarray(r.symbolic()['ee_xy'].map(n + 1)(guess[0]['bodies']['robot']['Q']))
        fz = guess[0]['contacts']['feet']['Fm'][2::3]
        for i in range(n):
            x0[idx[:, i + 1]] = (x0[idx[:, i]] + xy[:, i + 1] - xy[:, i]) / np.repeat(
                1 + (fz[:, i] / 12.0) ** 4, 2
            )
    opts = {'ipopt.mu_strategy': 'adaptive', 'ipopt.bound_relax_factor': 1e-10}
    if not cold:
        push = min(0.0001, eps * 0.2)
        opts.update(
            {
                'ipopt.' + key: push
                for key in ('bound_push', 'bound_frac', 'slack_bound_push', 'slack_bound_frac')
            }
        )
        opts['ipopt.mu_max'] = mu
    x, info = run_ipopt_nlp(c.nlp, x0, max_iter=limit, tol=1e-6, ipopt=opts)
    g = unpack_motion(c, x)
    info.update(T=g[0]['T'], n=n, eps=eps, penalty=penalty, interior=interior)
    print(info, flush=True)
    return g, info, x


# eps, gap/slip penalty, iteration budget, interior checks, maximum barrier
LEVELS = (
    (0.08, 150, 190, False, 0.001),
    (0.05, 1300, 160, False, 0.0003),
    (0.01, 5500, 140, False, 0.0001),
    (0.003, 2400, 145, False, 0.0001),
    (0.0008, 700, 155, False, 0.00005),
    (0.00012, 190, 150, False, 0.000005),
    (0.00002, 80, 165, True, 0.000001),
    (0.000016, 80, 130, True, 0.0000002),
)


def read_mesh(path):
    with np.load(path) as data:
        if 'Q' not in data:
            return {'U': data['U'], 'F': data['F'], 'T': float(data['T'])}
        # A state/force warm start can omit controls. AnyTO computes them by RNEA.
        body = {key: data[key] for key in ('Q', 'V', 'A', 'Am')}
        if 'U' in data:
            body.update(U=data['U'], Um=data['Um'])
        return {
            'T': float(data['T']),
            'bodies': {'robot': body},
            'contacts': {'feet': {key: data[key] for key in ('F', 'Fm')}},
        }


def optimize(task, out):
    if task.robot not in ('as2', 'as2w', 'l2', 'l2w'):
        raise NotImplementedError(task.robot)
    if task.terrain.kind != 'stairs':
        from .traverse import optimize_crossing

        return optimize_crossing(task, Path(out))
    r = load_robot(task.robot)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    config = task.solver
    # For three-foot support, turn on dense riser guards before the last
    # reduction of the complementarity tolerance. Tightening both at once
    # can trap IPOPT at a step edge.
    levels = LEVELS
    if r.spec['continuous']:
        levels = LEVELS[:-2] + (
            (0.00005, 180, 145, False, 0.000006),
            (0.000011, 180, 200, task.style.preset == 'free', 0.000002),
        )
    elif task.style.min_support >= 3:
        levels = LEVELS[:-2] + (
            (0.00008, 150, 110, True, 0.00005),
            (0.000015, 80, 135, True, 0.000002),
        )
    if r.name == 'l2':
        barrier = 2e-6 if task.style.preset == 'crawl' else 2e-7
        levels = levels[:-1] + ((1.2e-5, 80, 135, True, barrier),)
    if r.name == 'l2w' and task.style.preset == 'free':
        levels = levels[:-1] + ((9e-6, 180, 200, True, 3e-7),)
    if r.name == 'l2w' and task.style.preset == 'crawl':
        # The third wheel can unload close to the 1 mm physical gate between knots.
        levels = levels[:-1] + ((8e-6, 180, 155, False, 1.5e-6),)
    first = 0
    if config.warm_start:
        g = [read_mesh(config.warm_start)]
        # A coarse seed needs a continuation. A previously resolved mesh
        # can go directly into the strict transcription.
        first = 3 if config.redistribute_s else len(levels) - 1
    else:
        g = seed(r, config.intervals, task)
    settings = task.config()
    if config.warm_start and not config.redistribute_s:
        settings['solver']['intervals'] = g[0]['bodies']['robot']['Q'].shape[1] - 1
    (out / 'config.json').write_text(json.dumps(settings, indent=2))
    history = []
    for i, (eps, penalty, limit, interior, mu) in enumerate(levels[first:], first):
        if i == 3:
            if config.redistribute_s:
                g = redistribute(r, g[0], config.intervals, config.redistribute_s)
            elif task.style.min_support >= 3:
                g = redistribute(r, g[0], 2 * config.intervals, min(task.duration[1], 1.4 * g[0]['T']))
            else:
                g = subdivide(r, g[0], 2 * config.intervals)
        g, info, _ = stage(
            task,
            r,
            g,
            eps,
            penalty,
            min(limit, config.max_iter),
            interior,
            mu,
            cold=i == 0 and not config.warm_start,
        )
        history.append(info)
        phase = g[0]
        save_mesh(out / f'level{i}.npz', phase)
        (out / 'history.json').write_text(json.dumps(history, indent=2))
        if not info['ok'] and (i == len(levels) - 1 or info['status'] != 'Maximum_Iterations_Exceeded'):
            raise RuntimeError(info)
    return phase


def save_mesh(path, phase):
    if 'U' in phase:
        np.savez_compressed(path, **phase)
        return
    f = phase['contacts']['feet']
    np.savez_compressed(path, T=phase['T'], **phase['bodies']['robot'], F=f['F'], Fm=f['Fm'])


def redistribute(r, phase, n, duration):
    """Remesh a relaxed full-body solution by accumulated foot travel, without contact labels."""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d

    tr = dense(r, phase, phase['T'] / (12 * (phase['bodies']['robot']['Q'].shape[1] - 1)))
    t = tr['t']
    xy = np.asarray(r.symbolic()['ee_xy'].map(len(t))(tr['Q'].T)).T
    distance = np.linalg.norm(np.diff(xy, axis=0).reshape(-1, len(r.ee), 2), axis=2).sum(axis=1)
    weight = gaussian_filter1d(distance, 6) + 0.25 * distance.mean()
    grid = np.r_[0, np.cumsum(weight)]
    clock = PchipInterpolator(grid / grid[-1] * duration, t)
    s = np.linspace(0, duration, 2 * n + 1)
    u = clock(s)
    alpha = clock(s, 1)[:, None]

    def interp(key):
        return np.stack([np.interp(u, t, y) for y in tr[key].T], axis=1)

    q = interp('Q')
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    v = interp('V')
    a = interp('A') * alpha**2 + v * clock(s, 2)[:, None]
    f = interp('F')
    b = {'Q': q[::2].T, 'V': (v * alpha)[::2].T, 'A': a[::2].T, 'Am': a[1::2].T}
    return [{'T': duration, 'bodies': {'robot': b}, 'contacts': {'feet': {'F': f[::2].T, 'Fm': f[1::2].T}}}]
