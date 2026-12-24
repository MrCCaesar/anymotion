"""Six-step AS2 / AS2W stair ascent with a single contact-implicit AnyTO mesh."""

import json
from pathlib import Path

import casadi as ca
import numpy as np

from anyto import Robot
from anyto.collocation import fd_vel_acc, run_ipopt_nlp
from anyto.dynamics import G
from anyto.math import INT_NODES, RING_NODES, friction_pyramid, poly, quad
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

OUT = Path('outputs/anytask/stairs_implicit')
DEPTH, RISE, STEPS = 0.30, 0.15, 6
EDGES = np.arange(STEPS) * DEPTH
START, FINISH = -0.40, 2.08
PAD = 0.00015


def robot(name):
    r = Robot(f'assets/{name}/robot.json')
    if name == 'as2w':
        # Use the center of the actual collision cylinder, not the inboard joint origin.
        for e in r.ee:
            offset = 0.0546143 if e.name.endswith('L') else -0.0546143
            e.frame = r.add_contact_frame(e.name + '_hub', e.frame, [0, offset, 0])
            e.points = [e.frame]
            e.radius = 0.0859272
    return r


def endpoints(r):
    q = r.stance_q('Q')
    q[0] = START
    q[2] += PAD
    goal = q.copy()
    goal[0] = FINISH
    goal[2] += STEPS * RISE
    return q, goal


def seed(r, n):
    """Interpolate only the body travel and wheel spin. Every foot starts equally loaded."""
    a, b = endpoints(r)
    T = 3.3
    s = np.linspace(0, 1, n + 1)
    u = s - 0.6 * np.sin(2 * np.pi * s) / (2 * np.pi)
    Q = a[:, None] + (b - a)[:, None] * u
    x = Q[0]
    half_pitch = -0.19 * np.clip(np.minimum(x - START, FINISH - x) / 0.48, 0, 1)
    Q[4], Q[6] = np.sin(half_pitch), np.cos(half_pitch)
    Q[2] = a[2] + np.clip(0.5 * (x + 0.21), 0, 0.90) - 0.36 * half_pitch
    if r.name == 'as2w':
        Q[r.iq[~np.isfinite(r.qlo)]] = (x - START) / r.ee[0].radius
    V, A = fd_vel_acc(r.tree, Q, T * s, v0=0.0, v1=0.0)
    F = np.zeros((12, n + 1))
    F[2::3] = r.mass * G / 4
    return [{'T': T, 'bodies': {'robot': {'Q': Q, 'V': V, 'A': A}}, 'contacts': {'feet': {'F': F}}}]


def clearance(x, z, radius):
    # Smooth the corner of the axis-aligned clearance proxy for each solid step.
    d = z
    for i, edge in enumerate(EDGES):
        a, b = edge - x, z - (i + 1) * RISE
        # Round the max only in a narrow band around the corner.
        m = ca.fmax(a, b) + ca.fmax(0.018 - ca.fabs(a - b), 0) ** 2 / 0.072
        d = ca.fmin(d, m)
    return d - radius


def geometry(r, *, cylinder_gap=False, cylinder_height=False, transition=0.045):
    q = ca.SX.sym('q', r.nq)
    rotations, _, pts = r.tree.sx_frames_fk(q)
    gaps, feet, body = [], [], []
    for ee in r.ee:
        x, _, z = ca.vertsplit(pts[ee.frame])
        # Use a smooth ramp *inside* each tread for the load-gap product.
        # The separate clearance check includes the vertical riser.
        height = 0
        for edge in EDGES:
            s = ca.fmin(1, ca.fmax((x - edge) / transition, 0))
            height += RISE * s * s * (3 - 2 * s)
        if r.name == 'as2w':
            # Conservative support bounds for a finite-width cylinder, including camber.
            axis = rotations[r.tree.frames[ee.frame].parent_joint][:, 1]
            reach = 0.0259075 * ca.sqrt(axis**2 + 4e-6)
            bottom = z - reach[2]
            if cylinder_gap:
                # Use the vertical support function of the tilted cylinder
                # for complementarity, retaining conservative edge clearance.
                z = bottom + ee.radius * (1 - ca.sqrt(1 - axis[2] ** 2 + 1e-10))
            feet.append(clearance(x + reach[0], z if cylinder_height else bottom, ee.radius))
        else:
            feet.append(clearance(x, z, ee.radius))
        gaps.append(z - ee.radius - height)
    for (fid, rad, _), link in zip(r.spheres, r.sphere_links):
        if not link.endswith('_foot'):
            p = pts[fid]
            body.append(clearance(p[0], p[2], rad))
    return (
        ca.Function('feet', [q], [ca.vertcat(*feet), ca.vertcat(*gaps)]),
        ca.Function('links', [q], [ca.vertcat(*body)]),
    )


def leg_guard(r):
    # Enclose the distal thigh box and proximal calf cylinder separately.
    # The default sphere compression can miss the ends of these MJCF shapes.
    q = ca.SX.sym('q', r.nq)
    rot, _, pts = r.tree.sx_frames_fk(q)
    rows = []
    for ee in r.ee:
        for link, offset, radius in [
            ('thigh', [-0.02, 0, -0.21], np.linalg.norm([0.005, 0.0175, 0.02])),
            ('calf', [0.011, 0, -0.08], np.hypot(0.013, 0.025)),
        ]:
            fid = r.tree.get_frame_id(ee.name + '_' + link)
            center = pts[fid] + rot[r.tree.frames[fid].parent_joint] @ ca.DM(offset)
            rows.append(clearance(center[0], center[2], radius))
    return ca.Function('leg_guard', [q], [ca.vertcat(*rows)])


def build(r, n, eps, interior=(), penalty=0, *, max_time=6.0, cost=None, cylinder_gap=False):
    a, b = endpoints(r)
    mg = r.mass * G
    kin = r.symbolic()
    fine = cylinder_gap and eps < 0.00005
    feet, links = geometry(r, cylinder_gap=cylinder_gap, cylinder_height=fine)
    body = BodySpec('robot', r, q_nom=a, h_ref=a[2])
    goals = (StateFix('robot', q=a, v=np.zeros(r.nv)), StateFix('robot', v=np.zeros(r.nv), at='end'))

    # A surface provides the friction cone. Replace its fixed support rows
    # by complementary gap and slip limits at all knots and midpoints.
    def empty(*args):
        return ca.SX.zeros(0, 1)

    def wrench(q, f):
        v = ca.SX.zeros(r.nv)
        return kin['inv_dyn'](q, v, v, ca.SX.zeros(12)) - kin['inv_dyn'](q, v, v, f)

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
    if r.name == 'as2w' and len(interior) == 4:
        checks += (ClearanceSpec(('robot',), leg_guard(r), 0.003, at='all'),)
    phase = PhaseSpec('mesh', n, (1.5, max_time), (contact,), checks, goals)
    cost = cost or DimensionlessCostCfg(int_nodes=interior, w_res_int=4000.0, w_hub=0.0)
    c = compile_motion(MotionSpec('stairs', (body,), (phase,), cost))
    p = c.phases[0]
    d, f = p['bodies']['robot'], p['contacts']['feet']
    c.nlp.bound(d['As'][:, [0, -1]], 0.0, 0.0)
    # Quaternion norm follows from integration. Leave wheel revolutions free.
    fixed = np.r_[np.arange(6), r.iq[np.isfinite(r.qlo)]]
    c.nlp.bound(d['Q'][fixed, -1], b[fixed], b[fixed])

    def stick(q, vs, force):
        cv = kin['kin'](q, body.sv * vs)[1]
        loads = force[2::3] * body.sl / mg
        if cylinder_gap and eps < 0.0003:
            # With the same absolute patch slip tolerance, a high load need
            # not enforce tighter no-slip than other fully supporting wheels.
            limit = eps * 20 / 0.014 if fine else 0.10
            loads = loads / (1 + loads / limit)
        return ca.reshape(cv, 3, 4) @ ca.diag(loads)

    def implicit(q, vs, force):
        gap, dz = feet(q)
        return [
            (gap, PAD * 0.5, np.inf),
            (force[2::3] * body.sl / mg * (dz - 0.00025), -np.inf, eps),
            (stick(q, vs, force), -eps * 20, eps * 20),
        ]

    def preference(q, vs, force):
        v = ca.reshape(kin['kin'](q, body.sv * vs)[1], 3, 4)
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
    guard = bool(interior) or (fine and eps < 1.5e-5)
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
            return (500 if guard else 20) * ca.sumsqr(stick(qi, vi / body.sv, quad(fl, fm, fe, s)))

        args.extend([f['F'][:, :-1], f['Fm'], f['F'][:, 1:]])
        if fine and guard:
            # Force starts growing between nodes. Check the load-gap product
            # inside each half interval as well as at the collocation sites.
            # Interpolated loads can legitimately start closer to the lip
            # than at mesh sites. Keep a short positive margin on the tread.
            contact_gap = geometry(r, cylinder_gap=True, cylinder_height=True, transition=0.015)[0]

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
    return c


def dense(r, phase, dt=0.004):
    from anyto.collocation import sample_coupled_250hz

    item = dict(name='mesh', T=phase['T'], **phase['bodies']['robot'], **phase['contacts']['feet'])
    data = sample_coupled_250hz(
        [item], [('', r.tree, 'Q', 'V', 'A', 'Am', False)], dt=dt, force_specs=[('F', 'F', 'Fm', 12)]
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


LEVELS = (
    (0.1, (), 60, 240),
    (0.05, (), 550, 170),
    (0.01, (), 3000, 140),
    (0.001, (), 3000, 200),
    (0.0009, (), 700, 155),
    (0.0001, (), 200, 180),
    (0.00002, RING_NODES, 80, 150),
)


def stabilize(c, guess):
    # A proximal step on the previous full state. All normal forces remain free.
    d = c.phases[0]['bodies']['robot']
    state = guess[0]['bodies']['robot']
    sv = c.spec.bodies[0].sv

    def deviation(q, v, qr, vr):
        return 0.35 * ca.sumsqr(q - qr) + 0.08 * ca.sumsqr(v - vr)

    c.nlp.minimize(deviation, [d['Q'], d['Vs']], params=[state['Q'], state['V'] / sv])


def levels(r):
    # The wheeled solution needs an extra clearance pass and more time freedom.
    if r.name == 'as2w':
        return LEVELS + ((0.00002, INT_NODES, 80, 190), (0.00002, INT_NODES, 80, 120))
    return LEVELS


def solve(r):
    n = 48
    out = OUT / 'work' / r.name
    out.mkdir(exist_ok=True, parents=True)
    guess = seed(r, n)
    history = []
    stages = levels(r)
    reference = None
    x = None
    for k, (eps, nodes, penalty, limit) in enumerate(stages):
        if k == 4:
            n *= 2
            guess = subdivide(r, guess[0], n)
        # Reuse exactly the same state reference when widening the duration
        # bound. Neither solve fixes any support labels or contact locations.
        extend = reference is not None
        c = build(r, n, eps, nodes, penalty, max_time=8.0 if extend else 6.0)
        if nodes == INT_NODES:
            if reference is None:
                reference = guess
            stabilize(c, reference)
        x0 = x if extend else pack_initial_guess(c, guess, u_clip=0.95)
        opts = {'ipopt.mu_strategy': 'adaptive', 'ipopt.bound_relax_factor': 1e-10}
        if k:
            push = min(0.0001, eps * 0.2)
            opts.update(
                {
                    'ipopt.' + key: push
                    for key in ('bound_push', 'bound_frac', 'slack_bound_push', 'slack_bound_frac')
                }
            )
            opts['ipopt.mu_max'] = 1e-6 if nodes == INT_NODES else min(0.002, eps * 2)
        x, info = run_ipopt_nlp(c.nlp, x0, max_iter=limit, tol=1e-6, ipopt=opts)
        guess = unpack_motion(c, x)
        history.append(dict(eps=eps, n=n, interior=len(nodes), penalty=penalty, T=guess[0]['T'], **info))
        print(history[-1], flush=True)
        np.savez(out / f'level{k}.npz', x=x, history=json.dumps(history))
        # Intermediate capped iterates are warm starts only. Never export
        # an iteration-limited trajectory as the final motion.
        if not info['ok'] and (k == len(stages) - 1 or info['status'] != 'Maximum_Iterations_Exceeded'):
            raise RuntimeError(info)
    return guess[0], history


if __name__ == '__main__':
    import argparse

    from anytask.tasks.parkour.stairs_viz import export, render

    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=['as2', 'as2w'])
    r = robot(parser.parse_args().model)
    phase, history = solve(r)
    model, tr, stats = export(r, phase, history, OUT / r.name)
    if max(stats['penetration_mm'], stats['self_penetration_mm']) > 0:
        raise RuntimeError('Dense MuJoCo collision detected. Check report.json before replay.')
    render(r, model, tr, OUT / r.name)
