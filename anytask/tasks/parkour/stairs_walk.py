"""AS2 and AS2W stair walking on the original six steps with four independent candidate contacts."""

import json
from pathlib import Path

import casadi as ca
import numpy as np

from anytask.tasks.parkour import stairs_implicit as base
from anyto.collocation import fd_vel_acc, run_ipopt_nlp
from anyto.dynamics import G
from anyto.math import RING_NODES
from anyto.unified import DimensionlessCostCfg, pack_initial_guess, unpack_motion

OUT = Path('outputs/anytask/as2_stairs_walk')
MIN_LOAD, MAX_LOAD, SHARE = 0.80, 1.40, 0.65


def seed(r, n):
    a, b = base.endpoints(r)
    s = np.linspace(0, 1, n + 1)
    T = 7.8
    u = s - 0.54 * np.sin(2 * np.pi * s) / (2 * np.pi)
    Q = a[:, None] + (b - a)[:, None] * u
    x = Q[0]
    bump = np.clip(np.minimum(x - base.START, base.FINISH - x) / 0.45, 0, 1)
    pitch = -0.40 * bump
    Q[4], Q[6] = np.sin(0.5 * pitch), np.cos(0.5 * pitch)
    Q[2] = a[2] + np.clip((x + 0.18) * 0.5, 0, 0.90) + 0.055 * bump
    # Break left/right symmetry with a constant posture offset, no contact flags.
    Q[r.iq.reshape(4, -1)[:, 1]] += np.array([0.01, 0.50, 0.44, -0.08])[:, None] * bump
    if r.name == 'as2w':
        Q[r.iq[3::4]] = (x - base.START) / r.ee[0].radius
    V, A = fd_vel_acc(r.tree, Q, T * s, v0=0.0, v1=0.0)
    F = np.zeros((12, n + 1))
    F[2::3] = r.mass * G / 4
    return [{'T': T, 'bodies': {'robot': {'Q': Q, 'V': V, 'A': A}}, 'contacts': {'feet': {'F': F}}}]


def rolling_cost(c, r, n):
    p = c.phases[0]
    b, f = p['bodies']['robot'], p['contacts']['feet']
    body = c.spec.bodies[0]
    kin = r.symbolic()
    c.nlp.bound(p['T'], 1.5, 11.999)

    def rolling(q, v, F):
        vel = v * body.sv
        hub = kin['hub'](q, vel)
        load = F[2::3] * body.sl / (r.mass * G)
        # Encourage forward travel under load and limit reversing. Do not
        # assign wheel targets during an unloaded swing or hold the hub fixed.
        vx = hub[::2]
        return (
            8 * ca.dot(load, (vx - 0.255) ** 2)
            + 2 * ca.sumsqr(ca.fmin(vx, 0))
            + 0.12 * ca.sumsqr(hub[1::2])
            + 0.0006 * ca.sumsqr(vel[r.iv[3::4]])
        ) / (2 * n)

    for q, v, key in [('Q', 'Vs', 'F'), ('Qm', 'Vms', 'Fm')]:
        c.nlp.minimize(rolling, [b[q], b[v], f[key]])


def build(r, n, eps, penalty, interior=False):
    nodes = RING_NODES if interior else ()
    cost = DimensionlessCostCfg(
        int_nodes=nodes,
        w_res_int=4000.0,
        w_hub=0.0,
        w_sym_q=0.002,
        w_sym_v=0.0003,
        w_time=0.018,
        w_base_w_contact=0.07,
        w_df=0.085,
    )
    c = base.build(
        r, n, eps, nodes, penalty, max_time=12.0, cost=cost, cylinder_gap=r.name == 'as2w' and eps < 0.0005
    )
    p = c.phases[0]
    b, f = p['bodies']['robot'], p['contacts']['feet']
    body = c.spec.bodies[0]
    scale = body.sl / (r.mass * G)

    def support(fz):
        load = scale * fz
        total = ca.sum1(load)
        return [(total, MIN_LOAD, MAX_LOAD), (SHARE * total - load, 0.0, np.inf)]

    z = f['F'][2::3]
    c.nlp.subject_to(support, [z])
    c.nlp.subject_to(lambda l, m, h: support(2 * m - 0.5 * (l + h)), [z[:, :-1], f['Fm'][2::3], z[:, 1:]])

    def posture(q, v, F):
        load = scale * F[2::3]
        total = ca.sum1(load)
        groups = ca.vertcat(load[0] + load[1], load[2] + load[3], load[0] + load[2], load[1] + load[3])
        share = ca.sumsqr(ca.fmax(0.32 * total - groups, 0))
        pitch = 2 * (q[3] * q[5] - q[4] * q[6])
        slope = 0.20 * (ca.tanh((q[0] + 0.10) / 0.21) - ca.tanh((q[0] - 1.64) / 0.21))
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
        c.nlp.subject_to(lambda q: [(2 * (q[3] * q[5] - q[4] * q[6]), -0.54, 0.54)], [b[q]])

    def changes(l, m, h, T):
        return 0.002 * scale**2 * n / T * (ca.sumsqr(h - l) + (16 / 3) * ca.sumsqr(m - 0.5 * (l + h)))

    c.nlp.minimize(changes, [f['F'][:, :-1], f['Fm'], f['F'][:, 1:], p['T']])
    if r.name == 'as2w':
        rolling_cost(c, r, n)
        return c
    if eps < 0.0008:
        c.nlp.bound(p['T'], 1.5, 11.999)
        # Accumulate horizontal excursion during unloading. A smooth load gate
        # resets the displacement on stance, without prescribing switch times.
        xy = r.symbolic()['ee_xy']
        excursion = p['excursion'] = c.nlp.var(8, n + 1)
        c.nlp.bound(excursion[:, 0], 0.0, 0.0)

        def stride(prev, nxt, ql, qr, fz):
            keep = 1 / (1 + (body.sl * fz / 12.0) ** 4)
            delta = ca.reshape(prev + xy(qr) - xy(ql), 2, 4)
            return [(nxt - ca.vec(delta @ ca.diag(keep)), 0.0, 0.0)]

        def length_cost(u):
            delta = ca.reshape(u, 2, 4)
            length = ca.sqrt(ca.sum1(delta**2) + 1e-8)
            target = 0.39 if eps < 2e-5 else 0.416
            return 600 / n * ca.sumsqr(ca.fmax(length - target, 0))

        c.nlp.subject_to(
            stride, [excursion[:, :-1], excursion[:, 1:], b['Q'][:, :-1], b['Q'][:, 1:], f['Fm'][2::3]]
        )
        c.nlp.minimize(length_cost, [excursion[:, 1:]])
    return c


def stabilize(c, guess, eps):
    body = c.spec.bodies[0]
    r = body.robot
    if r.name == 'as2w' and eps < 0.008:
        b = c.phases[0]['bodies']['robot']
        ref = guess[0]['bodies']['robot']
        # Free wheel revolutions should not dominate distances in state space.
        qscale = np.ones(r.nq)
        qscale[r.iq[3::4]] = r.ee[0].radius
        vscale = np.ones(r.nv)
        vscale[r.iv[3::4]] = r.ee[0].radius
        weight = 0.035 if eps >= 0.0005 else 0.35

        def deviation(q, v, q0, v0):
            return weight * (ca.sumsqr(qscale * (q - q0)) + 0.20 * ca.sumsqr(vscale * (v - v0)))

        c.nlp.minimize(deviation, [b['Q'], b['Vs']], params=[ref['Q'], ref['V'] / body.sv])
    elif eps < 0.0008:
        base.stabilize(c, guess)


def stage(r, guess, eps, penalty, limit, interior=False, mu=0.001, cold=False):
    n = guess[0]['bodies']['robot']['Q'].shape[1] - 1
    c = build(r, n, eps, penalty, interior)
    stabilize(c, guess, eps)
    x0 = pack_initial_guess(c, guess, u_clip=0.95)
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


def solve(r, levels=LEVELS, n=72, out=OUT):
    work = out / 'work'
    work.mkdir(exist_ok=True, parents=True)
    g = seed(r, n)
    history = []
    for k, level in enumerate(levels, 1):
        if k == 4 or (k == 9 and r.name == 'as2w'):
            n *= 2
            g = base.subdivide(r, g[0], n)
        g, info, x = stage(r, g, *level, cold=k == 1)
        history.append(info)
        np.savez(work / f's{k}.npz', history=json.dumps(history), x=x)
        if not info['ok'] and (k == len(levels) or info['status'] != 'Maximum_Iterations_Exceeded'):
            raise RuntimeError(info)
    return g[0], history


def publish(r, phase, history, out=OUT):
    from anytask.tasks.parkour.stairs_viz import export
    from anytask.tasks.parkour.stairs_walk_check import validate

    if not history[-1]['ok']:
        raise RuntimeError(history[-1])
    model, tr, stats = export(r, phase, history, out, finite_wheels=r.name == 'as2w')
    check = validate(r, phase, model)
    (out / 'coverage.json').write_text(json.dumps(check, indent=2) + '\n')
    if (
        check['min_support'] < 2
        or check['max_pitch_bound_deg'] > 35
        or check['max_load_mg'] > 1.5
        or check['duration_s'] > 12
        or check['foot_clearance_lower_mm'] < 0
        or check['max_off_tread_N'] > 5
        or stats['force_above_1mm_N'] > 5
        or max(
            check['environment_mm'], check['self_mm'], stats['penetration_mm'], stats['self_penetration_mm']
        )
        > 0
    ):
        raise RuntimeError('Motion failed the dense or interval audit. See coverage.json and report.json.')
    return tr


if __name__ == '__main__':
    r = base.robot('as2')
    publish(r, *solve(r))
