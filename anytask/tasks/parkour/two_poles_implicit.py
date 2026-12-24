"""Single-mesh contact-implicit full-body G1 jump on the first two poles."""

from pathlib import Path

import casadi as ca
import numpy as np

from anytask import FOOT_PTS, G, fd_vel_acc, friction_pyramid, run_ipopt_nlp
from anytask.apparatus import clr
from anytask.tasks.parkour.poles import PolesArena, PolesRobot
from anyto.math import INT_NODES, RING_NODES, poly, quad
from anyto.unified import (
    BodySpec,
    ContactSpec,
    DimensionlessCostCfg,
    MotionSpec,
    PhaseSpec,
    StateFix,
    compile_motion,
    pack_initial_guess,
    unpack_motion,
)

OUT = Path('outputs/anytask/two_poles_implicit')


def endpoints(r, arena):
    q0, q1 = (r.pole_stand_pose(arena.pole_top(i)) for i in (0, arena.n_poles - 1))
    for q in (q0, q1):
        q[2] += 0.0002
    return q0, q1


def initial_guess(r, arena, n):
    q0, q1 = endpoints(r, arena)
    T = 1.65
    t = np.linspace(0, 1, n + 1)
    s = (1 + np.tanh(8 * (t - 0.5)) / np.tanh(4)) / 2
    Q = q0[:, None] + (q1 - q0)[:, None] * s
    Q[2] += 1.25 * s * (1 - s)
    V, A = fd_vel_acc(r.tree, Q, T * t, v0=0.0, v1=0.0)
    F = np.zeros((9, n + 1))
    F[2::3] = r.mass * G / 6
    return [
        {
            'T': T,
            'bodies': {'g1': {'Q': Q, 'V': V, 'A': A}},
            'contacts': {side: {'F': F} for side in ('left', 'right')},
        }
    ]


def sole_guard(r, arena):
    # Cover the center lines of all seven MJCF foot capsules with a
    # rectangle. Inside the expanded disk even its lowest corner must
    # clear the cap by the capsule radius. Relax away from the pole.
    q = ca.SX.sym('q', r.nq)
    rot, _, frames = r.tree.sx_frames_fk(q)
    rows = []
    for side in ('left', 'right'):
        fid = r.tree.get_frame_id(side + '_ankle_roll_link')
        R = rot[r.tree.frames[fid].parent_joint]
        center = frames[fid] + R @ ca.DM([0.039, 0, -0.025])
        for pole in arena.poles:
            radius2 = (center[0] - pole.x) ** 2 + (center[1] - pole.y) ** 2
            extra = ca.fmax(radius2 - (pole.radius + 0.11) ** 2, 0)
            for dx in (-0.093, 0.093):
                for dy in (-0.027, 0.027):
                    rows.append(center[2] + dx * R[2, 0] + dy * R[2, 1] - 0.010 - pole.z_top + 6 * extra**2)
    return ca.Function('sole_guard', [q], [ca.vertcat(*rows)])


def build(r, arena, n, eps, interior=0, near=None, *, duration=(0.95, 2.4), body_interior=False, sole_nodes=()):
    fn = r.symbolic(arena)
    q0, q1 = endpoints(r, arena)
    mg = r.mass * G
    body = BodySpec('g1', r, q_nom=q1, h_ref=float(q1[2] - arena.poles[-1].z_top))
    goals = (StateFix('g1', q=q0, v=np.zeros(r.nv), at='start'), StateFix('g1', v=np.zeros(r.nv), at='end'))
    clears = (
        clr(fn['body_clear'], 0.015, 'all' if body_interior else 'both'),
        clr(fn['selfcol'], 0.005, 'both'),
        clr(fn['foot_clear_all'], -0.00052 if interior else -0.00055, 'all'),
    )
    if interior:
        clears += (clr(sole_guard(r, arena), 0.000025, 'all'),)

    if near is not None and len(near):
        q = ca.SX.sym('q', r.nq)
        check = ca.Function('near_pairs', [q], [fn['selfcol'](q)[near.tolist()]])
        clears += (clr(check, 0.005, 'interior'),)

    # Use the standard surface wrench and cone, replacing the permanent
    # position and velocity constraints by force-dependent constraints below.
    def empty(*args):
        return ca.SX.zeros(0, 1)

    contacts = tuple(
        ContactSpec(
            side,
            'g1',
            'surface',
            friction=arena.friction,
            frame_ids=tuple(r.foot_frames[nm] for nm in FOOT_PTS[3 * i : 3 * i + 3]),
            surface_pos_fn=empty,
            surface_vel_fn=empty,
        )
        for i, side in enumerate(('left', 'right'))
    )
    mesh = PhaseSpec('mesh', n, duration, contacts, clears, goals)
    cost = DimensionlessCostCfg(
        int_nodes=INT_NODES if interior == 4 else RING_NODES if interior == 2 else (), w_res_int=5000.0
    )
    c = compile_motion(MotionSpec('implicit', (body,), (mesh,), cost))
    p = c.phases[0]
    b = p['bodies']['g1']
    c.nlp.bound(b['As'][:, -1], 0.0, 0.0)
    margin = np.r_[[0.018, 0.018, 0.012], np.full(4, 0.022), np.full(r.nj, 0.08)]
    c.nlp.bound(b['Q'][:, -1], q1 - margin, q1 + margin)
    left, right = p['contacts'].values()

    def feet_cost(q):
        pts = fn['foot_kin'](q, ca.SX.zeros(r.nv))[0]
        return 6.0 * ca.sumsqr(pts[:3] - pts[9:12] - ca.DM([0, 0.15, 0])) / n

    c.nlp.minimize(feet_cost, [b['Q']])
    # Each vertical load is in body weights. All poles are candidates at every site.
    count = arena.n_poles
    loads = c.nlp.var(2 * count, 2 * n + 1, lb=0, ub=3.0)

    def implicit(q, vs, fl, fr, w):
        feet, heels, twist = fn['foot_kin'](q, body.sv * vs)
        rows = []
        for i, f in enumerate((fl, fr)):
            normal = ca.sum1(w[count * i : count * (i + 1)])
            rows.append((normal - ca.sum1(f[2::3]) * body.sl / mg, 0.0, 0.0))
            v = twist[i * 6 : i * 6 + 6] * ca.DM([1, 1, 1, 0.1, 0.1, 0.1])
            rows.append((normal * v, -eps * 16, eps * 16))
            pts = ca.reshape(ca.vertcat(feet[9 * i : 9 * i + 9], heels[3 * i : 3 * i + 3]), 3, 4)
            for j, pole in enumerate(arena.poles):
                z = pts[2, :] - pole.z_top
                over = (pts[0, :] - pole.x) ** 2 + (pts[1, :] - pole.y) ** 2 - (pole.radius - 0.004) ** 2
                load = w[count * i + j]
                rows.extend(
                    [
                        (load * (z - 0.0007), -np.inf, eps),
                        (load * (-z - 0.0001), -np.inf, eps),
                        (load * over, -np.inf, 0.312 * eps),
                    ]
                )
        return rows

    for q, v, f, k in [('Q', 'Vs', 'F', 0), ('Qm', 'Vms', 'Fm', 1)]:
        c.nlp.subject_to(implicit, [b[q], b[v], left[f], right[f], loads[:, k::2]])

    # Nonzero force anywhere inside an interval implies a nonzero
    # midpoint load by the Bernstein cone. Require sticking at both ends.
    def interval(q, vs, w):
        twist = fn['foot_kin'](q, body.sv * vs)[2]
        rows = []
        for i in range(2):
            v = twist[6 * i : 6 * i + 6] * ca.DM([1, 1, 1, 0.1, 0.1, 0.1])
            rows.append((ca.sum1(w[count * i : count * (i + 1)]) * v, -eps * 16, eps * 16))
        return rows

    for ix in (slice(None, -1), slice(1, None)):
        c.nlp.subject_to(interval, [b['Q'][:, ix], b['Vs'][:, ix], loads[:, 1::2]])
    c.nlp.minimize(lambda l: 0.15 * ca.sumsqr(l[:count] - l[count:]) / n, [loads])
    for f in (left, right):
        c.nlp.subject_to(
            lambda a, m, z: [(friction_pyramid(2 * m - 0.5 * (a + z), arena.friction), 0.0, np.inf)],
            [f['F'][:, :-1], f['Fm'], f['F'][:, 1:]],
        )
    if interior:
        # The joint polynomials are quartics. All control points inside
        # the box keep interpolated positions within the joint limits.
        def joints(q0, v0, qm, q1, v1, T):
            h = T * body.sv / (4 * n)
            l, rgt = q0 + h * v0, q1 - h * v1
            mid = (16 * qm - q0 - 4 * l - 4 * rgt - q1) / 6
            return [(x, r.qlo, r.qhi) for x in (l, mid, rgt)]

        q, v = b['Q'][r.iq], b['Vs'][r.iv]
        c.nlp.subject_to(joints, [q[:, :-1], v[:, :-1], b['Qm'][r.iq], q[:, 1:], v[:, 1:], p['T']])
        # Adapt AnyTO's two Gauss-Legendre ringing checks to unknown supports:
        # weight the ankle twist by the local, optimized foot normal force.
        sym = c.body_syms['g1']

        def ring(q, v, a, am, ae, T, lf, lm, le, rf, rm, re, s):
            qi, vi, _ = poly(q, body.sv * v, body.sa * a, body.sa * am, body.sa * ae, T / n, s, sym['integ'])
            twist = fn['foot_kin'](qi, vi)[2]
            scale = ca.DM([sym['V_c']] * 3 + [sym['Omega_c']] * 3)
            value = 0.0
            for j, force in enumerate((quad(lf, lm, le, s), quad(rf, rm, re, s))):
                load = ca.sum1(force[2::3]) * body.sl / mg
                value += ca.sumsqr(load * twist[6 * j : 6 * j + 6] / scale)
            return 0.5 * cost.w_cv_int * (T / n / sym['T_c']) * value

        args = [b['Q'][:, :-1], b['Vs'][:, :-1], b['As'][:, :-1], b['Ams'], b['As'][:, 1:], p['T']]
        if sole_nodes:
            # Cover the short interval between the end of stance and the nearest envelope node.
            guard = sole_guard(r, arena)

            def foot_check(q, v, a, am, ae, T, s):
                qi = poly(q, body.sv * v, body.sa * a, body.sa * am, body.sa * ae, T / n, s, sym['integ'])[0]
                return [(guard(qi), 0.000025, np.inf)]

            c.nlp.subject_to(
                foot_check,
                [np.tile(a, (1, len(sole_nodes))) if a.ndim == 2 else a for a in args],
                params=[np.repeat(sole_nodes, n)[None]],
            )
        for f in (left, right):
            args += [f['F'][:, :-1], f['Fm'], f['F'][:, 1:]]
        c.nlp.minimize(
            ring, [np.tile(a, (1, 2)) if a.ndim == 2 else a for a in args], params=[np.repeat(RING_NODES, n)[None]]
        )
    return c, loads


def close_pairs(r, arena, sol):
    from anytask import sample_coupled_250hz

    p = sol[0]
    phase = dict(T=p['T'], name='mesh', **p['bodies']['g1'])
    Q = sample_coupled_250hz([phase], [('', r.tree, 'Q', 'V', 'A', 'Am', False)])['Q']
    gaps = np.array(r.symbolic(arena)['selfcol'].map(len(Q))(Q.T))
    return np.flatnonzero(gaps.min(axis=1) < 0.015)


def solve(r, arena, n=20, *, guess=initial_guess, duration=(0.95, 2.4), body_interior=False):
    """Continuation of a full-body NLP. Each solve keeps every foot-pole candidate live."""
    history = []
    x = sol = loads = None
    levels = ((0.008, 0), (0.0015, 0), (0.00025, 0), (0.0001, 2), (0.000005, 4))
    for eps, interior in levels:
        near = close_pairs(r, arena, sol) if interior == 4 else None
        c, L = build(
            r, arena, n, eps, interior, near, duration=duration, body_interior=body_interior and interior == 4
        )
        options = {'ipopt.mu_strategy': 'adaptive', 'ipopt.bound_relax_factor': 1e-10}
        if x is None:
            x = pack_initial_guess(c, guess(r, arena, n))
            x[L] = 0.5 / arena.n_poles
        else:
            if interior:
                x = pack_initial_guess(c, sol, u_clip=0.95)
                x[L] = loads
            push, frac, mu = (1e-5, 1e-5, 0.0003) if interior else (1e-4, 1e-6, 0.002)
            if interior == 4:
                push, frac, mu = 1e-6, 1e-6, 1e-5
            options.update(
                {
                    'ipopt.bound_push': push,
                    'ipopt.bound_frac': frac,
                    'ipopt.slack_bound_push': push,
                    'ipopt.slack_bound_frac': frac,
                    'ipopt.mu_max': mu,
                }
            )
        x, info = run_ipopt_nlp(c.nlp, x, max_iter=400, tol=1e-6, ipopt=options)
        history.append(dict(eps_m=eps, interior_nodes=interior, **info))
        print(history[-1], flush=True)
        if not info['ok']:
            raise RuntimeError(info)
        sol, loads = unpack_motion(c, x), x[L]
    return c, x, L, history


def geometry(fn, Q, V, arena):
    N = len(Q)
    feet, heels, twist = fn['foot_kin'].map(N)(Q.T, V.T)
    points = np.concatenate([np.array(feet).T.reshape(N, 2, 3, 3), np.array(heels).T.reshape(N, 2, 1, 3)], axis=2)
    centers = np.stack([arena.pole_top(j) for j in range(arena.n_poles)])
    delta = points[:, :, None] - centers[None, None, :, None]
    radius = np.linalg.norm(delta[..., :2], axis=-1)
    z = delta[..., 2]
    R = np.array([p.radius for p in arena.poles])[None, None, :, None]
    radial = radius - R
    sdf = np.hypot(np.maximum(radial, 0), np.maximum(z, 0)) + np.minimum(np.maximum(radial, z), 0)
    nearest = np.hypot(np.maximum(radial, 0), z).max(axis=3).argmin(axis=2)
    vel = np.array(twist).T.reshape(N, 2, 6)
    return points, radius, z, sdf.min(axis=(2, 3)), nearest, vel


def inspect_sites(r, arena, c, x, L):
    p = c.phases[0]
    b = p['bodies']['g1']
    fn = r.symbolic(arena)

    def interleave(a, m):
        value = np.empty((2 * m.shape[1] + 1, a.shape[0]))
        value[::2], value[1::2] = a.T, m.T
        return value

    q = interleave(x[b['Q']], x[b['Qm']])
    v = interleave(x[b['Vs']], x[b['Vms']]) * c.spec.bodies[0].sv
    a = interleave(x[b['As']], x[b['Ams']]) * c.spec.bodies[0].sa
    tau = interleave(x[b['Un']], x[b['Um']]) * r.tau_max
    f = np.hstack([interleave(x[cv['F']], x[cv['Fm']]) * cv['sl'] for cv in p['contacts'].values()])
    loads = x[L].T.reshape(-1, 2, arena.n_poles)
    _, radius, z, gap, _, vel = geometry(fn, q, v, arena)
    R = np.array([p.radius for p in arena.poles])[None, None, :, None]
    over = (radius**2 - (R - 0.004) ** 2) / 0.312
    violation = np.maximum.reduce([z - 0.0007, -z - 0.0001, over, np.zeros_like(z)])
    product = loads * violation.max(axis=-1)
    stick = loads.sum(axis=2) * np.max(np.abs(vel) * [1, 1, 1, 0.1, 0.1, 0.1], axis=-1)
    inv = np.array(fn['inv_dyn_foot'].map(len(q))(q.T, v.T, a.T, f.T)).T
    load_residual = f[:, 2::3].reshape(-1, 2, 3).sum(axis=-1) - loads.sum(axis=2) * r.mass * G
    summary = {
        'max_normal_gap_product_m': float(product.max()),
        'max_weighted_velocity_mps': float(stick.max()),
        'max_load_mismatch_N': float(np.abs(load_residual).max()),
        'max_base_wrench_mg': float(np.linalg.norm(inv[:, :6], axis=1).max() / (r.mass * G)),
        'max_actuation_residual_Nm': float(np.abs(inv[:, r.iv] - tau).max()),
    }
    return {
        't': np.linspace(0, x[p['T']].item(), len(q)),
        'Q': q,
        'V': v,
        'A': a,
        'tau': tau,
        'F_foot': f,
        'load_bw': loads,
        'complementarity_m': product,
        'weighted_speed_mps': stick,
        'gap_m': gap,
    }, summary


def timeline(t, fz, nearest, threshold):
    # Measured support intervals only. This function is never used during optimization.
    caps = np.where(fz > threshold, nearest, -1)
    changes = np.flatnonzero(np.any(caps[1:] != caps[:-1], axis=1)) + 1
    indices = np.r_[0, changes, len(t)]
    edges = np.r_[0.0, 0.5 * (t[changes] + t[changes - 1]), t[-1]]
    return [
        {'start_s': float(edges[i]), 'end_s': float(edges[i + 1]), 'caps': caps[k].tolist()}
        for i, k in enumerate(indices[:-1])
    ]


def audit(r, arena, sol, xml):
    from anytask import audit_single_body_250hz, pyramid_cone_viol, sample_coupled_250hz

    fn = r.symbolic(arena)
    phase = dict(T=sol['T'], name='mesh', mode='mesh', **sol['bodies']['g1'])
    for k in ('F', 'Fm'):
        phase[k] = np.vstack([sol['contacts'][side][k] for side in ('left', 'right')])
    tr = sample_coupled_250hz(
        [phase], [('', r.tree, 'Q', 'V', 'A', 'Am', False)], force_specs=[('F_foot', 'F', 'Fm', 18)]
    )
    mg = r.mass * G
    env = {'floor'} | {f'pole_{j}_col' for j in range(arena.n_poles)}
    summary, series = audit_single_body_250hz(
        r,
        tr,
        xml,
        lambda mode: fn['inv_dyn_foot'],
        force_for_mode=lambda mode, t, idx: t['F_foot'][idx],
        env_body_names=('poles_apparatus',),
        env_geom_filter=lambda m, i: m.geom(i).name in env,
        cone_viol_fn=lambda i, mode, t: pyramid_cone_viol(t['F_foot'][i], arena.friction) / mg,
        env_clear_fn={'*': fn['body_clear']},
        selfcol_fn=fn['selfcol'],
        scan_stride=1,
    )
    Q, V = tr['Q'], tr['V']
    com = np.array(fn['com'].map(len(Q))(Q.T)).T
    points, radius, _, gaps, nearest, vel = geometry(fn, Q, V, arena)
    fz = tr['F_foot'].reshape(-1, 2, 3, 3)[:, :, :, 2].sum(axis=2)
    events = timeline(tr['t'], fz, nearest, 5.0)
    joints = Q[:, r.iq]
    margins, drift = [], []
    for e in events:
        for j, cap in enumerate(e['caps']):
            if cap < 0:
                continue
            active = (tr['t'] >= e['start_s']) & (tr['t'] <= e['end_s'])
            margins.append(arena.poles[cap].radius - radius[active, j, cap].max())
            xy = points[active, j, :, :2]
            drift.append(np.linalg.norm(xy - xy[:1], axis=2).max())
    summary.update(
        joint_violation_rad=float(max(0.0, (r.qlo - joints).max(), (joints - r.qhi).max())),
        final_speed_inf=float(np.abs(V[-1]).max()),
        final_accel_inf=float(np.abs(tr['A'][-1]).max()),
        max_foot_drift_mm=float(max(drift) * 1000),
        min_cap_margin_mm=float(min(margins) * 1000),
        min_gap_mm=float(gaps.min() * 1000),
        final_vertical_load_N=float(fz[-1].sum()),
        weight_N=float(mg),
        rms_base_wrench_mg=float(np.sqrt(np.mean(series['base_wrench_mg'] ** 2))),
        max_force_gap_m=float(np.max(np.abs(gaps * fz / mg))),
        max_force_speed_mps=float(np.max(np.linalg.norm(vel[:, :, :3], axis=2) * fz / mg)),
    )
    tr.update(series, com=com, gap_m=gaps, fz_N=fz, sole_points=points, nearest=nearest, twist=vel)
    return tr, events, summary


def check_flight(c, tr, events):
    """After solving only: test the longest unloaded segment against free fall."""
    air = [e for e in events if max(e['caps']) < 0]
    if not air:
        raise RuntimeError('No simultaneous unloading detected')
    flight = max(air, key=lambda e: e['end_s'] - e['start_s'])
    return flight_metrics(c, tr, flight)[0]


def flight_metrics(c, tr, flight):
    t = tr['t']
    ii = np.flatnonzero((t >= flight['start_s']) & (t <= flight['end_s']))
    if len(ii) < 3:
        raise RuntimeError('Insufficient flight samples')
    com, vel = [np.array(v).T for v in c.body_syms['g1']['com_vel'].map(len(ii))(tr['Q'][ii].T, tr['V'][ii].T)]
    dt = (t[ii] - t[ii[0]])[:, None]
    gravity = np.array([0.0, 0.0, -G])
    ballistic = com[0] + dt * vel[0] + 0.5 * dt**2 * gravity
    net = tr['fz_N'][ii].sum(axis=1)
    return {
        'start_s': flight['start_s'],
        'end_s': flight['end_s'],
        'samples': len(ii),
        'peak_com_error_mm': float(1000 * np.linalg.norm(com - ballistic, axis=1).max()),
        'vertical_speed_error_mps': float(vel[-1, 2] - vel[0, 2] + G * dt[-1, 0]),
        'peak_total_normal_N': float(net.max()),
        'mean_total_normal_N': float(net.mean()),
        'peak_bilateral_clearance_m': float(tr['gap_m'][ii].min(axis=1).max()),
    }, ii, ballistic


def diagnostics(tr, sites, events, out=OUT):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(11, 6.8))
    axes = fig.subplots(4, 1, sharex=True, gridspec_kw={'height_ratios': [0.65, 1, 1, 1]})
    fig.subplots_adjust(top=0.86, left=0.11, right=0.96, bottom=0.09, hspace=0.56)
    fig.text(0.11, 0.94, 'G1    /    Contact-implicit jump', fontsize=18, weight='bold', color='#152942')
    fig.text(
        0.11,
        0.897,
        'Single full-body mesh     /     Contact detected from vertical force > 5 N per foot',
        fontsize=10,
        color='#536b80',
    )
    colors = ('#1168bf', '#db561f')
    ax = axes[0]
    for e in events:
        a, b = e['start_s'], e['end_s']
        for j, cap in enumerate(e['caps']):
            if cap >= 0:
                ax.barh(1 - j, b - a, left=a, height=0.8, color=colors[j])
                if b - a > 0.14:
                    ax.text((a + b) / 2, 1 - j, f'Pole {cap}', ha='center', va='center', color='white', size=9)
    ax.set_yticks([0, 1], ['Right', 'Left'])
    ax.set_ylim(-0.55, 1.55)
    for j in range(2):
        axes[1].plot(
            sites['t'],
            1000 * sites['complementarity_m'][:, j].max(axis=1),
            color=colors[j],
            lw=1.4,
            ls='-' if j == 0 else '--',
        )
        axes[2].plot(
            tr['t'],
            1000 * tr['fz_N'][:, j] * np.abs(tr['gap_m'][:, j]) / tr['weight_N'],
            color=colors[j],
            lw=1.4,
            ls='-' if j == 0 else '--',
        )
    axes[3].plot(tr['t'], 100 * tr['base_wrench_mg'], color='#098273', lw=1.6)
    for ax, title in zip(
        axes[1:],
        (
            'Relaxed complementarity at knots and midpoints   /   mm',
            'Absolute sole gap × normal force / body weight   /   mm   ·   250 Hz',
            'Normalized floating-base residual   /   %   ·   250 Hz',
        ),
    ):
        ax.set_title(title, loc='left', fontsize=11, color='#152942', weight='bold')
        ax.grid(axis='y', color='#e2e8f0', lw=0.7)
        ax.set_ylim(bottom=0.0)
    for ax in axes:
        for e in events:
            if max(e['caps']) < 0:
                ax.axvspan(e['start_s'], e['end_s'], color='#daf3ed', lw=0, zorder=-1)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9, colors='#536b80')
        ax.set_xlim(0.0, tr['t'][-1])
    axes[-1].set_xlabel('Time   /   s')
    fig.savefig(out / 'residuals.png', dpi=150)


def export(r, arena, c, x, L, history):
    import json

    from anytask.tasks.parkour.two_poles_viz import render

    sol = unpack_motion(c, x)[0]
    sites, checks = inspect_sites(r, arena, c, x, L)
    xml = arena.build_mujoco_scene(r.mjcf_path, OUT / 'work' / 'scene.xml')
    tr, events, summary = audit(r, arena, sol, xml)
    tr['weight_N'] = summary['weight_N']
    report = {
        'flight': check_flight(c, tr, events),
        'solver': history,
        'collocation': checks,
        'audit_250hz': summary,
        'threshold_N': 5.0,
        'timeline': events,
    }
    data = json.dumps(report, indent=2, allow_nan=False)
    print(data, flush=True)
    (OUT / 'report.json').write_text(data + '\n', encoding='utf-8')
    np.savez_compressed(OUT / 'collocation.npz', **sites)
    np.savez_compressed(OUT / 'trajectory_250hz.npz', **tr)
    diagnostics(tr, sites, events)
    # Combine adjacent intervals on the same pole for the replay labels only.
    labels = []
    for e in events:
        if labels and max(labels[-1]['caps']) == max(e['caps']):
            labels[-1]['end_s'] = e['end_s']
        else:
            labels.append(e.copy())
    render(r, xml, tr, labels, OUT)


def main():
    (OUT / 'work').mkdir(parents=True, exist_ok=True)
    r = PolesRobot()
    arena = PolesArena(poles=PolesArena().poles[:2])
    export(r, arena, *solve(r, arena))


if __name__ == '__main__':
    main()
