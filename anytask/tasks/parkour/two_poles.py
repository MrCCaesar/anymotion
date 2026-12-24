"""Two-pole G1 jump. Discover contacts on a free mesh, then refine with AnyTO."""

import json
from itertools import groupby
from pathlib import Path

import casadi as ca
import numpy as np

from anytask import (
    FOOT_PTS,
    NLP,
    G,
    audit_single_body_250hz,
    ballistic_flight_guess,
    np_cylinder_dist,
    pyramid_cone_viol,
    run_ipopt_nlp,
    sample_coupled_250hz,
    stance_guess,
)
from anytask.apparatus import clr
from anytask.tasks.parkour.poles import HEEL_CORNERS, PolesArena, PolesRobot
from anyto.math import friction_pyramid
from anyto.unified import (
    BodySpec,
    BoxGoal,
    ContactSpec,
    DimensionlessCostCfg,
    JointBox,
    MotionSpec,
    PhaseSpec,
    QuatCone,
    StateFix,
    compile_motion,
    pack_initial_guess,
    unpack_motion,
)

OUT = Path('outputs/anytask/two_poles')


def discover(arena, com0, n=30):
    """Reduced point mass + two independent foot paths. Forces are in body weights.

    s=0/1 denotes a foot at either cap, 0<s<1 a swing. The force-gap
    product uses both ends of the interval, so a moving foot cannot push.
    No support mask, phase boundary, flight time or zero-force window is supplied.
    """
    a, b = (arena.pole_top(j) for j in range(2))
    diff = b - a
    x0 = None
    stages = []
    for eps in (1e-2, 1e-3, 1e-4, 1e-6):
        model = NLP()
        pos = model.var(3, n + 1)
        vel = model.var(3, n + 1)
        s = model.var(2, n + 1, lb=0, ub=1)
        f = model.var(12, n, lb=-3, ub=3)
        T = model.var(1, lb=0.65, ub=2.3)
        for k in (0, n):
            goal = com0 + diff * (k / n)
            model.bound(pos[:, k], goal, goal)
            model.bound(vel[:, k], 0, 0)
            model.bound(s[:, k], k / n, k / n)

        def defects(p, v, pe, ve, u, ue, load, duration, eps=eps):
            h = duration / n
            acc = G * (ca.sum2(ca.reshape(load, 3, 4)) - ca.DM([0, 0, 1]))
            rows = [
                (ve - v - h * acc, 0, 0),
                (pe - p - h * (v + ve) / 2, 0, 0),
                (ue - u, 0, np.inf),
                (ue - u - 3.7 * h, -np.inf, 0),
            ]
            for foot in range(2):
                for j in range(2):
                    idx = 3 * (foot * 2 + j)
                    force = load[idx : idx + 3]
                    normal = force[2]
                    gap = ue[foot] if j == 0 else 1 - u[foot]
                    rows.extend(
                        [
                            (normal, 0, np.inf),
                            (normal * gap, -np.inf, eps),
                            (arena.friction / np.sqrt(2) * normal + force[:2], 0, np.inf),
                            (arena.friction / np.sqrt(2) * normal - force[:2], 0, np.inf),
                        ]
                    )
            return rows

        def reach(p, u):
            rows = []
            for foot in range(2):
                t = u[foot]
                # Relative to the hip line, with nominal lateral stance offsets cancelled.
                d = p - (ca.DM(a) + t * diff)
                rows.extend(
                    [
                        (ca.sumsqr(d[:2]), 0, 0.42**2),
                        (d[2], 0.38, 1.32),
                        (d[2] - 0.76 - 2.4 * t * (1 - t), -np.inf, 0),
                    ]
                )
            return rows

        model.subject_to(defects, [pos[:, :-1], vel[:, :-1], pos[:, 1:], vel[:, 1:], s[:, :-1], s[:, 1:], f, T])
        model.subject_to(reach, [pos, s])
        model.minimize(lambda z: 1.2 * z, [T])
        model.minimize(
            lambda load, u, ue, t: 0.32 * ca.sumsqr(load) * t / n + 0.02 * ca.sumsqr(ue - u) * n / t,
            [f, s[:, :-1], s[:, 1:], T],
        )
        model.minimize(lambda l, r: 0.012 * ca.sumsqr(r - l), [f[:, :-1], f[:, 1:]])
        if x0 is None:
            x0 = np.zeros(model.nx)
            line = np.linspace(0, 1, n + 1)
            x0[pos] = com0[:, None] + diff[:, None] * line
            x0[s] = line
            x0[f[2::3]] = 0.25
            x0[T] = 1.6
        x0, info = run_ipopt_nlp(model, x0, verbose=False, max_iter=700, tol=1e-7)
        stages.append(dict(eps=eps, **info))
        print('discovery', eps, info['status'], info['iters'], info['inf_pr_last'], flush=True)
        if not info['ok']:
            raise RuntimeError(info)
    return {
        'time': np.linspace(0, x0[T].item(), n + 1),
        'pos': x0[pos].T,
        'progress': x0[s].T,
        'loads': x0[f].T.reshape(n, 2, 2, 3),
        'stages': stages,
    }


def contact_runs(seed, threshold=0.02):
    """Compress the discovered active set; -1 means the corresponding foot is free."""
    normal = seed['loads'][..., 2]
    if (np.sum(normal > threshold, axis=2) > 1).any():
        raise ValueError('One foot loaded both caps; tighten complementarity')
    codes = np.where(normal.max(axis=2) > threshold, normal.argmax(axis=2), -1)
    return [(tuple(map(int, key)), len(list(run))) for key, run in groupby(map(tuple, codes))]


def build_full_body(r, arena, seed, stage):
    """Turn the detected active set into a variable-duration collocation mesh."""
    coarse = stage == 'coarse'
    fine = stage == 'fine'
    # Bounds on each contact point relative to the actual cap. Small
    # positive offsets compensate for the tilt of the nominal foot frames.
    offset, tol = {'coarse': (0.0, 0.002), 'refine': (0.00022, 0.0004), 'fine': (0.00038, 0.00038)}[stage]
    fn = r.symbolic(arena)
    runs = contact_runs(seed)
    stand = [r.pole_stand_pose(arena.pole_top(j)) for j in range(2)]
    final = stand[-1]
    phases, guess = [], []
    q0 = stand[0].copy()
    if fine:
        # Offset the nominal toe capsule within the contact tolerance.
        q0[2] += 0.0002
    k = 0
    for i, (caps, count) in enumerate(runs):
        first, last = i == 0, i == len(runs) - 1
        dt = seed['time'][k + count] - seed['time'][k]
        k += count
        n = max(6, round(dt / 0.13)) * (2 if fine else 1)
        name = f'run_{i}'
        contacts, forces, goals = [], {}, []
        clears = [clr(fn['body_clear'], 0.015, 'both'), clr(fn['selfcol'], 0.0 if coarse else 0.005, 'both')]
        if first:
            goals.append(StateFix('g1', q=q0, v=np.zeros(r.nv), at='start'))
        if last:
            goals += [
                StateFix('g1', v=np.zeros(r.nv), at='end'),
                JointBox('g1', final[r.iq], tol=0.08, at='end'),
                BoxGoal('g1', 2, final[2] - 0.02, final[2] + 0.02, at='end'),
                QuatCone('g1', final[3:7], 0.999, at='end'),
            ]

        for foot, j in enumerate(caps):
            if j < 0:
                continue
            pole = arena.poles[j]
            side = ('left', 'right')[foot]
            frames = FOOT_PTS[3 * foot : 3 * foot + 3]
            contacts.append(
                ContactSpec(
                    side,
                    'g1',
                    'surface',
                    friction=arena.friction,
                    z_plane=pole.z_top + offset,
                    disk=(pole.x, pole.y, pole.radius - 0.004),
                    pos_tol=tol,
                    frame_ids=tuple(r.foot_frames[nm] for nm in frames),
                    extra_disk_frame_ids=(r.heel_corner_frames[HEEL_CORNERS[foot]],),
                    vel_frame_ids=(r.tree.get_frame_id(side + '_ankle_roll_link'),),
                    impact=not first and runs[i - 1][0][foot] != j,
                )
            )

        if contacts:
            if coarse and len(set(caps)) == 1:
                clears.append(clr(fn['foot_clear_excl'][max(caps)], 0.006, 'both'))
            else:
                # Collision proxy spheres extend 0.5 mm below the sole frames.
                lower = -0.00055 if fine else -0.001
                clears.append(clr(fn['foot_clear_all'], lower, 'both'))
        else:
            clears += [
                clr(fn['foot_clear_all'], 0.006, 'nodes', slice(1, n), False),
                clr(fn['foot_clear_all'], 0.003, 'mid', slice(0, n), False),
            ]
        phases.append(PhaseSpec(name, n, (0.06, 1.5), tuple(contacts), tuple(clears), tuple(goals)))
        if not coarse:
            continue
        if contacts:
            T = min(0.8, max(0.2, dt))
            top = arena.pole_top(max(caps))
            Q, V, A, F = stance_guess(
                r,
                q0,
                r.pole_crouch_pose(top),
                stand[max(caps)],
                top,
                n,
                T,
                3 * len(contacts),
                z0=first,
                z1=last,
                place_fn=r._place_soles_on,
            )
            for j, c in enumerate(contacts):
                forces[c.name] = {'F': F[9 * j : 9 * j + 9]}
                if c.impact:
                    dv = V[2, 0] - guess[-1]['bodies']['g1']['V'][2, -1]
                    fz = 0.35 * r.mass * max(0.0, dv) / (3 * len(contacts))
                    forces[c.name]['P_imp'] = np.tile([0.0, 0.0, fz], 3)
        else:
            target = max(runs[i + 1][0]) if not last else 1
            top = arena.pole_top(target)
            crouch = r.pole_crouch_pose(top)
            td = crouch.copy()
            td[r.iq] = 0.45 * stand[target][r.iq] + 0.55 * crouch[r.iq]
            q1 = r._place_soles_on(td, top)
            T = max(dt, 1.4 * np.sqrt(np.linalg.norm(q1[:2] - q0[:2]) / G))
            Q, V, A = ballistic_flight_guess(r, fn['com'], q0, q1, n, T, 0.0, 0.0, q_tuck=crouch[r.iq], amp=0.5)
            if not first:
                guess[-1]['bodies']['g1']['V'][:, -1] = V[:, 0]
        guess.append({'T': T, 'bodies': {'g1': {'Q': Q, 'V': V, 'A': A}}, 'contacts': forces})
        q0 = Q[:, -1]

    body = BodySpec('g1', r, q_nom=final, h_ref=float(final[2] - arena.poles[1].z_top))
    cost = DimensionlessCostCfg(
        w_res_int=5000.0 if fine else 500.0, int_nodes=() if coarse else (0.2113248654, 0.7886751346)
    )
    compiled = compile_motion(MotionSpec('two_poles', (body,), tuple(phases), cost))
    if not coarse:
        compiled.nlp.bound(compiled.phases[-1]['bodies']['g1']['As'][:, -1], 0.0, 0.0)

    # Constrain the middle Bezier control point of every quadratic force.
    # Together with the endpoints this keeps the entire curve in the friction pyramid.
    def inside(f0, fm, f1):
        return [(friction_pyramid(2 * fm - 0.5 * (f0 + f1), arena.friction), 0.0, np.inf)]

    for p in compiled.phases:
        if not coarse:
            b = p['bodies']['g1']

            # The joint interpolants are quartics. Bound their other three
            # Bernstein coefficients to control overshoot between collocation points.
            def joints(q0, v0, qm, q1, v1, duration, n=p['p'].n):
                hv = duration * body.sv / (4 * n)
                left = q0 + hv * v0
                right = q1 - hv * v1
                mid = (16 * qm - q0 - 4 * left - 4 * right - q1) / 6
                return [(x, r.qlo, r.qhi) for x in (left, mid, right)]

            q, v = b['Q'][r.iq], b['Vs'][r.iv]
            compiled.nlp.subject_to(joints, [q[:, :-1], v[:, :-1], b['Qm'][r.iq], q[:, 1:], v[:, 1:], p['T']])
        for c in p['contacts'].values():
            compiled.nlp.subject_to(inside, [c['F'][:, :-1], c['Fm'], c['F'][:, 1:]])
    return compiled, guess


def bisect(sol):
    """Subdivide each Hermite-Simpson polynomial for a finer initial guess."""
    from copy import deepcopy

    from anyto.math import eval_hermite_batch, eval_quad

    refined = deepcopy(sol)
    for p in refined:
        b = p['bodies']['g1']
        n = b['Am'].shape[1]
        s = np.linspace(0, n, 4 * n + 1)
        k = np.minimum(s.astype(int), n - 1)
        q, v, a = eval_hermite_batch(
            b['Q'][:, k].T,
            b['V'][:, k].T,
            b['A'][:, k].T,
            b['Am'][:, k].T,
            b['A'][:, k + 1].T,
            np.full(len(s), p['T'] / n),
            s - k,
        )
        p['bodies']['g1'] = {'Q': q[::2].T, 'V': v[::2].T, 'A': a[::2].T, 'Am': a[1::2].T}
        for c in p['contacts'].values():
            f = eval_quad(c['F'], c['Fm'], k, s - k)
            c.update(F=f[:, ::2], Fm=f[:, 1::2])
    return refined


def sample_and_check(r, arena, seed, sol, xml):
    """Independent dense audit with the physical units of the AnyTask model."""
    fn = r.symbolic(arena)
    phases, timeline = [], []
    clock = 0.0
    zero = np.zeros(r.nv)
    for i, (p, (caps, _)) in enumerate(zip(sol, contact_runs(seed), strict=True)):
        b = p['bodies']['g1']
        n = b['Q'].shape[1] - 1
        f, fm, impulse = np.zeros((18, n + 1)), np.zeros((18, n)), np.zeros(18)
        for j, side in enumerate(('left', 'right')):
            if side in p['contacts']:
                c = p['contacts'][side]
                sl = slice(9 * j, 9 * j + 9)
                f[sl], fm[sl] = c['F'], c['Fm']
                if c['P_imp'] is not None:
                    impulse[sl] = c['P_imp']
        item = {
            'start_s': clock,
            'end_s': clock + p['T'],
            'intervals': n,
            'caps': caps,
            'vertical_impulse_Ns': impulse.reshape(2, 3, 3)[:, :, 2].sum(axis=1).tolist(),
        }
        if impulse.any():
            q = b['Q'][:, 0]

            def ankle_vz(v, q=q):
                return np.array(fn['foot_kin'](q, v)[2]).reshape(2, 6)[:, 2].tolist()

            item.update(
                pre_ankle_vz_mps=ankle_vz(phases[-1]['V'][:, -1]), post_ankle_vz_mps=ankle_vz(b['V'][:, 0])
            )
            dv = b['V'][:, 0] - phases[-1]['V'][:, -1]
            residual = fn['inv_dyn_foot'](q, zero, dv, impulse) - fn['inv_dyn_flight'](q, zero, zero)
            item.update(
                impact_balance_inf=float(ca.norm_inf(residual)),
                impulse_cone_violation_Ns=float(pyramid_cone_viol(impulse, arena.friction)),
            )
        timeline.append(item)
        phases.append(dict(**b, name=p['name'], mode=p['mode'], T=p['T'], F=f, Fm=fm, impulse=impulse))
        clock += p['T']
    tr = sample_coupled_250hz(
        phases, [('', r.tree, 'Q', 'V', 'A', 'Am', False)], force_specs=[('F_foot', 'F', 'Fm', 18)]
    )
    summary, series = audit_single_body_250hz(
        r,
        tr,
        xml,
        lambda mode: fn['inv_dyn_foot'],
        force_for_mode=lambda mode, t, idx: t['F_foot'][idx],
        env_body_names=('poles_apparatus',),
        env_geom_filter=lambda m, i: m.geom(i).name in {'floor', 'pole_0_col', 'pole_1_col'},
        cone_viol_fn=lambda i, mode, t: pyramid_cone_viol(t['F_foot'][i], arena.friction) / (r.mass * G),
        env_clear_fn={'*': fn['body_clear']},
        selfcol_fn=fn['selfcol'],
        scan_stride=1,
    )
    N = len(tr['t'])
    Q, V = tr['Q'], tr['V']
    com = np.array(fn['com'].map(N)(Q.T)).T
    feet, heels, _ = fn['foot_kin'].map(N)(Q.T, V.T)
    points = np.concatenate([np.array(feet).T.reshape(N, 2, 3, 3), np.array(heels).T.reshape(N, 2, 1, 3)], axis=2)
    gaps = np.array(
        [
            [
                min(np_cylinder_dist(pt, (p.x, p.y), 0.0, p.z_top, p.radius) for p in arena.poles for pt in shoe)
                for shoe in pair
            ]
            for pair in points
        ]
    )
    margins, drift = [], []
    for i, event in enumerate(timeline):
        for j, cap in enumerate(event['caps']):
            if cap < 0:
                continue
            xy = points[tr['phase_idx'] == i, j, :, :2]
            margins.append(arena.poles[cap].radius - np.linalg.norm(xy - arena.pole_top(cap)[:2], axis=2).max())
            drift.append(np.linalg.norm(xy - xy[:1], axis=2).max())
    fz = tr['F_foot'].reshape(N, 2, 3, 3)[:, :, :, 2].sum(axis=2)
    joints = Q[:, r.iq]
    summary.update(
        joint_violation_rad=float(max(0.0, (r.qlo - joints).max(), (joints - r.qhi).max())),
        final_speed_inf=float(np.abs(phases[-1]['V'][:, -1]).max()),
        final_accel_inf=float(np.abs(phases[-1]['A'][:, -1]).max()),
        max_foot_drift_mm=float(max(drift) * 1000),
        min_cap_margin_mm=float(min(margins) * 1000),
        min_gap_mm=float(gaps.min() * 1000),
        com_peak_m=float(com[:, 2].max()),
        final_vertical_load_N=float(fz[-1].sum()),
        weight_N=float(r.mass * G),
        rms_base_wrench_mg=float(np.sqrt(np.mean(series['base_wrench_mg'] ** 2))),
    )
    tr.update(
        series,
        com=com,
        gap_m=gaps,
        fz_N=fz,
        sole_points=points,
        impulses_Ns=np.stack([p['impulse'] for p in phases]),
    )
    return tr, timeline, summary


def solve(r, arena, seed):
    """Successively tighten the same inferred contacts and bisect the mesh."""
    print('discovered', contact_runs(seed), flush=True)
    sol = None
    stages = []
    for stage in ('coarse', 'refine', 'fine'):
        compiled, guess = build_full_body(r, arena, seed, stage)
        if stage == 'coarse':
            x0 = pack_initial_guess(compiled, guess)
            opts = {'ipopt.mu_strategy': 'adaptive'}
        else:
            warm = bisect(sol) if stage == 'fine' else sol
            x0 = pack_initial_guess(compiled, warm, u_clip=0.95)
            opts = {
                'ipopt.mu_init': 1e-5,
                'ipopt.bound_push': 1e-6,
                'ipopt.bound_frac': 1e-5,
                'ipopt.slack_bound_push': 1e-6,
                'ipopt.slack_bound_frac': 1e-5,
            }
        x, info = run_ipopt_nlp(compiled.nlp, x0, tag=stage, max_iter=500, tol=1e-6, ipopt=opts)
        stages.append(dict(stage=stage, **info))
        print(stage, info, flush=True)
        if not info['ok']:
            raise RuntimeError(info)
        sol = unpack_motion(compiled, x)
    return sol, stages


def export(r, arena, seed, sol, stages):
    from .two_poles_viz import render

    xml = arena.build_mujoco_scene(r.mjcf_path, OUT / 'work' / 'scene.xml')
    tr, events, summary = sample_and_check(r, arena, seed, sol, xml)
    progress = seed['progress']
    gap = np.stack([progress[1:], 1 - progress[:-1]], axis=2)
    product = seed['loads'][..., 2] * gap
    report = {
        'max_relaxed_product': float(product.max()),
        'discovery': seed['stages'],
        'runs': contact_runs(seed),
        'full_body': stages,
        'timeline': events,
        'audit': summary,
    }
    data = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    print(data, flush=True)
    (OUT / 'report.json').write_text(data + '\n', encoding='utf-8')
    np.savez_compressed(OUT / 'discovery.npz', **{k: v for k, v in seed.items() if k != 'stages'})
    np.savez_compressed(OUT / 'trajectory_250hz.npz', **tr)
    knots = {}
    for i, p in enumerate(sol):
        knots[f'{i}_T'] = p['T']
        for k, v in p['bodies']['g1'].items():
            knots[f'{i}_{k}'] = v
        for side, c in p['contacts'].items():
            for k, v in c.items():
                if v is not None:
                    knots[f'{i}_{side}_{k}'] = v
    np.savez_compressed(OUT / 'collocation.npz', **knots)
    render(r, xml, tr, events, OUT)


def main():
    (OUT / 'work').mkdir(parents=True, exist_ok=True)
    r = PolesRobot()
    arena = PolesArena(poles=PolesArena().poles[:2])
    q0 = r.pole_stand_pose(arena.pole_top(0))
    seed = discover(arena, np.array(r.symbolic(arena)['com'](q0)).ravel())
    sol, stages = solve(r, arena, seed)
    export(r, arena, seed, sol, stages)


if __name__ == '__main__':
    main()
