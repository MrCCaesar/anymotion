"""Translate any AnyFlip Problem (all 8 morphologies, all 489 tasks) into a unified declarative MotionSpec.

Every robot and stunt compiles through `anyto.unified.compile_motion` with ONE shared universal
`DimensionlessCostCfg()` and zero custom escape-hatch constraints.
"""
from __future__ import annotations

import numpy as np

from scipy.spatial.transform import Rotation as Rot

from anyto import G
from anyto.unified import (
    BodySpec, BoxGoal, ClearanceSpec, ContactSpec, DimensionlessCostCfg,
    JointBox, MotionSpec, OrientFix, PhaseSpec, QuatCone, RefTrackGoal,
    SpinGoal, StateFix, compile_motion, solve_motion,
)
from .problem import Problem, phase_weights

UNIFIED_COST = DimensionlessCostCfg()


def problem_to_motion_spec(pb: Problem, task_id: str = 'anyflip', *, cost: DimensionlessCostCfg = UNIFIED_COST) -> MotionSpec:
    """Convert an AnyFlip Problem into a pure declarative MotionSpec with zero per-task weight tuning."""
    r = pb.robot
    r_sym = r.symbolic()
    fl_i = next((i for i, p in enumerate(pb.phases) if not p.contact), None)
    has_flight = fl_i is not None
    h_ref = max(float(pb.q_start[2]), float(pb.q_end[2]))
    xy_tol = pb.xy_tol * h_ref

    is_roll = abs(pb.axis[0]) > 0.5
    is_yaw = abs(pb.axis[2]) > 0.5
    is_flip = has_flight and abs(pb.theta) >= np.pi - 1e-3 and not is_yaw
    is_yaw360 = has_flight and is_yaw and abs(pb.theta) >= 2.0 * np.pi - 1e-3
    is_sym = bool(pb.mirror is not None)
    Rs, Re = Rot.from_quat(pb.q_start[3:7]), Rot.from_quat(pb.q_end[3:7])
    pure_axis = (not is_sym) and abs(pb.theta) > 1e-6 and ((Rot.from_rotvec(pb.axis * pb.theta) * Rs).inv() * Re).magnitude() < 1e-3
    sym_ends = bool(r.mirror) and all(
        abs(pb.q_start[r.iq[i]] - s * pb.q_start[r.iq[j]]) < 1e-4
        and abs(pb.q_end[r.iq[i]] - s * pb.q_end[r.iq[j]]) < 1e-4
        for i, j, s in r.mirror
    )
    foot_locked = any(r.ee[e].kind == 'foot' and all(e in p.contact for p in pb.phases) for e in range(len(r.ee)))

    body = BodySpec(
        name='robot',
        robot=r,
        q_nom=pb.q_start.copy(),
        h_ref=h_ref,
        use_symmetry_cost=(not is_sym) and sym_ends,
        use_non_pitch_cost=True,
        mirror_subspace=is_sym,
    )

    phases: list[PhaseSpec] = []
    n_ph = len(pb.phases)
    for ip, p in enumerate(pb.phases):
        is_flight = (len(p.contact) == 0)
        is_pivot = has_flight and (0 < ip < fl_i) and bool(p.contact) and (
            set(p.contact) != set(pb.phases[0].contact) or bool(p.pt_only)
        )
        is_push = has_flight and (ip < fl_i) and (not is_pivot)
        is_land = has_flight and (ip == n_ph - 1)
        contacts = ()
        if p.contact:
            if has_flight:
                rb_c = 0.08 if is_push else (0.12 if (is_land or is_pivot) else None)
            else:
                wh = [e for e in p.contact if r.ee[e].kind == 'wheel']
                rb_c = 0.08 if (wh and all(e in q_.contact for q_ in pb.phases for e in wh)) else None
            contacts = (
                ContactSpec(
                    name='ground_ee',
                    body='robot',
                    kind='ee',
                    ee_indices=tuple(p.contact),
                    pt_only=tuple(p.pt_only),
                    friction=r.mu,
                    impact=bool(ip > 0 and len(pb.phases[ip - 1].contact) == 0),
                    roll_box=rb_c,
                ),
            )
        clearances: list[ClearanceSpec] = []
        if r_sym['clear'] is not None:
            clearances.append(ClearanceSpec(bodies=('robot',), fn=r_sym['clear'], lb=r.clear_min, at='nodes'))
        if r_sym['selfcol'] is not None:
            clearances.append(ClearanceSpec(bodies=('robot',), fn=r_sym['selfcol'], lb=0.0, at='both'))

        goals: list = []
        if ip == 0:
            goals.append(StateFix('robot', q=pb.q_start, v=np.zeros(r.nv), at='start'))
        if is_push:
            same_st = (set(pb.phases[0].contact) == set(pb.phases[-1].contact)
                       and float(np.linalg.norm(Rs.as_matrix()[2] - Re.as_matrix()[2])) < 0.08)
            push_tol_eff = (1.05 if abs(pb.theta) >= 4.0 * np.pi - 1e-3
                            else (0.45 if (same_st and (is_yaw or abs(pb.theta) < 1e-3)) else pb.push_tol))
            goals.append(BoxGoal('robot', (0, 1), pb.q_start[:2] - xy_tol, pb.q_start[:2] + xy_tol, at=slice(1, p.n + 1)))
            goals.append(QuatCone('robot', pb.q_start[3:7], float(np.cos(push_tol_eff / 2.0)), at=slice(1, p.n + 1), sign_invariant=True))
            goals.append(RefTrackGoal('robot', pb.q_start, w_pos=6.0, w_ori=8.0, w_joint=0.0, knot_slice=slice(1, p.n + 1), pos_axes=(0, 1)))
        if ip == n_ph - 1:
            if is_land:
                goals.append(BoxGoal('robot', (0, 1), pb.q_end[:2] - xy_tol, pb.q_end[:2] + xy_tol, at=slice(0, p.n + 1)))
                goals.append(QuatCone('robot', pb.q_end[3:7], float(np.cos(pb.td_tol / 2.0)), at=slice(0, p.n), sign_invariant=True))
                goals.append(RefTrackGoal('robot', pb.q_end, w_pos=8.0, w_ori=18.0, w_joint=0.0, knot_slice=slice(0, p.n), pos_axes=(0, 1)))
                goals.append(RefTrackGoal('robot', pb.q_end, w_pos=0.0, w_ori=18.0, w_joint=0.0, knot_slice=slice(0, 1), pos_axes=()))
                if float(Re.as_matrix()[2, 2]) > 0.5 and float(pb.q_end[2]) > 0.20:
                    goals.append(BoxGoal('robot', 2, -np.inf, 0.82 * float(pb.q_end[2]), at=max(1, p.n // 4)))
            else:
                goals.append(BoxGoal('robot', (0, 1), pb.q_end[:2] - xy_tol, pb.q_end[:2] + xy_tol, at='end'))
            goals.append(StateFix('robot', v=np.zeros(r.nv), at='end'))
            if not foot_locked:
                goals.append(BoxGoal('robot', 2, float(pb.q_end[2]), float(pb.q_end[2]), at='end'))
                goals.append(OrientFix('robot', pb.q_end[3:7], at='end'))
            if np.any(np.isfinite(r.qlo)):
                goals.append(JointBox('robot', pb.q_end[r.iq], tol=0.0, at='end'))

        if is_roll:
            sym_s, np_s = (0.35 if is_flight else 0.0), (0.35 if is_flight else 0.0)
        elif is_yaw:
            sym_s, np_s = (1.0 if is_flight else 0.0), (1.0 if is_flight else 0.15)
        else:
            sym_s, np_s = (25.0 if not is_land else 8.0), (2.0 if is_flight else 1.0)

        if is_flight:
            q_nom_ov = (pb.q_start, pb.q_end)
        elif not has_flight:
            u0, u1 = ip / n_ph, (ip + 1) / n_ph
            qa, qb = pb.q_start.copy(), pb.q_start.copy()
            qa[r.iq] = (1.0 - u0) * pb.q_start[r.iq] + u0 * pb.q_end[r.iq]
            qb[r.iq] = (1.0 - u1) * pb.q_start[r.iq] + u1 * pb.q_end[r.iq]
            q_nom_ov = (qa, qb)
        elif is_pivot:
            qm = pb.q_start.copy()
            qm[r.iq] = 0.5 * (pb.q_start[r.iq] + pb.q_end[r.iq])
            q_nom_ov = qm
        else:
            q_nom_ov = pb.q_end if (is_land or ip == n_ph - 1) else pb.q_start
        tuck_b = {'robot': 1.0} if (is_flight and is_flip) else ({'robot': 0.25} if (is_flight and is_yaw360) else {})

        w_grd = phase_weights(p, has_flight, ip, n_ph)
        phases.append(PhaseSpec(
            name=p.name,
            n=p.n,
            T=p.T,
            contacts=contacts,
            clearances=tuple(clearances),
            goals=tuple(goals),
            q_nom_override={'robot': q_nom_ov},
            tuck_bodies=tuck_b,
            sym_scale={'robot': sym_s},
            np_scale={'robot': np_s},
            grid_weights=w_grd,
            metadata={'mode': 'flight' if is_flight else p.name},
        ))

    spin_goals = ()
    if (not foot_locked) and (abs(pb.theta) > 1e-3 or has_flight):
        pre_tol_eff = (1.05 if abs(pb.theta) >= 4.0 * np.pi - 1e-3 else (0.72 if len(pb.phases[0].contact) >= 3 else (0.45 if is_yaw else pb.push_tol)))
        spin_goals = (
            SpinGoal(
                body='robot',
                axis=pb.axis,
                theta=pb.theta,
                anti_windup=0.95 if abs(pb.theta) >= 4.0 * np.pi - 1e-3 else 0.65,
                pre_tol=pre_tol_eff if (has_flight and fl_i == 1) else None,
                td_tol=pb.td_tol,
                tol=0.20 if (is_sym or pure_axis) else float(min(np.pi / 2.0, 0.45 * abs(pb.theta))),
                pure_axis=pure_axis,
                axis_body=Rs.inv().apply(pb.axis) if pure_axis else None,
            ),
        )
    return MotionSpec(
        name=f'{r.name}:{task_id}',
        bodies=(body,),
        phases=tuple(phases),
        cost=cost,
        spin_goals=spin_goals,
    )


def convert_initial_guess(pb: Problem, g_raw: list[dict]) -> list[dict]:
    """Convert AnyFlip initial_guess() output into unified solve_motion() guess format."""
    r = pb.robot
    guess = []
    for ip, (p, g) in enumerate(zip(pb.phases, g_raw)):
        pts = [j for e in p.contact for j in ([r.fslice[e].start] if e in p.pt_only else range(r.fslice[e].start, r.fslice[e].stop))]
        contacts_g = {}
        if pts:
            F_arr = np.vstack([g['L'][j] for j in pts])
            p_imp = None
            if ip > 0 and len(pb.phases[ip - 1].contact) == 0:
                p_imp = np.tile([0.0, 0.0, r.mass * G * g['T_prev'] / 2.0 / len(pts)], len(pts))
            contacts_g['ground_ee'] = dict(F=F_arr, P_imp=p_imp)
        guess.append(dict(
            T=g['T'],
            bodies={'robot': dict(Q=g['Q'], V=g['V'], A=g['A'], W=g['W'])},
            contacts=contacts_g,
        ))
    return guess


def unpack_to_anyflip(pb: Problem, sol: list[dict]) -> list[dict]:
    """Convert unified unpack_motion() output into AnyFlip export() phase list format."""
    r = pb.robot
    out = []
    for p, s in zip(pb.phases, sol):
        pts = [j for e in p.contact for j in ([r.fslice[e].start] if e in p.pt_only else range(r.fslice[e].start, r.fslice[e].stop))]
        Lf = np.zeros((3 * r.npts, p.n + 1))
        Lfm = np.zeros((3 * r.npts, p.n))
        if pts:
            F_c = s['contacts']['ground_ee']['F']
            Fm_c = s['contacts']['ground_ee']['Fm']
            for k_i, pt_idx in enumerate(pts):
                Lf[3 * pt_idx:3 * pt_idx + 3] = F_c[3 * k_i:3 * k_i + 3]
                Lfm[3 * pt_idx:3 * pt_idx + 3] = Fm_c[3 * k_i:3 * k_i + 3]
        b = s['bodies']['robot']
        out.append(dict(Q=b['Q'], V=b['V'], A=b['A'], Am=b['Am'], T=s['T'], L=Lf, Lm=Lfm))
    return out


def solve_unified(pb: Problem, g_raw: list[dict], *, task_id: str = 'anyflip', max_iter: int = 5000,
                  tol: float = 1e-6, verbose: bool = True, ipopt: dict | None = None) -> dict:
    """Compile and solve an AnyFlip Problem through the unified anyto.unified compiler."""
    spec = problem_to_motion_spec(pb, task_id=task_id)
    compiled = compile_motion(spec)
    guess = convert_initial_guess(pb, g_raw)
    opts = {
        'ipopt.acceptable_tol': 1e-2, 'ipopt.acceptable_dual_inf_tol': 1e-2,
        'ipopt.acceptable_compl_inf_tol': 1e-2, 'ipopt.acceptable_constr_viol_tol': 1e-6,
        'ipopt.acceptable_obj_change_tol': 5e-3, 'ipopt.acceptable_iter': 15,
    }
    opts.update(ipopt or {})
    sol, meta = solve_motion(compiled, guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=opts)
    return dict(
        ok=meta['ok'], status=meta['status'], iters=meta['iters'],
        wall=meta['wall_s'], setup=meta['setup_s'], objective=meta['objective'],
        phases=unpack_to_anyflip(pb, sol), telemetry=meta['telemetry'],
    )
