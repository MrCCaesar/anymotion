"""Shared single-body 250 Hz vectorized auditor, unified TO adapters, and standard task runner for AnyTask."""
from pathlib import Path
import numpy as np
from anyto import (
    G, align_quat_hemi, export_to_packet, fd_vel_acc, friction_cone_3d, interp_q, jit_batch,
    mujoco_penetration_scan, sample_multiphase_250hz,
)
from anyto.unified import ClearanceSpec, compile_motion, solve_motion
from anyto.viz import render_studio_media, run_pipeline, xml_lights
from anytask.registry import default_out_dir


def clr(fn, lb: float = 0.0, at: str = 'nodes', sl: slice | None = None, skip_first: bool = True, bodies=()) -> ClearanceSpec:
    """Positional shorthand for a `ClearanceSpec` (empty `bodies` resolves to the sole body in single-body specs)."""
    return ClearanceSpec(tuple(bodies), fn, lb, at, sl, skip_first)


def edge_times(tr: dict, pts) -> list[float]:
    """Phase-relative sample times: (i, f) -> e_i + f * (e_{i+1} - e_i); 'end' -> t[-1]."""
    e = tr['phase_edges']
    return [float(tr['t'][-1]) if p == 'end' else float(e[p[0]] + p[1] * (e[p[0] + 1] - e[p[0]])) for p in pts]


def contact_arrays(s: dict, cname: str, n1: int, nm: int):
    """(F, Fm, P_imp) of a unified-solution contact, or empty force arrays when the contact is inactive."""
    c = s['contacts'].get(cname)
    return (c['F'], c['Fm'], c['P_imp']) if c else (np.zeros((0, n1)), np.zeros((0, nm)), None)


def to_bodies_guess(phases, raw: list[dict], body_keys: dict[str, str], contacts_fn) -> list[dict]:
    """Pack multi-body guesses keyed `Q<s>`, `V<s>`, `A<s>` per body suffix into anyto.unified guess dicts."""
    return [g if 'bodies' in g else dict(T=g['T'], bodies={b: {k: g[k + sfx] for k in 'QVA'} for b, sfx in body_keys.items()}, contacts=contacts_fn(p, g))
            for p, g in zip(phases, raw)]


def from_bodies_sol(s: dict, body_keys: dict[str, str]) -> dict:
    """Unpack the per-body `Q<s>`, `V<s>`, `A<s>`, `Am<s>` arrays and duration of one unified-solution phase."""
    return dict(T=s['T'], **{f'{k}{sfx}': s['bodies'][b][k] for b, sfx in body_keys.items() for k in ('Q', 'V', 'A', 'Am')})


def multi_cone_3d(f_vec, n_v, t1, t2, mu: float, n_sides: int = 8):
    import casadi as ca
    return ca.vertcat(*[friction_cone_3d(f_vec[3 * i:3 * i + 3], n_v, t1, t2, mu, n_sides=n_sides) for i in range(f_vec.shape[0] // 3)])


def air_arc_guess(r, qa, qb, n: int, T: float, *, g_scale: float = 0.90, z_bump: float = 0.0, v0=None):
    t = np.linspace(0.0, T, n + 1)
    Q = np.zeros((r.nq, n + 1))
    for k, sk in enumerate(t / T):
        qk = interp_q(r.tree, qa, qb, sk)
        qk[:3] = (1.0 - sk) * qa[:3] + sk * qb[:3] + [0.0, 0.0, (0.5 * G * T * T * g_scale + z_bump) * sk * (1.0 - sk)]
        if k > 0:
            qk[3:7] = align_quat_hemi(qk[3:7], Q[3:7, k - 1])
        Q[:, k] = qk
    V, A = fd_vel_acc(r.tree, Q, t, v0=v0)
    return Q, V, A


def stance_guess(r, qs, qc, qe, target_xyz, n: int, T: float, n_pts: int, *,
                 z0: bool = False, z1: bool = False, sb: float = 0.45, place_fn=None, pulse: float = 0.9):
    ta = np.linspace(0.0, T, n + 1); sa, Q = ta / T, np.zeros((r.nq, n + 1)); place = place_fn or r.place_soles_on
    for k, sk in enumerate(sa):
        qi = interp_q(r.tree, qs, qc, np.sin(0.5 * np.pi * sk / sb)) if sk <= sb else interp_q(
            r.tree, qc, qe, 3 * ((sk - sb) / (1 - sb)) ** 2 - 2 * ((sk - sb) / (1 - sb)) ** 3)
        Q[:, k] = place(qi, target_xyz)
    Q[:, 0] = qs
    if z1: Q[:, -1] = qe
    V, A = fd_vel_acc(r.tree, Q, ta, v0=0.0 if z0 else None, v1=0.0 if z1 else None)
    F = np.zeros((3 * n_pts, n + 1))
    F[2::3, :] = (r.mass * G / max(n_pts, 1)) * (1.0 + pulse * np.exp(-((sa - 0.50) / 0.25) ** 2))
    return Q, V, A, F


def standard_studio_lights(wb, key_pos: str, key_dir: str, fill_pos: str, fill_dir: str, *,
                           key_diff: str = '0.78 0.78 0.78', fill_diff: str = '0.40 0.42 0.46',
                           key_spec: str = '0.24 0.24 0.24', fill_spec: str = '0.10 0.10 0.10'):
    """Emit standard two-point directional studio key + fill lights."""
    xml_lights(wb, [
        (key_pos, key_dir, key_diff, True, {'directional': 'true', 'specular': key_spec}),
        (fill_pos, fill_dir, fill_diff, False, {'directional': 'true', 'specular': fill_spec}),
    ])


def to_unified_guess(phases, raw: list[dict], body: str, cmap=None) -> list[dict]:
    """Pack per-phase task guess dicts into anyto.unified guess dicts."""
    out = []
    for p, g in zip(phases, raw):
        if 'bodies' in g:
            out.append(g); continue
        f_arr = g.get('L') if g.get('L') is not None else g.get('F')
        p_imp = g.get('P_imp')
        if callable(cmap):
            cg = cmap(p, g)
        else:
            spec = cmap.get(p.mode) if isinstance(cmap, dict) else cmap
            cg = {}
            if spec is not None and f_arr is not None and f_arr.size > 0:
                if isinstance(spec, str):
                    cg[spec] = dict(F=f_arr, P_imp=p_imp)
                else:
                    for cname, sl in spec:
                        cg[cname] = dict(F=f_arr[sl], P_imp=p_imp[sl] if p_imp is not None else None)
        out.append(dict(T=g['T'], bodies={body: dict(Q=g['Q'], V=g['V'], A=g['A'])}, contacts=cg))
    return out


def from_unified_sol(sol_u: list[dict], body: str | None = None, cmap=None, *, phases=None) -> list[dict]:
    """Unpack anyto.unified solution dicts into standard single-body phase dicts (Q, V, A, Am, T, L, Lm, P_imp)."""
    out = []
    ps = phases if phases is not None else [None] * len(sol_u)
    bname = body or next(iter(sol_u[0]['bodies']))
    for p, s in zip(ps, sol_u):
        b = s['bodies'][bname]; m = s['mode']; n1, nm = b['Q'].shape[1], b['Am'].shape[1]
        extra = {}
        if callable(cmap):
            L, Lm, P_imp, extra = cmap(p, s)
        else:
            spec = cmap.get(m) if isinstance(cmap, dict) else cmap
            if spec is None:
                L, Lm, P_imp = np.zeros((0, n1)), np.zeros((0, nm)), None
            elif isinstance(spec, str):
                c = s['contacts'].get(spec)
                L = c['F'] if c else np.zeros((0, n1)); Lm = c['Fm'] if c else np.zeros((0, nm)); P_imp = c['P_imp'] if c else None
            else:
                ls, lms, ps_i = [], [], []
                for item in spec:
                    if isinstance(item, int):
                        ls.append(np.zeros((item, n1))); lms.append(np.zeros((item, nm))); ps_i.append(None)
                    else:
                        c = s['contacts'][item]; ls.append(c['F']); lms.append(c['Fm']); ps_i.append(c['P_imp'])
                L, Lm = np.vstack(ls), np.vstack(lms)
                P_imp = np.concatenate(ps_i) if all(x is not None for x in ps_i) else None
        out.append(dict(name=s['name'], mode=m, Q=b['Q'], V=b['V'], A=b['A'], Am=b['Am'], T=s['T'], L=L, Lm=Lm, P_imp=P_imp, **extra))
    return out


def compile_build(pb, spec_fn, *, set_has_impact: str | None = None, **spec_kw):
    compiled = compile_motion(spec_fn(pb, **spec_kw))
    if set_has_impact:
        for d in compiled.phases:
            d['has_impact'] = bool(d['body_has_imp'][set_has_impact])
    return compiled.nlp, compiled.phases


def solve_unified(pb, spec_fn, guess_fn, body: str | None = None, cmap=None, *, unpack_map=None, guess=None,
                  max_iter: int = 1200, tol: float = 1e-6, verbose: bool = True, ipopt=None, clip_box: bool = False, **spec_kw):
    """Compile MotionSpec, pack initial guess, solve with IPOPT, and unpack single-body solution."""
    compiled = compile_motion(spec_fn(pb, **spec_kw))
    bname = body or compiled.spec.bodies[0].name
    g_u = to_unified_guess(pb.phases, guess_fn(pb) if guess is None else guess, body=bname, cmap=cmap)
    sol_u, meta = solve_motion(compiled, g_u, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt, clip_box=clip_box)
    return from_unified_sol(sol_u, body=bname, cmap=cmap if unpack_map is None else unpack_map, phases=pb.phases), meta


def audit_single_body_250hz(r, traj: dict, scene_xml: Path, inv_dyn_for_mode, *,
                            force_for_mode=None, env_body_names: tuple[str, ...] = (),
                            env_geom_filter=None, rob_geoms_for_mode=None, nonfoot_modes: set[str] | tuple[str, ...] = (),
                            cone_viol_fn=None, env_clear_fn=None, selfcol_fn=None,
                            env_skip_fn=None, scan_stride: int = 2, extra_summary_fn=None) -> tuple[dict, dict]:
    """Vectorized 250 Hz dynamics, actuation, clearance, and MuJoCo penetration audit."""
    import mujoco
    t, Q, V, A = traj['t'], traj['Q'], traj['V'], traj['A']
    modes = [str(m) for m in traj['modes']]
    N, mg = len(t), r.mass * G
    RES = np.zeros((N, r.nv))
    by_mode: dict[str, list[int]] = {}
    for i, m in enumerate(modes):
        by_mode.setdefault(m, []).append(i)
    for m, idxs in by_mode.items():
        idx_arr = np.asarray(idxs, int)
        bfn = jit_batch(inv_dyn_for_mode(m))
        F_m = force_for_mode(m, traj, idx_arr) if force_for_mode is not None else None
        RES[idx_arr] = bfn(Q[idx_arr], V[idx_arr], A[idx_arr], F_m) if (F_m is not None and F_m.size > 0) else bfn(Q[idx_arr], V[idx_arr], A[idx_arr])

    tau_ff = RES[:, r.iv]
    u_s, w_s = tau_ff / r.tau_max[None, :], V[:, r.iv] / r.w_max[None, :]
    br, tr, vr, pm = np.linalg.norm(RES[:, :6], axis=1) / mg, np.max(np.abs(u_s), axis=1), np.max(np.abs(w_s), axis=1), np.max(np.abs(0.30 * u_s + w_s), axis=1)
    cv = np.array([float(cone_viol_fn(i, modes[i], traj)) for i in range(N)]) if cone_viol_fn is not None else np.zeros(N)
    sclr = np.min(np.array(selfcol_fn.map(N)(Q.T)), axis=0) if selfcol_fn is not None else np.ones(N)
    if callable(env_clear_fn):
        eclr = np.array([float(env_clear_fn(i, modes[i], traj)) for i in range(N)])
    elif isinstance(env_clear_fn, dict):
        eclr = np.ones(N)
        for m, idxs in by_mode.items():
            if (cfn := env_clear_fn.get(m) or env_clear_fn.get('*')) is not None:
                idx_arr = np.asarray(idxs, int)
                eclr[idx_arr] = np.min(np.array(cfn.map(len(idx_arr))(Q[idx_arr].T)), axis=0)
    else:
        eclr = np.ones(N)

    mj_m = mujoco.MjModel.from_xml_path(str(scene_xml)); mj_d = mujoco.MjData(mj_m)
    env_bids = {mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, b) for b in env_body_names} - {-1}
    env_geoms = {gi for gi in range(mj_m.ngeom) if (env_geom_filter(mj_m, gi) if env_geom_filter is not None else mj_m.geom_bodyid[gi] in env_bids)}
    rob_geoms = {gi for gi in range(mj_m.ngeom) if mj_m.geom_bodyid[gi] not in ({0} | env_bids) and gi not in env_geoms}
    foot_links = r.foot_link_names
    rob_nonfoot = {gi for gi in rob_geoms if mj_m.body(mj_m.geom_bodyid[gi]).name not in foot_links}
    nf_set, mj_env, mj_sc = set(nonfoot_modes), np.zeros(N), np.zeros(N)
    for i in range(0, N, max(1, scan_stride)):
        g_rob = rob_geoms_for_mode(mj_m, rob_geoms, modes[i]) if rob_geoms_for_mode is not None else (rob_nonfoot if modes[i] in nf_set else rob_geoms)
        mj_env[i], mj_sc[i] = mujoco_penetration_scan(mj_m, mj_d, r.q_to_mj(Q[i]), [(g_rob, env_geoms, env_skip_fn), (rob_geoms, rob_geoms, None)])

    summary = dict(
        n_samples=int(N), duration_s=float(t[-1]), max_base_wrench_mg=float(np.max(br)),
        max_tau_ratio=float(np.max(tr)), max_vel_ratio=float(np.max(vr)), max_pmsm_ratio=float(np.max(pm)),
        max_cone_viol_mg=float(np.max(cv)), min_env_clear_mm=float(np.min(eclr) * 1000.0),
        min_self_clear_mm=float(np.min(sclr) * 1000.0), max_mujoco_env_pen_mm=float(np.max(mj_env) * 1000.0),
        max_mujoco_self_pen_mm=float(np.max(mj_sc) * 1000.0),
    )
    series = dict(tau_ff=tau_ff, base_wrench_mg=br, tau_ratio=tr, vel_ratio=vr, pmsm_ratio=pm)
    if extra_summary_fn is not None:
        summary.update(extra_summary_fn(traj, series, summary))
    return summary, series


def run_standard_task(*, tag: str, out_dir: Path | None, pb, solve_fn, audit_fn, cams: dict[str, str],
                      poster_t_fn, strip_t_fn, strip_labels: list[str] | None = None, save_keys: list[str] | tuple[str, ...],
                      arena_xml_name: str | None = None, fps: int = 30, hold_start_s: float = 0.25,
                      hold_end_s: float = 0.45, render_only: bool = False, verbose: bool = True,
                      q_to_mj_fn=None, post_scene_fn=None) -> dict:
    out_dir = Path(out_dir) if out_dir is not None else default_out_dir(tag)
    r, arena, xml_nm = pb.robot, pb.arena, arena_xml_name or f'{tag}_arena.xml'

    def _render(traj, scene_xml, od):
        t = traj['t']; pt = poster_t_fn(traj) if callable(poster_t_fn) else edge_times(traj, [poster_t_fn])[0]
        p_idx = ({k: int(np.argmin(np.abs(t - v))) for k, v in pt.items()} if isinstance(pt, dict) else int(np.argmin(np.abs(t - float(pt)))))
        s_idxs = [int(np.argmin(np.abs(t - float(s)))) for s in (strip_t_fn(traj) if callable(strip_t_fn) else edge_times(traj, strip_t_fn))]
        return render_studio_media(r, traj, scene_xml, od, tag, cams, poster_idx=p_idx, strip_idxs=s_idxs,
                                   fps=fps, hold_start_s=hold_start_s, hold_end_s=hold_end_s,
                                   q_to_mj_fn=q_to_mj_fn, post_scene_fn=post_scene_fn, strip_labels=strip_labels)

    return run_pipeline(
        tag=tag, out_dir=out_dir, solve_fn=solve_fn,
        scene_xml_fn=lambda _: arena.build_mujoco_scene(r.mjcf_path, out_dir / xml_nm),
        audit_fn=lambda tr, xml: audit_fn(pb, tr, xml), render_fn=_render,
        packet_fn=lambda tr, ser: export_to_packet(r, tr['t'], tr['Q'], tr['V'], tr['A'], ser['tau_ff'], tr['phase_idx']),
        save_keys=save_keys, render_only=render_only, verbose=verbose,
        receipt_builder=lambda meta, summary, media, xml, tp: dict(
            extension=tag, solver=meta, audit_250hz=summary,
            files=dict(arena_xml=str(xml), trajectory_250hz=str(tp), packet_npz=str(out_dir / 'packet.npz'), media=media),
        ),
    )


def run_single_body_task(tag: str, pb, solve_fn, audit_fn, force_channels: dict, assign_force_fn, *,
                         out_dir: Path | None = None, max_iter: int | None = None, default_max_iter: int = 1200,
                         ipopt_log: bool = True, **kw) -> dict:
    """Standard single-body solve -> 250 Hz sample -> audit -> media -> receipt runner."""
    od = Path(out_dir) if out_dir is not None else default_out_dir(tag)

    def _solve():
        ipopt = {'ipopt.output_file': str(od / 'ipopt.log'), 'ipopt.file_print_level': 5} if ipopt_log else None
        sol, meta = solve_fn(pb, max_iter=max_iter or default_max_iter, verbose=kw.get('verbose', True), ipopt=ipopt)
        return sample_multiphase_250hz(pb.robot, sol, force_channels=force_channels, assign_force_fn=assign_force_fn), meta

    return run_standard_task(tag=tag, out_dir=od, pb=pb, solve_fn=_solve, audit_fn=audit_fn, **kw)
