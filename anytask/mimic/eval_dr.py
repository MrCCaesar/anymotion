"""Reproducible 9-axis + elliptic + multi-axis combined CPU FP32 ONNX DR stress evaluation for AnyTask.

Evaluates every exported ``outputs/anytask/mimic/<task>/web_mimic/`` BlinkMimic 2 policy under identical
closed-loop physics (full-command delay ring buffer, 4-quadrant PMSM voltage-speed clipping, non-adjacent
self-collision, Galilean-invariant grips, and observation history) and writes
``outputs/anytask/benchmarks/anytask_dr_eval.json``.

    python -m anytask.mimic.eval_dr
    python -m anytask.mimic.eval_dr wallflip vault trapeze --workers 4
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import mujoco
import numpy as np

from anyto.math import MOTOR_KNEE
from anytask.registry import TASKS
from anytask.robots import ROOT

from .reference import CACHE_DIR

BENCH_OUT = ROOT / 'outputs' / 'anytask' / 'benchmarks' / 'anytask_dr_eval.json'

DR_9_SCENARIOS = [
    ('fric_05',      dict(mu_scale=0.50, mass_scale=1.00, pd_scale=1.00, delay_ms=0.0,  obs_noise=0.00, cone='pyramidal')),
    ('fric_14',      dict(mu_scale=1.40, mass_scale=1.00, pd_scale=1.00, delay_ms=0.0,  obs_noise=0.00, cone='pyramidal')),
    ('mass_p10',     dict(mu_scale=1.00, mass_scale=1.10, pd_scale=1.00, delay_ms=0.0,  obs_noise=0.00, cone='pyramidal')),
    ('mass_m10',     dict(mu_scale=1.00, mass_scale=0.90, pd_scale=1.00, delay_ms=0.0,  obs_noise=0.00, cone='pyramidal')),
    ('pd_p15',       dict(mu_scale=1.00, mass_scale=1.00, pd_scale=1.15, delay_ms=0.0,  obs_noise=0.00, cone='pyramidal')),
    ('pd_m15',       dict(mu_scale=1.00, mass_scale=1.00, pd_scale=0.85, delay_ms=0.0,  obs_noise=0.00, cone='pyramidal')),
    ('delay_10ms',   dict(mu_scale=1.00, mass_scale=1.00, pd_scale=1.00, delay_ms=10.0, obs_noise=0.00, cone='pyramidal')),
    ('delay_20ms',   dict(mu_scale=1.00, mass_scale=1.00, pd_scale=1.00, delay_ms=20.0, obs_noise=0.00, cone='pyramidal')),
    ('sensor_noise', dict(mu_scale=1.00, mass_scale=1.00, pd_scale=1.00, delay_ms=0.0,  obs_noise=0.01, cone='pyramidal')),
]

EXTRA_SCENARIOS = [
    ('elliptic',     dict(mu_scale=1.00, mass_scale=1.00, pd_scale=1.00, delay_ms=0.0,  obs_noise=0.00, push_v=0.00, cone='elliptic')),
    ('combined',     dict(mu_scale=0.80, mass_scale=1.05, pd_scale=0.90, delay_ms=10.0, obs_noise=0.01, push_v=0.20, cone='elliptic')),
]

ALL_SCENARIOS = DR_9_SCENARIOS + EXTRA_SCENARIOS


def _q2R(q: np.ndarray) -> np.ndarray:
    q = q / max(float(np.linalg.norm(q)), 1e-6)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], np.float32)


def run_scenario_cpu(web_dir: Path, sc: dict, *, seed: int = 42, sess=None) -> dict:
    """Run one deterministic CPU MuJoCo + FP32 ONNX perturbation scenario on ``web_dir``."""
    import onnxruntime as ort

    spec = json.loads((web_dir / 'policy_spec.json').read_text())
    m = mujoco.MjModel.from_xml_string((web_dir / 'scene.xml').read_text())
    mu_s = float(sc.get('mu_scale', 1.0))
    ms = float(sc.get('mass_scale', 1.0))
    ps = float(sc.get('pd_scale', 1.0))
    if mu_s != 1.0:
        m.geom_friction[:, 0] *= mu_s
    if sc.get('cone', 'pyramidal') == 'elliptic':
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    if ms != 1.0:
        m.body_mass[1:] *= ms
        m.body_inertia[1:] *= ms
        mujoco.mj_setConst(m, mujoco.MjData(m))
    if ps != 1.0:
        m.actuator_gainprm[:, 0] *= ps
        m.actuator_biasprm[:, 1:3] *= ps
    d = mujoco.MjData(m)

    if sess is None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(web_dir / 'policy.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])

    j = spec['joints']
    a_qadr = np.array(j['qpos_adr'], int)
    a_vadr = np.array(j['dof_adr'], int)
    root_q = [int(x) for x in j['root_qpos_adr']]
    root_v = [int(x) for x in j['root_dof_adr']]
    wheel = np.array(j['wheel'], bool)
    w_mask = (~wheel).astype(np.float32)
    kp = np.array(j['kp'], np.float64)
    kd = np.array(j['kd'], np.float64)
    kv = np.array(j['kv'], np.float64)
    kp_eff, kd_eff, kv_eff = kp * ps, kd * ps, kv * ps
    tau_max = np.array(j.get('effort_limit', [abs(m.actuator_forcerange[a, 1]) for a in range(m.nu)]), np.float64)
    w_max = np.array([np.inf if x is None else float(x) for x in j.get('velocity_limit', [None] * m.nu)], np.float64)
    act_scale = np.array(j['act_scale'], np.float64)
    ff_scale = float(spec.get('ff_scale', 1.0))
    pmsm_clip = bool(spec.get('pmsm_clip', j.get('pmsm_clip', True)))
    motor_knee = float(spec.get('motor_knee', j.get('motor_knee', MOTOR_KNEE)))
    k_m = 1.0 - motor_knee
    fin_w = np.isfinite(w_max) & (w_max > 0.0)
    inv_wmax = np.where(fin_w, 1.0 / np.where(fin_w, w_max, 1.0), 0.0)

    body_ids = np.array(spec['body_ids'], int)
    r_qpos = np.array(spec['ref_qpos'], np.float32)
    r_qvel = np.array(spec['ref_qvel'], np.float32)
    r_tau = np.array(spec['ref_tau_ff'], np.float32)
    r_body = np.array(spec['ref_body_pos'], np.float32)
    nu, L = int(spec['nu']), int(spec['frames'])
    decim, dt = int(spec['timing']['decimation']), float(spec['timing']['physics_dt'])
    H = int(spec.get('hist', 1))
    d_sub = max(0, int(round((float(sc.get('delay_ms', 0.0)) * 1e-3) / dt)))
    obs_sigma = float(sc.get('obs_noise', 0.0))
    rng = np.random.default_rng(seed)

    ginfo = spec['grips']
    gitems = ginfo['items']
    ng = len(gitems)
    r_rootR = [[_q2R(r_qpos[t, rq + 3:rq + 7]) for t in range(L)] for rq in root_q]

    d.qpos[:] = spec['qpos0']
    d.qvel[:] = spec['qvel0']
    d.ctrl[:] = 0.0
    mujoco.mj_forward(m, d)

    g_on = np.zeros(ng, bool)
    g_anc_body = np.zeros(ng, int)
    g_anc_local = np.zeros((ng, 3), np.float32)
    g_prev = np.zeros((ng, 3), np.float32)
    g_anc_prev = np.zeros((ng, 3), np.float32)

    def grip_pts():
        pts = np.zeros((ng, 3), np.float32)
        for i, gi in enumerate(gitems):
            b = int(gi['body'])
            pts[i] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array(gi['local'], np.float32)
        return pts

    def anchor_pts():
        anc = np.zeros((ng, 3), np.float32)
        for i, gi in enumerate(gitems):
            if gi['kind'] == 'tether':
                anc[i] = np.array(gi['anchor_world'], np.float32)
            else:
                ab = int(g_anc_body[i])
                anc[i] = d.xpos[ab] + d.xmat[ab].reshape(3, 3) @ g_anc_local[i]
        return anc

    def grip_latch(frame_idx: int):
        if not ng:
            return
        ff = min(frame_idx, L - 1)
        pts = grip_pts()
        is_new_arr = np.zeros(ng, bool)
        for i, gi in enumerate(gitems):
            act = bool(gi['active'][ff])
            ab = int(gi['anchor_bodies'][ff])
            if ab > 0 and 'ref_anc_local' in gi:
                tgt = d.xpos[ab].astype(np.float32) + d.xmat[ab].reshape(3, 3).astype(np.float32) @ np.array(gi['ref_anc_local'][ff], np.float32)
            else:
                tgt = np.array(gi['ref_pt'][ff], np.float32)
            near = float(np.linalg.norm(pts[i] - tgt)) < ginfo['capture_m']
            is_new = act and (not g_on[i]) and (near or gi['kind'] == 'tether')
            is_new_arr[i] = is_new
            if is_new:
                xb = d.xpos[ab].astype(np.float32)
                Rb = d.xmat[ab].reshape(3, 3).astype(np.float32)
                g_anc_body[i] = ab
                g_anc_local[i] = Rb.T @ (pts[i] - xb)
            g_on[i] = (g_on[i] or is_new) and act
        anc = anchor_pts()
        for i in range(ng):
            if is_new_arr[i] or not g_on[i]:
                g_prev[i] = pts[i]
                g_anc_prev[i] = anc[i]

        connects = ginfo.get('connects', [])
        if connects:
            for gi_c, ab_c, eq_id in connects:
                on_i = bool(g_on[gi_c]) and int(g_anc_body[gi_c]) == int(ab_c)
                d.eq_active[int(eq_id)] = 1 if on_i else 0
                if on_i:
                    m.eq_data[int(eq_id), 3:6] = g_anc_local[gi_c]

    def grip_forces(frame_idx: int):
        if not ng:
            return
        has_conn = bool(ginfo.get('connects'))
        ff = min(frame_idx, L - 1)
        pts, ancs = grip_pts(), anchor_pts()
        d.xfrc_applied[:] = 0.0
        for i, gi in enumerate(gitems):
            p, anc = pts[i], ancs[i]
            v_rel = ((p - g_prev[i]) - (anc - g_anc_prev[i])) / dt
            g_prev[i] = p
            g_anc_prev[i] = anc
            if not g_on[i] or (has_conn and gi['kind'] != 'tether'):
                continue
            dvec = anc - p
            if gi['kind'] == 'tether':
                dist = max(float(np.linalg.norm(dvec)), 1e-6)
                u = dvec / dist
                stretch = dist - float(gi['length'][ff])
                F = max(0.0, ginfo['k'] * stretch - ginfo['c'] * float(np.dot(v_rel, u))) * u
            else:
                F = ginfo['k'] * dvec - ginfo['c'] * v_rel
            fmax_i = float(gi.get('fmax', ginfo['fmax']))
            fn = float(np.linalg.norm(F))
            if fn > fmax_i:
                F = F * (fmax_i / fn)
            b = int(gi['body'])
            d.xfrc_applied[b, :3] += F
            d.xfrc_applied[b, 3:] += np.cross(p - d.xipos[b], F)
            if gi['kind'] != 'tether' and g_anc_body[i] > 0:
                ab = int(g_anc_body[i])
                Fo = -F
                d.xfrc_applied[ab, :3] += Fo
                d.xfrc_applied[ab, 3:] += np.cross(anc - d.xipos[ab], Fo)

    def base_ctrl(f0_i: int) -> np.ndarray:
        f1_i = min(f0_i + 1, L - 1)
        t_ff = ff_scale * r_tau[f0_i].astype(np.float64)
        p_t = r_qpos[f1_i, a_qadr].astype(np.float64) + (t_ff + kd * r_qvel[f1_i, a_vadr].astype(np.float64)) / np.maximum(kp, 1e-6)
        v_t = r_qvel[f1_i, a_vadr].astype(np.float64) + t_ff / np.maximum(kv, 1e-6)
        return np.where(wheel, v_t, p_t)

    grip_latch(0)
    a_prev = np.zeros(nu, np.float32)
    u_ring = np.tile(base_ctrl(0)[None, :], (d_sub + 1, 1))
    obs_hist = None
    pos_errs, taus, qds = [], [], []
    failed_at = -1

    push_v = float(sc.get('push_v', 0.0))
    push_frame = max(1, (L - 1) // 2)
    for f in range(L - 1):
        if push_v != 0.0 and f == push_frame:
            d.qvel[root_v[0] + 1] += push_v
        f1, f4 = min(f + 1, L - 1), min(f + 4, L - 1)
        parts, Rt0 = [], None
        for k, (rq, rv) in enumerate(zip(root_q, root_v)):
            p = d.qpos[rq:rq + 3].astype(np.float32)
            R = _q2R(d.qpos[rq + 3:rq + 7])
            Rt = R.T
            if k == 0:
                Rt0 = Rt
            v_w, w_b = d.qvel[rv:rv + 3].astype(np.float32), d.qvel[rv + 3:rv + 6].astype(np.float32)
            for ff in (f1, f4):
                parts.append(Rt @ (r_qpos[ff, rq:rq + 3] - p))
                parts.append((Rt @ r_rootR[k][ff])[:, :2].reshape(-1))
            parts.extend([np.array([p[2]], np.float32), R[2, :], Rt @ v_w, w_b, Rt @ r_qvel[f1, rv:rv + 3], r_qvel[f1, rv + 3:rv + 6]])
        q, qd = d.qpos[a_qadr].astype(np.float32), d.qvel[a_vadr].astype(np.float32)
        parts.extend([w_mask * (q - r_qpos[f, a_qadr]), w_mask * (r_qpos[f1, a_qadr] - q),
                      w_mask * (r_qpos[f4, a_qadr] - q), 0.1 * qd, 0.1 * r_qvel[f1, a_vadr], a_prev])
        parts.append(((r_body[f1] - d.xpos[body_ids].astype(np.float32)) @ Rt0.T).reshape(-1))
        ph = float(f) / max(L - 1, 1)
        parts.append(np.array([ph, math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)], np.float32))
        if ng:
            parts.append(g_on.astype(np.float32))
            parts.append(np.array([float(gi['active'][f1]) for gi in gitems], np.float32))
        ob = np.concatenate(parts).astype(np.float32)
        if obs_sigma > 0.0:
            ob = ob + rng.normal(0.0, obs_sigma, ob.shape).astype(np.float32)
        ob = np.clip(np.nan_to_num(ob), -100.0, 100.0)
        if H > 1:
            obs_hist = np.repeat(ob[None], H, axis=0) if obs_hist is None else np.concatenate((obs_hist[1:], ob[None]), axis=0)
            obs_in = obs_hist.reshape(1, -1)
        else:
            obs_in = ob[None, :]
        a = np.clip(sess.run(['action'], {'obs': obs_in})[0][0], -4.0, 4.0)

        u_cmd = base_ctrl(f) + act_scale * a.astype(np.float64)
        for _ in range(decim):
            if d_sub > 0:
                u_ring[1:] = u_ring[:-1]
                u_ring[0] = u_cmd
                u_exec = u_ring[d_sub]
            else:
                u_exec = u_cmd
            q_now = d.qpos[a_qadr].copy()
            qd_now = d.qvel[a_vadr].copy()
            if pmsm_clip:
                w_r = qd_now * inv_wmax
                t_lo = tau_max * np.clip((-1.0 - w_r) / k_m, -1.0, 1.0)
                t_hi = tau_max * np.clip((1.0 - w_r) / k_m, -1.0, 1.0)
                p_lo = q_now + (t_lo + kd_eff * qd_now) / np.maximum(kp_eff, 1e-6)
                p_hi = q_now + (t_hi + kd_eff * qd_now) / np.maximum(kp_eff, 1e-6)
                v_lo = qd_now + t_lo / np.maximum(kv_eff, 1e-6)
                v_hi = qd_now + t_hi / np.maximum(kv_eff, 1e-6)
                u_lo = np.where(wheel, v_lo, p_lo)
                u_hi = np.where(wheel, v_hi, p_hi)
                d.ctrl[:] = np.clip(u_exec, u_lo, u_hi)
            else:
                d.ctrl[:] = u_exec
            if ng:
                grip_latch(f)
                grip_forces(f)
            qds.append(qd_now)
            mujoco.mj_step(m, d)
            if ng:
                mujoco.mj_kinematics(m, d)
            taus.append(d.actuator_force.copy())
        if not ng:
            mujoco.mj_kinematics(m, d)
        a_prev = a
        grip_latch(f + 1)

        pe = max(float(np.linalg.norm(d.qpos[rq:rq + 3] - r_qpos[f + 1, rq:rq + 3])) for rq in root_q)
        oe = max(float(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(r_rootR[k][f + 1].T @ _q2R(d.qpos[rq + 3:rq + 7]))) - 1.0)))))
                 for k, rq in enumerate(root_q))
        bd = np.linalg.norm(d.xpos[body_ids] - r_body[f + 1], axis=-1)
        pos_errs.append(pe)
        T_cfg = spec['termination']
        if (not np.isfinite(pe)) or pe > T_cfg['pos_m'] or oe > T_cfg['ori_rad'] or float(np.max(bd)) > T_cfg['body_m']:
            failed_at = f + 1
            break

    tau_a, qd_a = np.asarray(taus, np.float64), np.asarray(qds, np.float64)
    u = tau_a / np.maximum(tau_max, 1e-6)
    w = qd_a * inv_wmax
    pmsm_max = float(np.abs(k_m * u + w).max()) if u.size else 0.0
    steps = len(pos_errs)
    tracked_full = failed_at < 0 and steps >= L - 1
    return dict(
        passed=bool(tracked_full),
        completion_pct=round(100.0 * steps / max(L - 1, 1), 1),
        mean_pos_err_m=round(float(np.mean(pos_errs)), 4) if pos_errs else 9.99,
        max_pmsm_ratio=round(pmsm_max, 4),
    )


def eval_task_dr(task: str, *, mimic_dir: Path = CACHE_DIR, seed: int = 42) -> tuple[str, dict]:
    import onnxruntime as ort
    web_dir = mimic_dir / task / 'web_mimic'
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(web_dir / 'policy.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])
    sc_bools, sc_details = {}, {}
    for sname, sc in ALL_SCENARIOS:
        res = run_scenario_cpu(web_dir, sc, seed=seed, sess=sess)
        sc_bools[sname] = bool(res['passed'])
        sc_details[sname] = res
    dr9_names = [k for k, _ in DR_9_SCENARIOS]
    passed_9 = sum(int(sc_bools[k]) for k in dr9_names)
    return task, dict(
        passed=passed_9,
        total=len(dr9_names),
        pct=round(100.0 * passed_9 / len(dr9_names), 1),
        elliptic=sc_bools['elliptic'],
        combined=sc_bools['combined'],
        scenarios={k: sc_bools[k] for k in dr9_names},
        extra_scenarios={'elliptic': sc_bools['elliptic'], 'combined': sc_bools['combined']},
        details=sc_details,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description='9-axis + elliptic + combined CPU FP32 ONNX DR stress eval for AnyTask')
    ap.add_argument('tasks', nargs='*', help='Task names (default: all exported tasks)')
    ap.add_argument('--mimic-dir', type=Path, default=CACHE_DIR)
    ap.add_argument('--out', type=Path, default=BENCH_OUT)
    ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 8))
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args(argv)

    if args.tasks:
        todo = [t for t in args.tasks if (args.mimic_dir / t / 'web_mimic' / 'policy.onnx').is_file()]
    else:
        todo = [t for t in TASKS if (args.mimic_dir / t / 'web_mimic' / 'policy.onnx').is_file()]
    if not todo:
        raise SystemExit(f'No exported AnyTask web_mimic policies found under {args.mimic_dir}')

    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(todo))) as ex:
        futs = [ex.submit(eval_task_dr, t, mimic_dir=args.mimic_dir, seed=args.seed) for t in todo]
        for fut in concurrent.futures.as_completed(futs):
            t, res = fut.result()
            results[t] = res
            print(f"{t:11s}: DR9 {res['passed']}/{res['total']} ({res['pct']:5.1f}%) | "
                  f"elliptic={'PASS' if res['elliptic'] else 'FAIL'} | combined={'PASS' if res['combined'] else 'FAIL'}", flush=True)

    ordered = {t: results[t] for t in TASKS if t in results}
    n_t = len(ordered)
    tot_9 = sum(v['passed'] for v in ordered.values())
    max_9 = sum(v['total'] for v in ordered.values())
    tot_el = sum(int(v['elliptic']) for v in ordered.values())
    tot_cb = sum(int(v['combined']) for v in ordered.values())
    print(f"\n=== AnyTask DR Summary ({n_t} tasks): DR9 {tot_9}/{max_9} ({100.0*tot_9/max(max_9,1):.1f}%) | "
          f"elliptic {tot_el}/{n_t} | combined {tot_cb}/{n_t} ===")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(ordered, indent=2) + '\n')
    print('wrote', args.out)


if __name__ == '__main__':
    main()
