"""Evaluate closed-loop Sim-to-Real perturbation robustness across all 8 FP32 CPU ONNX policies."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np
import onnxruntime as ort

from anyto.math import MOTOR_KNEE
from anyflip.mimic.mdp.sensing import SensingCfg
from anyflip.mimic.scripts.eval import clip_metrics, pmsm_audit, quat_to_mat, self_collision_audit
from anyflip.mimic.scripts.export_web import _pmsm_clip_ctrl_np
from anyflip.mimic.task import describe

ROBOTS = ['l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1']

SCENARIOS = [
    ('nominal',      dict(mu=1.0, mass_scale=1.00, pd_scale=1.00, noise=False, delay_substeps=0, push_v=0.00, cone='pyramidal')),
    ('elliptic',     dict(mu=1.0, mass_scale=1.00, pd_scale=1.00, noise=False, delay_substeps=0, push_v=0.00, cone='elliptic')),
    ('fric_05',      dict(mu=0.5, mass_scale=1.00, pd_scale=1.00, noise=False, delay_substeps=0, push_v=0.00, cone='pyramidal')),
    ('fric_14',      dict(mu=1.4, mass_scale=1.00, pd_scale=1.00, noise=False, delay_substeps=0, push_v=0.00, cone='pyramidal')),
    ('mass_p10',     dict(mu=1.0, mass_scale=1.10, pd_scale=1.00, noise=False, delay_substeps=0, push_v=0.00, cone='pyramidal')),
    ('mass_m10',     dict(mu=1.0, mass_scale=0.90, pd_scale=1.00, noise=False, delay_substeps=0, push_v=0.00, cone='pyramidal')),
    ('pd_p15',       dict(mu=1.0, mass_scale=1.00, pd_scale=1.15, noise=False, delay_substeps=0, push_v=0.00, cone='pyramidal')),
    ('pd_m15',       dict(mu=1.0, mass_scale=1.00, pd_scale=0.85, noise=False, delay_substeps=0, push_v=0.00, cone='pyramidal')),
    ('sensor_noise', dict(mu=1.0, mass_scale=1.00, pd_scale=1.00, noise=True,  delay_substeps=0, push_v=0.00, cone='pyramidal')),
    ('push_025',     dict(mu=1.0, mass_scale=1.00, pd_scale=1.00, noise=False, delay_substeps=0, push_v=0.25, cone='pyramidal')),
    ('delay_5ms',    dict(mu=1.0, mass_scale=1.00, pd_scale=1.00, noise=False, delay_substeps=1, push_v=0.00, cone='pyramidal')),
    ('delay_10ms',   dict(mu=1.0, mass_scale=1.00, pd_scale=1.00, noise=False, delay_substeps=2, push_v=0.00, cone='pyramidal')),
    ('delay_15ms',   dict(mu=1.0, mass_scale=1.00, pd_scale=1.00, noise=False, delay_substeps=3, push_v=0.00, cone='pyramidal')),
    ('delay_20ms',   dict(mu=1.0, mass_scale=1.00, pd_scale=1.00, noise=False, delay_substeps=4, push_v=0.00, cone='pyramidal')),
    ('delay_25ms',   dict(mu=1.0, mass_scale=1.00, pd_scale=1.00, noise=False, delay_substeps=5, push_v=0.00, cone='pyramidal')),
    ('combined',     dict(mu=0.8, mass_scale=1.05, pd_scale=0.90, noise=True,  delay_substeps=2, push_v=0.20, cone='elliptic')),
]


def _so3_exp(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]], dtype=np.float64)
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * (K @ K)
    return np.eye(3) + (np.sin(th) / th) * K + ((1.0 - np.cos(th)) / (th * th)) * (K @ K)


def _eval_robot(robot: str, mimic_root: Path) -> tuple[str, dict]:
    wdir = mimic_root / robot / 'web'
    spec = json.loads((wdir / 'policy_spec.json').read_text())

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(wdir / 'policy.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])

    jn = list(spec['joints']['names'])
    J = len(jn)
    qadr = np.array(spec['joints']['qpos_adr'], dtype=int)
    dadr = np.array(spec['joints']['dof_adr'], dtype=int)
    aidx = np.array(spec['joints']['actuator'], dtype=int)
    rq = int(spec['joints']['root_qpos_adr'])
    rd = int(spec['joints']['root_dof_adr'])
    vel_names = set(spec['joints']['velocity_joints'])
    vel = np.array([n in vel_names for n in jn], dtype=bool)
    legs = [i for i in range(J) if not vel[i]]
    q0 = np.array(spec['action']['default_q'], dtype=np.float64)
    alpha = np.array(spec['action']['action_scale'], dtype=np.float64)
    vlim = np.array([np.inf if x is None else float(x) for x in spec['action']['velocity_limit']], dtype=np.float64)
    tau_max = np.array(spec['action']['effort_limit'], dtype=np.float64)
    kp_base = np.array(spec['action']['kp'], dtype=np.float64)
    kd_base = np.array(spec['action']['kd'], dtype=np.float64)
    pmsm_clip = bool(spec['action'].get('pmsm_clip', False))
    motor_knee = float(spec['action'].get('motor_knee', MOTOR_KNEE))
    k_m = 1.0 - motor_knee
    if 'joint_velocity_limit' in spec['action']:
        w_max = np.array([np.inf if x is None else float(x) for x in spec['action']['joint_velocity_limit']], dtype=np.float64)
    else:
        rdesc = describe(robot)
        w_max = np.array([float(rdesc.velocity_limit[n]) for n in jn], dtype=np.float64)
    fin_w = np.isfinite(w_max) & (w_max > 0.0)
    inv_wmax = np.where(fin_w, 1.0 / np.where(fin_w, w_max, 1.0), 0.0)
    sens = SensingCfg()
    H = int(spec['history']['length'])
    G = int(spec['goal']['dim'])
    decim = int(spec['timing']['decimation'])
    term_h = float(spec['termination']['height_m'])
    term_t = float(spec['termination']['tilt'])
    term_o = float(spec['termination']['ori_rad'])
    row_size = int(spec['reference']['row_size'])

    clips = sorted(spec['reference']['clips'].keys())
    refs = {}
    for cid in clips:
        L = int(spec['reference']['clips'][cid]['frames'])
        raw = np.fromfile(wdir / 'reference' / f'{cid}.bin', dtype='<f4').reshape(L, row_size)
        o = 0
        goal = raw[:, o:o + G]; o += G
        rp = raw[:, o:o + 3].astype(np.float64); o += 3
        rquat = raw[:, o:o + 4].astype(np.float64); o += 4
        rquat /= np.maximum(np.linalg.norm(rquat, axis=1, keepdims=True), 1e-12)
        rv = raw[:, o:o + 3].astype(np.float64); o += 3
        rw = raw[:, o:o + 3].astype(np.float64); o += 3
        rq_ = raw[:, o:o + J].astype(np.float64); o += J
        rqd = raw[:, o:o + J].astype(np.float64); o += J
        rR = quat_to_mat(rquat)
        refs[cid] = (L, goal, rp, rquat, rR, rv, rw, rq_, rqd)

    m_base = mujoco.MjModel.from_binary_path(str(wdir / 'scene.mjb'))
    q_lo = np.array([m_base.jnt_range[m_base.jnt_qposadr.tolist().index(a)][0]
                     if m_base.jnt_limited[m_base.jnt_qposadr.tolist().index(a)] else -1e6 for a in qadr])
    q_hi = np.array([m_base.jnt_range[m_base.jnt_qposadr.tolist().index(a)][1]
                     if m_base.jnt_limited[m_base.jnt_qposadr.tolist().index(a)] else 1e6 for a in qadr])

    h_stand = float(spec.get('init_height_m', np.median([refs[c][2][0, 2] for c in clips])))
    out_robot = {'n_clips': len(clips), 'h_stand_m': round(h_stand, 4), 'scenarios': {}}

    for sname, sc in SCENARIOS:
        m = mujoco.MjModel.from_binary_path(str(wdir / 'scene.mjb'))
        m.geom_friction[:, 0] = float(sc['mu'])
        if sc['cone'] == 'elliptic':
            m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        if sc['mass_scale'] != 1.0:
            m.body_mass[1:] *= float(sc['mass_scale'])
            m.body_inertia[1:] *= float(sc['mass_scale'])
            mujoco.mj_setConst(m, mujoco.MjData(m))
        if sc['pd_scale'] != 1.0:
            ps = float(sc['pd_scale'])
            m.actuator_gainprm[aidx, 0] *= ps
            m.actuator_biasprm[aidx, 1:3] *= ps
        else:
            ps = 1.0
        kp_eff, kd_eff = kp_base * ps, kd_base * ps
        d = mujoco.MjData(m)
        rng = np.random.default_rng(42)
        d_sub = int(sc['delay_substeps'])

        n_full, n_strict = 0, 0
        z_maxs, ori_ends, max_pmsm_envs, max_tau_ratios, max_self_pens = [], [], [], [], []
        worst_sc_pair, n_sc_over5 = '', 0
        audit_sc = sname in ('nominal', 'elliptic', 'combined')

        for cid in clips:
            L, goal, rp, rquat, rR, rv, rw, rq_, rqd = refs[cid]
            mujoco.mj_resetData(m, d)
            d.qpos[rq:rq + 3] = rp[0]
            d.qpos[rq + 3:rq + 7] = rquat[0]
            d.qvel[rd:rd + 3] = rv[0]
            d.qvel[rd + 3:rd + 6] = rR[0].T @ rw[0]
            q_init = np.clip(rq_[0], q_lo, q_hi)
            q_init[vel] = 0.0
            d.qpos[qadr] = q_init
            d.qvel[dadr] = rqd[0]
            d.ctrl[:] = 0.0
            for i in range(J):
                if not vel[i]:
                    d.ctrl[aidx[i]] = q_init[i]
            mujoco.mj_forward(m, d)

            a_prev = np.zeros(J)
            act_ring = np.zeros((d_sub + 1, J), dtype=np.float64)
            dq0 = rng.uniform(-0.01, 0.01, J) * (~vel) if sc['noise'] else np.zeros(J)
            hist = None
            ps_l, quats_l, qs_l, qds_l, taus_l, qpos_l = [], [], [], [], [], []
            fail = -1
            push_f1, push_f2 = int(0.30 * L), int(0.65 * L)
            f = 0

            while True:
                p = d.qpos[rq:rq + 3].copy()
                quat = d.qpos[rq + 3:rq + 7].copy()
                R = quat_to_mat(quat)
                w_body = d.qvel[rd + 3:rd + 6].copy()
                q = d.qpos[qadr].copy()
                q[vel] = 0.0
                qd = d.qvel[dadr].copy()

                rel = R.T @ rR[f]
                rel6 = rel[:, :2].reshape(6)
                if sc['noise']:
                    q_obs = q - dq0 + rng.uniform(-sens.noise_joint_pos, sens.noise_joint_pos, J) * (~vel)
                    qd_obs = qd + rng.uniform(-sens.noise_joint_vel, sens.noise_joint_vel, J)
                    w_obs = w_body + rng.uniform(-sens.noise_ang_vel, sens.noise_ang_vel, 3)
                    g_obs = -R[2, :] + rng.uniform(-sens.noise_gravity, sens.noise_gravity, 3)
                    rel6 = rel6 + rng.uniform(-sens.noise_ref_ori, sens.noise_ref_ori, 6)
                else:
                    q_obs, qd_obs, w_obs, g_obs = q, qd, w_body, -R[2, :]
                ob = np.concatenate((q_obs - q0, qd_obs, w_obs, g_obs, a_prev, rel6)).astype(np.float32)
                hist = np.repeat(ob[None], H, 0) if hist is None else np.concatenate((hist[1:], ob[None]), 0)

                act = sess.run(['action'], {'obs_hist': hist[None], 'goal': goal[f][None]})[0][0].astype(np.float64)
                ps_l.append(p); quats_l.append(quat); qs_l.append(q)
                if audit_sc:
                    qpos_l.append(d.qpos.copy())

                if sc['push_v'] != 0.0:
                    if f == push_f1:
                        d.qvel[rd + 0] += float(sc['push_v'])
                    elif f == push_f2:
                        d.qvel[rd + 1] += 0.8 * float(sc['push_v'])

                for _ in range(decim):
                    if d_sub > 0:
                        act_ring[1:] = act_ring[:-1]
                        act_ring[0] = act
                        act_exec = act_ring[d_sub]
                    else:
                        act_exec = act
                    u_des = np.where(vel, np.clip(alpha * act_exec, -vlim, vlim), q0 + dq0 + alpha * act_exec)
                    q_now = d.qpos[qadr].copy()
                    qd_now = d.qvel[dadr].copy()
                    if pmsm_clip:
                        d.ctrl[aidx] = _pmsm_clip_ctrl_np(u_des, q_now, qd_now, kp_eff, kd_eff, vel, tau_max, w_max, motor_knee)
                    else:
                        d.ctrl[aidx] = u_des
                    qds_l.append(qd_now)
                    mujoco.mj_step(m, d)
                    taus_l.append(d.actuator_force[aidx].copy())

                f1 = f + 1
                p1 = d.qpos[rq:rq + 3]
                R1 = quat_to_mat(d.qpos[rq + 3:rq + 7])
                e_z = abs(rp[f1, 2] - p1[2])
                e_t = abs(rR[f1, 2, 2] - R1[2, 2])
                term = (e_z > term_h) or (e_t > term_t)
                if term_o > 0:
                    c_ = np.clip((np.trace(rR[f1].T @ R1) - 1.0) / 2.0, -1.0 + 1e-6, 1.0 - 1e-6)
                    term = term or (np.arccos(c_) > term_o)
                a_prev = act
                f = f1
                if term:
                    fail = f
                if term or f >= L - 1:
                    break

            T = len(ps_l)
            mt = clip_metrics(np.array(ps_l), np.array(quats_l), np.array(qs_l),
                              rp[:T], rR[:T], rq_[:T], legs, L, fail < 0, init_height=h_stand)
            pmsm = pmsm_audit(np.array(taus_l), np.array(qds_l), tau_max, w_max, knee=motor_knee)
            n_full += int(mt['full'])
            n_strict += int(mt['task_success'])
            z_maxs.append(mt['z_max'])
            ori_ends.append(mt['ori_end'])
            max_pmsm_envs.append(pmsm['max_pmsm_env'])
            max_tau_ratios.append(pmsm['max_tau_ratio'])
            if audit_sc and qpos_l:
                sc_r = self_collision_audit(m, np.array(qpos_l), stride=1)
                pen_mm = sc_r['max_self_pen_mm']
                if pen_mm > (max(max_self_pens) if max_self_pens else 0.0):
                    worst_sc_pair = f"{cid}:{sc_r['worst_pair']}"
                if pen_mm > 5.0:
                    n_sc_over5 += 1
                max_self_pens.append(pen_mm)

        entry = dict(
            completed=n_full, strict=n_strict, n=len(clips),
            pct_completed=round(100.0 * n_full / len(clips), 1),
            pct_strict=round(100.0 * n_strict / len(clips), 1),
            z_med_cm=round(float(np.median(z_maxs)) * 100.0, 2),
            ori_end_med_deg=round(float(np.median(ori_ends)), 2),
            pmsm_env_max=round(float(np.max(max_pmsm_envs)), 4) if max_pmsm_envs else 0.0,
            pmsm_env_med=round(float(np.median(max_pmsm_envs)), 4) if max_pmsm_envs else 0.0,
            tau_ratio_max=round(float(np.max(max_tau_ratios)), 4) if max_tau_ratios else 0.0,
        )
        if max_self_pens:
            entry['self_pen_max_mm'] = round(float(np.max(max_self_pens)), 3)
            entry['self_pen_med_mm'] = round(float(np.median(max_self_pens)), 3)
            entry['self_pen_over_5mm_clips'] = int(n_sc_over5)
            entry['self_pen_worst'] = worst_sc_pair
        out_robot['scenarios'][sname] = entry
    return robot, out_robot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mimic-root', type=Path, default=ROOT / 'outputs/anyflip/mimic')
    ap.add_argument('--out', type=Path, default=ROOT / 'paper/figures/robustness_stats.json')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    results = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_eval_robot, r, args.mimic_root) for r in ROBOTS]
        for fut in concurrent.futures.as_completed(futs):
            r, res = fut.result()
            results[r] = res
            s = res['scenarios']
            print(f"{r:8s} ({res['n_clips']:3d}): "
                  + " | ".join(f"{k}={s[k]['strict']}/{s[k]['n']}({s[k]['completed']})" for k, _ in SCENARIOS))

    totals = {}
    for k, _ in SCENARIOS:
        n_tot = sum(results[r]['n_clips'] for r in ROBOTS)
        c_tot = sum(results[r]['scenarios'][k]['completed'] for r in ROBOTS)
        s_tot = sum(results[r]['scenarios'][k]['strict'] for r in ROBOTS)
        totals[k] = dict(completed=c_tot, strict=s_tot, n=n_tot,
                         pct_completed=round(100.0 * c_tot / n_tot, 1),
                         pct_strict=round(100.0 * s_tot / n_tot, 1),
                         pmsm_env_max=round(max(results[r]['scenarios'][k]['pmsm_env_max'] for r in ROBOTS), 4))
    print("\n=== AGGREGATE ACROSS ALL CLIPS (STRICT / COMPLETED) ===")
    for k, v in totals.items():
        print(f"  {k:14s}: strict {v['strict']:3d}/{v['n']} ({v['pct_strict']:5.1f}%) | completed {v['completed']:3d}/{v['n']} ({v['pct_completed']:5.1f}%) | pmsm_max={v['pmsm_env_max']:.3f}")

    payload = {'robots': {r: results[r] for r in ROBOTS}, 'totals': totals}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print('wrote', args.out)


if __name__ == '__main__':
    main()
