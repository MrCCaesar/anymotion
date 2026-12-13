"""Verify Stage-1 TO physics consistency by rolling out flight open-loop in MuJoCo (CPU-only, .venv).

Usage: .venv/bin/python -m to.verify DIR --robot l2w
"""
import argparse
import json
import re
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from anyflip import ROOT, load_robot, load_spec

DEFAULT_SIM = dict(friction=[0.8, 0.005, 0.0001], condim=6, solref=[0.01, 1])


def _joint_adrs(model, packet):
    names = [str(n) for n in packet['joint_names']]
    return ([model.jnt_qposadr[model.joint(n).id] for n in names],
            [model.jnt_dofadr[model.joint(n).id] for n in names])


def _cont_quat(q_seq):
    q = q_seq.copy()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] *= -1
    return q


def load_model(adapter):
    spec = load_spec(adapter)
    ms = mujoco.MjSpec.from_file(str(ROOT / spec['mjcf']))
    if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in ms.joints):
        ms.body(spec['base_link']).add_freejoint()
    sim = {**DEFAULT_SIM, **spec.get('sim', {})}
    ms.worldbody.add_geom(name='floor', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, .1],
                          friction=sim['friction'], condim=sim['condim'], solref=sim['solref'])
    model = ms.compile()
    arm_spec = list(reversed(list(spec.get('armature', {}).items())))
    for nm in spec['joints']:
        model.dof_armature[model.jnt_dofadr[model.joint(nm).id]] = next((float(v) for p, v in arm_spec if re.fullmatch(p, nm)), 0.0)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION      # apply joint torques directly via qfrc_applied
    return model


def flight_replay(model, packet, fb=1.0):
    """Return touchdown attitude and position deviations relative to reference."""
    data = mujoco.MjData(model)
    qadr, vadr = _joint_adrs(model, packet)
    kp, kd, lim = packet['kp'], packet['kd'], packet['tau_max']
    t0, t1, t = float(packet['takeoff_t']), float(packet['touchdown_t']), packet['time_s']
    interp = lambda key, ts: np.array([np.interp(ts, t, packet[key][:, j]) for j in range(packet[key].shape[1])])
    qv, vv = packet['takeoff_q'], packet['takeoff_v']
    data.qpos[:3], data.qpos[3:7] = qv[:3], qv[[6, 3, 4, 5]]
    data.qpos[qadr], data.qvel[vadr] = qv[packet['joint_qidx']], vv[packet['joint_vidx']]
    data.qvel[:6] = vv[:6]
    mujoco.mj_forward(model, data)
    dt, ts = model.opt.timestep, t0
    while ts < t1 - 1e-12:
        F = interp('joint_torque_ff', ts) + fb * (kp * (interp('joint_position', ts) - data.qpos[qadr])
                                                  + kd * (interp('joint_velocity', ts) - data.qvel[vadr]))
        data.qfrc_applied[vadr] = np.clip(F, -lim, lim)
        mujoco.mj_step(model, data)
        ts += dt
    q_seq = _cont_quat(packet['root_quaternion_wxyz'])
    quat_ref = np.array([np.interp(t1, t, q_seq[:, j]) for j in range(4)])
    quat_ref /= np.linalg.norm(quat_ref)
    rot = (Rot.from_quat(data.qpos[3:7][[1, 2, 3, 0]]) * Rot.from_quat(quat_ref[[1, 2, 3, 0]]).inv()).magnitude()
    pos_ref = interp('root_position', t1)
    return dict(rot_err_deg=float(np.degrees(rot)), pos_err_m=float(np.linalg.norm(data.qpos[:3] - pos_ref)),
                z_sim=float(data.qpos[2]), z_ref=float(pos_ref[2]), flight_s=t1 - t0)


def flight_inverse(model, packet):
    """Evaluate 250 Hz free-flight inverse-dynamics residuals and torque limits under MJCF dynamics."""
    data, saved_flags = mujoco.MjData(model), int(model.opt.disableflags)
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    try:
        qadr, vadr = _joint_adrs(model, packet)
        t = packet['time_s']
        k = np.where((t > packet['takeoff_t'] + 1e-9) & (t < packet['touchdown_t'] - 1e-9))[0]
        qs = np.zeros((len(t), model.nq))
        qs[:, :3], qs[:, 3:7], qs[:, qadr] = packet['root_position'], _cont_quat(packet['root_quaternion_wxyz']), packet['joint_position']
        dt = np.diff(t)
        vel = np.zeros((len(t) - 1, model.nv))
        for i in range(len(t) - 1):
            mujoco.mj_differentiatePos(model, vel[i], dt[i], qs[i], qs[i + 1])
        mg, base, tau = float(sum(model.body_mass)) * 9.81, 0.0, 0.0
        for i in k[1:-1]:
            data.qpos[:], data.qvel[:] = qs[i], 0.5 * (vel[i - 1] + vel[i])
            data.qacc[:] = (vel[i] - vel[i - 1]) / (0.5 * (dt[i - 1] + dt[i]))
            mujoco.mj_inverse(model, data)
            base = max(base, float(np.abs(data.qfrc_inverse[:6]).max()) / mg)
            tau = max(tau, float((np.abs(data.qfrc_inverse[vadr]) / packet['tau_max']).max()))
        return dict(id_base_resid=base, id_tau_ratio=tau)
    finally:
        model.opt.disableflags = saved_flags


def motion_quality(robot, mj_model, packet):
    """Automated motion-quality audit: stance slip, height error, push/land writhing, ringing, and self-penetration."""
    t, con, ph = packet['time_s'], packet['contact'], packet['phase']
    q_j, qd_j, ddq = packet['joint_position'], packet['joint_velocity'], packet['gen_acc'][:, robot.iv]
    w_base = packet['root_ang_vel_world']
    wn, fin = np.linalg.norm(w_base, axis=1), np.isfinite(robot.qlo)
    whl, fn_kin = ~fin, robot.symbolic()['kin']
    cv_vals, z_max = [], 0.0
    act_idx = np.flatnonzero(con.any(axis=1))
    if len(act_idx):
        n_a = len(act_idx)
        Qa, Va = np.zeros((n_a, robot.nq)), np.zeros((n_a, robot.nv))
        Qa[:, :3] = packet['root_position'][act_idx]
        Qa[:, 3:7] = packet['root_quaternion_wxyz'][act_idx][:, [1, 2, 3, 0]]
        Qa[:, robot.iq] = q_j[act_idx]
        Va[:, :3] = packet['root_lin_vel_world'][act_idx]
        Va[:, 3:6] = Rot.from_quat(Qa[:, 3:7]).inv().apply(w_base[act_idx])
        Va[:, robot.iv] = qd_j[act_idx]
        Z_all, CV_all = (np.asarray(x) for x in fn_kin.map(n_a)(Qa.T, Va.T))
        for k, i in enumerate(act_idx):
            for e in range(len(robot.ee)):
                if con[i, e]:
                    cv_vals.append(float(np.linalg.norm(CV_all[robot.cslice[e], k][:3])))
                    z_max = max(z_max, float(np.abs(Z_all[robot.fslice[e], k]).max()))
    cv_max, cv_p95 = (max(cv_vals), float(np.percentile(cv_vals, 95))) if cv_vals else (0.0, 0.0)

    if 'takeoff_t' in packet:
        mp, ml = t <= 0.55 * float(packet['takeoff_t']), t >= float(packet['touchdown_t']) + 0.15
        m_st_p, m_st_l = ph == 0, ph == ph[-1]
        early_push_w = float(np.degrees(np.sum(wn[mp][:-1] * np.diff(t[mp])))) if mp.sum() > 2 else 0.0
        post_land_w = float(np.degrees(np.sum(wn[ml][:-1] * np.diff(t[ml])))) if ml.sum() > 2 else 0.0
    else:
        early_push_w, post_land_w = 0.0, 0.0
        m_st_p = m_st_l = np.ones(len(t), dtype=bool)

    ddq_push_rms = float(np.sqrt(np.mean(ddq[m_st_p][:, fin] ** 2))) if (m_st_p.any() and fin.any()) else 0.0
    ddq_land_rms = float(np.sqrt(np.mean(ddq[m_st_l][:, fin] ** 2))) if (m_st_l.any() and fin.any()) else 0.0
    flips = lambda arr, thr: int(np.sum((arr[:-1] * arr[1:] < 0) & (np.abs(arr[:-1] - arr[1:]) > thr), axis=0).max()) if len(arr) >= 2 and arr.shape[1] else 0
    ddq_flips_max = max(flips(ddq[m_st_p][:, fin], 15.0), flips(ddq[m_st_l][:, fin], 15.0))
    if whl.any():
        w_st = qd_j[m_st_p | m_st_l][:, whl]
        wheel_dq_max, wheel_flips_max = float(np.max(np.abs(w_st))), flips(w_st, 2.0)
    else:
        wheel_dq_max, wheel_flips_max = 0.0, 0

    md, (qadr, _) = mujoco.MjData(mj_model), _joint_adrs(mj_model, packet)
    self_pen_mm = 0.0
    for i in range(len(t)):
        md.qpos[:3], md.qpos[3:7], md.qpos[qadr] = packet['root_position'][i], packet['root_quaternion_wxyz'][i], q_j[i]
        mujoco.mj_forward(mj_model, md)
        for c in range(md.ncon):
            dist = md.contact[c].dist
            b1, b2 = mj_model.geom_bodyid[md.contact[c].geom1], mj_model.geom_bodyid[md.contact[c].geom2]
            if dist < 0 and b1 > 0 and b2 > 0:
                if not (mj_model.body(b1).name.endswith('_point_contact') or mj_model.body(b2).name.endswith('_point_contact')):
                    self_pen_mm = max(self_pen_mm, float(-dist * 1000.0))

    z_mm = z_max * 1000.0
    return dict(cv_p95_ms=round(cv_p95, 4), cv_max_ms=round(cv_max, 4), z_max_mm=round(z_mm, 2),
                early_push_w_deg=round(early_push_w, 2), post_land_w_deg=round(post_land_w, 2),
                ddq_push_rms=round(ddq_push_rms, 1), ddq_land_rms=round(ddq_land_rms, 1), ddq_flips_max=ddq_flips_max,
                wheel_dq_max=round(wheel_dq_max, 2), wheel_flips_max=wheel_flips_max, self_pen_mm=round(self_pen_mm, 2),
                quality_ok=bool(cv_p95 < 0.15 and z_mm < 5.0 and post_land_w < 40.0 and self_pen_mm < 5.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', type=Path); ap.add_argument('--robot', required=True)
    a = ap.parse_args()
    robot, model, inv_model, q_rows = load_robot(a.robot), load_model(a.robot), load_model(a.robot), []
    for d in sorted(a.dir.iterdir()):
        f, p50 = d / 'dense.npz', d / 'packet.npz'
        if not f.is_file() and not p50.is_file():
            continue
        rc, pk = json.loads((d / 'receipt.json').read_text()), dict(np.load(f if f.is_file() else p50))
        row = dict(id=d.name, converged=rc['converged'])
        if rc['converged'] and 'takeoff_t' in pk and f.is_file():
            row.update(flight_replay(model, pk)); row.update(flight_inverse(inv_model, pk))
        if p50.is_file():
            mq = motion_quality(robot, model, dict(np.load(p50)))
            row.update(mq); q_rows.append(mq)
        (d / 'verify.json').write_text(json.dumps(row, indent=1))
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    if q_rows:
        med = lambda k: float(np.median([r[k] for r in q_rows]))
        mx = lambda k: float(np.max([r[k] for r in q_rows]))
        print(f"SUMMARY {a.robot} ({len(q_rows)}): quality_ok={sum(r['quality_ok'] for r in q_rows)}/{len(q_rows)} | "
              f"cv_p95(m/s) med={med('cv_p95_ms'):.3f} max={mx('cv_p95_ms'):.3f} | "
              f"cv_max(m/s) med={med('cv_max_ms'):.3f} max={mx('cv_max_ms'):.3f} | "
              f"|z|_max(mm) med={med('z_max_mm'):.1f} max={mx('z_max_mm'):.1f} | "
              f"pre_w max={mx('early_push_w_deg'):.1f}° | post_w max={mx('post_land_w_deg'):.1f}° | "
              f"ddq_med={med('ddq_push_rms'):.1f}/{med('ddq_land_rms'):.1f} | self_pen max={mx('self_pen_mm'):.1f}mm", flush=True)


if __name__ == '__main__':
    main()
