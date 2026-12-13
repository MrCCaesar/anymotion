"""Export Stage-1 TO trajectories to 50 Hz Stage-2 tracking clips (.npz) with 6-DoF flight projection."""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
from anyflip.mimic.scripts.eval import quat_to_mat

from anyflip import ROOT, load_spec
FPS, HOLD_START, HOLD_END, OK = 50.0, 0.5, 1.0, ('Solve_Succeeded', 'Solved_To_Acceptable_Level')

def resample(t, x, fps):
    ts = np.minimum(np.arange(0.0, t[-1] + 1e-9, 1.0 / fps), t[-1])
    return ts, np.stack([np.interp(ts, t, x[:, k]) for k in range(x.shape[1])], 1)

def slerp_resample(t, quat, ts): return Slerp(t, Rot.from_quat(quat[:, [1, 2, 3, 0]]))(ts).as_quat()[:, [3, 0, 1, 2]]

def _load_mj_model(spec):
    import mujoco
    ms = mujoco.MjSpec.from_file(str(ROOT / spec['mjcf']))
    if not any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in ms.joints): ms.body(spec['base_link']).add_freejoint()
    return ms.compile()

def _qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

def _qexp(v):
    a = float(np.linalg.norm(v))
    return np.array([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]) if a < 1e-12 else np.array([np.cos(0.5 * a), *(np.sin(0.5 * a) / a * v)])

def _lift_quats(qs):
    out = np.asarray(qs, float).copy(); out /= np.linalg.norm(out, axis=1, keepdims=True)
    for k in range(len(out) - 1):
        if np.dot(out[k], out[k + 1]) < 0.0: out[k + 1] = -out[k + 1]
    return out

def _integrate_su2(q0, tau, Ib_inv, hb, L0):
    qs = np.zeros((len(tau), 4), float); qs[0] = q0
    for k in range(len(tau) - 1):
        dt, qk = tau[k + 1] - tau[k], qs[k]
        w1 = Ib_inv[k] @ (quat_to_mat(qk).T @ L0 - hb[k])
        q_mid = _qmul(qk, _qexp(0.5 * dt * w1))
        w_mid = 0.5 * (Ib_inv[k] + Ib_inv[k + 1]) @ (quat_to_mat(q_mid).T @ L0 - 0.5 * (hb[k] + hb[k + 1]))
        qn = _qmul(qk, _qexp(dt * w_mid)); qs[k + 1] = qn / np.linalg.norm(qn)
    return qs

def _angular_project(tau, q_fl, j_fl, qadr, vadr, model, da, ldir_thresh_deg=35.0, lmag_thresh=0.25):
    """Project free-flight base orientation onto exact constant centroidal angular momentum in lifted SU(2)."""
    import mujoco
    from scipy.optimize import least_squares
    K = len(tau)
    if K < 4: return q_fl, False
    qdj = np.gradient(j_fl, tau, axis=0)
    M, Ib_list, Ib_inv, hb = np.zeros((model.nv, model.nv), float), np.zeros((K, 3, 3)), np.zeros((K, 3, 3)), np.zeros((K, 3))
    for k in range(K):
        da.qpos[:] = 0.0; da.qpos[3] = 1.0; da.qpos[qadr] = j_fl[k]; mujoco.mj_fwdPosition(model, da)
        try: mujoco.mj_fullM(model, da, M)
        except TypeError: mujoco.mj_fullM(model, M, da.qM)
        rc = da.subtree_com[0]; rx = np.array([[0.0, -rc[2], rc[1]], [rc[2], 0.0, -rc[0]], [-rc[1], rc[0], 0.0]])
        Ib = M[3:6, 3:6] - rx @ M[0:3, 3:6]; Ib_list[k], Ib_inv[k], hb[k] = Ib, np.linalg.inv(Ib), (M[3:6, vadr] - rx @ M[0:3, vadr]) @ qdj[k]
    q_ref, L_ref = _lift_quats(q_fl), np.zeros((K - 1, 3), float)
    for k in range(K - 1):
        dt = max(float(tau[k + 1] - tau[k]), 1e-9)
        dq = _qmul(np.array([q_ref[k, 0], -q_ref[k, 1], -q_ref[k, 2], -q_ref[k, 3]]), q_ref[k + 1]); vn = float(np.linalg.norm(dq[1:]))
        rv = (2.0 * np.arctan2(vn, float(np.clip(dq[0], -1.0, 1.0))) / vn) * dq[1:] if vn > 1e-12 else 2.0 * dq[1:]
        R_mid = quat_to_mat(_qmul(q_ref[k], _qexp(0.5 * rv)))
        L_ref[k] = R_mid @ (0.5 * (Ib_list[k] + Ib_list[k + 1]) @ (rv / dt) + 0.5 * (hb[k] + hb[k + 1]))
    L_mean = np.average(L_ref, axis=0, weights=np.maximum(np.diff(tau), 1e-9)); L_mean_norm = float(np.linalg.norm(L_mean))
    if L_mean_norm <= 0.1: return q_fl, False
    cos_a = np.clip((L_ref @ L_mean) / (np.maximum(np.linalg.norm(L_ref, axis=1), 1e-9) * L_mean_norm), -1.0, 1.0)
    ang_drift = float(np.degrees(np.arccos(cos_a)).max())
    mag_drift = float(np.linalg.norm(L_ref - L_mean, axis=1).max() / L_mean_norm)
    if ang_drift <= ldir_thresh_deg and mag_drift <= lmag_thresh: return q_fl, False
    q0, q1, wp = q_ref[0], q_ref[-1], np.unique(np.linspace(1, K - 1, 12).round().astype(int))
    resid_track = lambda L0: np.concatenate([_integrate_su2(q0, tau, Ib_inv, hb, L0)[k] - q_ref[k] for k in wp[:-1]] + [4.0 * (_integrate_su2(q0, tau, Ib_inv, hb, L0)[-1] - q1)])
    seeds = [L_mean, L_ref[K // 2], 1.4 * L_mean, 1.4 * L_ref[K // 2], L_ref[K // 3], L_ref[2 * K // 3]]
    s1 = least_squares(resid_track, min(seeds, key=lambda L: float(np.sum(resid_track(L) ** 2))), method='trf', xtol=1e-7, ftol=1e-7, max_nfev=60)
    sc = max(float(np.linalg.norm(s1.x)), 0.5)
    s2 = least_squares(lambda L0: _integrate_su2(q0, tau, Ib_inv, hb, L0)[-1] - q1, s1.x, method='trf', bounds=(s1.x - sc, s1.x + sc), xtol=1e-11, ftol=1e-11, max_nfev=60)
    qs = _integrate_su2(q0, tau, Ib_inv, hb, s2.x)
    return (qs, True) if float(2.0 * np.degrees(np.arccos(np.clip(float(np.dot(qs[-1], q1)), -1.0, 1.0)))) < 1.0 else (q_fl, False)

def _ballistic_project(t, p, q, j, names, t0, t1, model, g=9.81, angular=True):
    """Project free-flight CoM onto an exact -g ballistic parabola and optional lifted SU(2) free flight."""
    import mujoco
    da = mujoco.MjData(model)
    qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in names], int)
    vadr = np.array([model.jnt_dofadr[model.joint(n).id] for n in names], int)
    com = np.zeros((len(t), 3), float)
    for k in range(len(t)):
        da.qpos[:3], da.qpos[3:7], da.qpos[qadr] = p[k], q[k], j[k]; mujoco.mj_fwdPosition(model, da); com[k] = da.subtree_com[0]
    c0, c1 = [np.array([np.interp(tx, t, com[:, a]) for a in range(3)]) for tx in (t0, t1)]
    fl_mask = (t >= t0 - 1e-6) & (t <= t1 + 1e-6); c_max, T_raw = float(max(com[fl_mask, 2].max(), c0[2], c1[2])), t1 - t0
    i0 = int(np.searchsorted(t, t0))
    if i0 >= 3 and (t[i0] - t[i0 - 3]) > 1e-6:
        vz_pre = float((com[i0, 2] - com[i0 - 3, 2]) / (t[i0] - t[i0 - 3]))
        if vz_pre > 0.5:
            c_cap = max(float(c0[2]), float(c1[2]), float(c0[2]) + (vz_pre ** 2) / (2.0 * g))
            c_max = min(c_max, c_cap)
    T_phys = float(np.sqrt(2.0 * max(c_max - c0[2], 0.0) / g) + np.sqrt(2.0 * max(c_max - c1[2], 0.0) / g))
    fl_i = (t > t0) & (t <= t1)
    if T_raw < 0.05 or T_phys < 0.05 or not np.any(fl_i): return t, p, q
    t_new = t.copy(); t_new[fl_i] = t0 + (t[fl_i] - t0) * (T_phys / T_raw); t_new[t > t1] = t[t > t1] + (T_phys - T_raw)
    idx_fl, q_new = np.where(fl_mask)[0], q.copy()
    if angular:
        q_proj, changed = _angular_project(t_new[idx_fl] - t_new[idx_fl[0]], q[idx_fl], j[idx_fl], qadr, vadr, model, da)
        if changed:
            q_new[idx_fl] = q_proj
            for k in np.where(fl_i)[0]:
                da.qpos[:3], da.qpos[3:7], da.qpos[qadr] = p[k], q_new[k], j[k]; mujoco.mj_fwdPosition(model, da); com[k] = da.subtree_com[0]
    p_new, tau = p.copy(), t_new[fl_i] - t0; s = tau / T_phys
    c_bal = (1.0 - s)[:, None] * c0[None, :] + s[:, None] * c1[None, :]; c_bal[:, 2] += 0.5 * g * tau * (T_phys - tau)
    p_new[fl_i] += c_bal - com[fl_i]; return t_new, p_new, q_new

def export(packet, continuous, fps=FPS, model=None):
    src = Path(packet).with_name('dense.npz'); d = np.load(src if src.is_file() else packet, allow_pickle=True)
    t, p, q, j = (np.asarray(d[k], float) for k in ('time_s', 'root_position', 'root_quaternion_wxyz', 'joint_position'))
    names = [str(n) for n in d['joint_names']]
    if model is not None and 'takeoff_t' in d.files and 'touchdown_t' in d.files:
        t, p, q = _ballistic_project(t, p, q, j, names, float(d['takeoff_t']), float(d['touchdown_t']), model)
    ts, p = resample(t, p, fps); _, j = resample(t, j, fps); q = slerp_resample(t, q, ts)
    j[:, [names.index(n) for n in continuous]] = 0.0
    a, b = int(round(HOLD_START * fps)), int(round(HOLD_END * fps))
    pad = lambda x: np.concatenate([np.repeat(x[:1], a, 0), x, np.repeat(x[-1:], b, 0)])
    return dict(root_pos=pad(p), root_quat_wxyz=pad(q), joint_pos=pad(j), joint_names=np.array(names), fps=np.float64(fps))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('to_dir', type=Path); ap.add_argument('--robot', required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--no-project', action='store_true'); ap.add_argument('--keep-continuous', action='store_true')
    ap.add_argument('--max-base-resid', type=float, default=0.65, help='Skip TO clips whose base RNEA residual (mg) exceeds this threshold (<=0 disables)')
    a = ap.parse_args()
    spec = load_spec(a.robot)
    model, cont = None if a.no_project else _load_mj_model(spec), [] if a.keep_continuous else spec.get('continuous', [])
    a.out.mkdir(parents=True, exist_ok=True); n, skipped, kept = 0, [], set()
    for rec in sorted(a.to_dir.glob('*/receipt.json')):
        r = json.loads(rec.read_text())
        if r['status'] not in OK or (a.max_base_resid > 0 and float(r.get('base_resid_mg') or 0.0) > a.max_base_resid):
            skipped.append(r['id']); continue
        clip = export(rec.parent / 'packet.npz', cont, model=model); assert list(clip['joint_names']) == spec['joints']
        out_p = a.out / f"{r['id']}.npz"
        np.savez(out_p, **clip); kept.add(out_p.name); n += 1
    removed = []
    for old_p in sorted(a.out.glob('*.npz')):
        if old_p.name not in kept:
            old_p.unlink(); removed.append(old_p.stem)
    print(f'{n} clips -> {a.out}' + (f'; skipped: {skipped}' if skipped else '') + (f'; removed stale: {removed}' if removed else ''))

if __name__ == '__main__': main()
