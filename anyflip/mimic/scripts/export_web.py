"""Export standalone CPU ONNX + MuJoCo WASM browser deployment assets under <run>/web/ (CPU-only)."""
import argparse, glob, json, os, shutil, time, xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from anyto.math import MOTOR_KNEE
from anyflip.mimic.scripts.eval import (
    FAMILIES, MAX_DROT, MAX_DZ, MAX_ORI_END, clip_metrics, family, load_eval_context,
    load_policy, mat_to_quat, pmsm_audit, quat_to_mat, resolve_ckpt, self_collision_audit,
)

PREFERRED_GOLDENS = {'jump': ('Q2Q_jump', 'stand_jump'), 'pitch': ('Q2Q_back360', 'stand_back360'), 'twist': ('Q2Q_back360_twist180_approx', 'stand_back360_twist180')}
MODEL_CHECK_FIELDS = ('opt.timestep', 'opt.integrator', 'opt.cone', 'opt.solver', 'opt.iterations', 'opt.ls_iterations', 'opt.tolerance', 'opt.ccd_iterations', 'opt.impratio', 'opt.gravity', 'geom_friction', 'geom_condim', 'geom_solref', 'geom_solimp', 'geom_contype', 'geom_conaffinity', 'dof_armature', 'dof_damping', 'dof_frictionloss', 'body_mass', 'body_inertia', 'body_ipos', 'jnt_range', 'actuator_gainprm', 'actuator_biasprm', 'actuator_forcerange', 'actuator_ctrlrange', 'actuator_ctrllimited', 'actuator_forcelimited', 'actuator_dyntype', 'actuator_gaintype', 'actuator_biastype', 'jnt_actfrcrange', 'jnt_actfrclimited', 'qpos0')
_gpu_rollout = lambda run, clip: dict(np.load(p)) if os.path.exists(p := os.path.join(run, 'rollouts', clip + '.npz')) else None
_WK: dict = {}

def _pmsm_clip_ctrl_np(u_des, q, qd, kp, kd, vel, tau_max, w_max, knee: float):
    k_m = 1.0 - knee
    fin = np.isfinite(w_max) & (w_max > 0.0)
    w_r = np.where(fin, qd / np.where(fin, w_max, 1.0), 0.0)
    tau_lo = tau_max * np.clip((-1.0 - w_r) / k_m, -1.0, 1.0)
    tau_hi = tau_max * np.clip((1.0 - w_r) / k_m, -1.0, 1.0)
    u_lo = np.where(vel, qd + tau_lo / np.maximum(kd, 1e-6), q + (tau_lo + kd * qd) / np.maximum(kp, 1e-6))
    u_hi = np.where(vel, qd + tau_hi / np.maximum(kd, 1e-6), q + (tau_hi + kd * qd) / np.maximum(kp, 1e-6))
    return np.clip(u_des, u_lo, u_hi)

def _rollout_cpu(m, d, act_fn, goal_c, rp_c, rquat_c, rR_c, rv_c, rw_c, rq_c, rqd_c, cfg_d, *, record=False, act_torch_fn=None):
    import mujoco
    rq, rd, qadr, dadr, aidx, J, H, vel, q0, alpha, vlim, qlo, qhi, dec, th_h, th_t, th_o = (
        cfg_d[k] for k in ('rq', 'rd', 'qadr', 'dadr', 'aidx', 'J', 'H', 'vel', 'q0', 'alpha', 'vlim', 'qlo', 'qhi', 'dec', 'th_h', 'th_t', 'th_o'))
    kp, kd, tau_max, w_max = cfg_d['kp'], cfg_d['kd'], cfg_d['tau_max'], cfg_d['w_max']
    pmsm_clip, motor_knee = bool(cfg_d.get('pmsm_clip', True)), float(cfg_d.get('motor_knee', MOTOR_KNEE))
    L = len(rp_c); mujoco.mj_resetData(m, d); f = 0
    d.qpos[rq:rq + 3], d.qpos[rq + 3:rq + 7] = rp_c[0], rquat_c[0]; d.qvel[rd:rd + 3], d.qvel[rd + 3:rd + 6] = rv_c[0], rR_c[0].T @ rw_c[0]
    q = np.clip(rq_c[0], qlo, qhi); q[vel] = 0.0; d.qpos[qadr], d.qvel[dadr], d.ctrl[:] = q, rqd_c[0], 0.0
    for i in range(J):
        if not vel[i]: d.ctrl[aidx[i]] = q[i]
    mujoco.mj_forward(m, d); a_prev, hist, fail = np.zeros(J), None, -1
    rec = {k: [] for k in ('qpos', 'qvel', 'f', 'obs', 'obs_hist', 'goal', 'action', 'action_torch_fp32', 'ctrl', 'terminated')} if record else None
    traj = {k: [] for k in ('p', 'quat', 'q', 'q_raw', 'qd', 'tau', 'sub_qd', 'sub_tau', 'qpos', 'f')}
    def obs(ap, fi):
        p_, q_, R_ = d.qpos[rq:rq + 3].copy(), d.qpos[rq + 3:rq + 7].copy(), quat_to_mat(d.qpos[rq + 3:rq + 7])
        qj = d.qpos[qadr].copy(); qj[vel] = 0.0; rel = R_.T @ rR_c[fi]
        return np.concatenate((qj - q0, d.qvel[dadr].copy(), d.qvel[rd + 3:rd + 6].copy(), -R_[2, :], ap, rel[:, :2].reshape(6))), (p_, q_, R_, qj)
    while True:
        ob, (p_, q_, R_, qm) = obs(a_prev, f); hist = np.repeat(ob[None], H, 0) if hist is None else np.concatenate((hist[1:], ob[None]), 0)
        g = goal_c[f]; act = act_fn(hist, g).astype(float)
        for k_, v_ in (('p', p_), ('quat', q_), ('q', qm), ('q_raw', d.qpos[qadr].copy()), ('qd', d.qvel[dadr].copy()), ('tau', d.actuator_force[aidx].copy()), ('qpos', d.qpos.copy()), ('f', f)): traj[k_].append(v_)
        if record:
            for k_, v_ in (('qpos', d.qpos.copy()), ('qvel', d.qvel.copy()), ('f', f), ('obs', ob), ('obs_hist', hist.copy()), ('goal', g), ('action', act), ('action_torch_fp32', act_torch_fn(hist, g))): rec[k_].append(v_)
        u_des = np.where(vel, np.clip(alpha * act, -vlim, vlim), q0 + alpha * act)
        for s_i in range(dec):
            q_now, qd_now = d.qpos[qadr].copy(), d.qvel[dadr].copy()
            u_app = _pmsm_clip_ctrl_np(u_des, q_now, qd_now, kp, kd, vel, tau_max, w_max, motor_knee) if pmsm_clip else u_des
            d.ctrl[aidx] = u_app
            if record and s_i == 0: rec['ctrl'].append(d.ctrl.copy())
            traj['sub_qd'].append(qd_now)
            mujoco.mj_step(m, d)
            traj['sub_tau'].append(d.actuator_force[aidx].copy())
        f1 = f + 1; p1, R1 = d.qpos[rq:rq + 3].copy(), quat_to_mat(d.qpos[rq + 3:rq + 7])
        term = abs(rp_c[f1, 2] - p1[2]) > th_h or abs(rR_c[f1, 2, 2] - R1[2, 2]) > th_t
        if not term and th_o > 0: term = np.arccos(np.clip((np.trace(rR_c[f1].T @ R1) - 1) / 2, -1 + 1e-6, 1 - 1e-6)) > th_o
        if record: rec['terminated'].append(bool(term))
        a_prev, f = act, f1
        if term: fail = f
        if term or f >= L - 1:
            _, (p_, q_, _, qm) = obs(a_prev, f)
            for k_, v_ in (('p', p_), ('quat', q_), ('q', qm), ('q_raw', d.qpos[qadr].copy()), ('qd', d.qvel[dadr].copy()), ('tau', d.actuator_force[aidx].copy()), ('qpos', d.qpos.copy()), ('f', f)): traj[k_].append(v_)
            break
    return {k: np.array(v) for k, v in traj.items()}, fail, ({k: np.array(v) for k, v in rec.items()} if record else None)

def _init_cpu_worker(mjb_path, onnx_path, meta):
    import mujoco, onnxruntime as ort
    opt = ort.SessionOptions(); opt.intra_op_num_threads = opt.inter_op_num_threads = 1
    m = mujoco.MjModel.from_binary_path(mjb_path)
    _WK.update(m=m, d=mujoco.MjData(m), sess=ort.InferenceSession(onnx_path, opt, providers=['CPUExecutionProvider']), meta=meta)

def _eval_one_clip_cpu(task):
    n, goal_c, rp_c, rquat_c, rR_c, rv_c, rw_c, rq_c, rqd_c = task
    sess, meta = _WK['sess'], _WK['meta']
    act_fn = lambda oh, g: sess.run(['action'], {'obs_hist': oh.astype(np.float32)[None], 'goal': g.astype(np.float32)[None]})[0][0]
    tr, fail, _ = _rollout_cpu(_WK['m'], _WK['d'], act_fn, goal_c, rp_c, rquat_c, rR_c, rv_c, rw_c, rq_c, rqd_c, meta)
    met = clip_metrics(tr['p'][:-1], tr['quat'][:-1], tr['q'][:-1], rp_c[tr['f'][:-1]], rR_c[tr['f'][:-1]], rq_c[tr['f'][:-1]],
                       meta['legs'], len(rp_c), fail < 0, init_height=meta['init_height'])
    pmsm = pmsm_audit(tr['sub_tau'], tr['sub_qd'], meta['tau_max'], meta['w_max'], knee=float(meta.get('motor_knee', MOTOR_KNEE)))
    sc = self_collision_audit(_WK['m'], tr['qpos'])
    gpu = _gpu_rollout(meta['run'], n)
    return n, dict(family=family(n), **met, pmsm=pmsm, self_collision=sc, failed_at=int(fail),
                   gpu_success_strict=None if gpu is None else bool(gpu['success_strict']),
                   gpu_drot_deg=None if gpu is None else float(gpu['drot_deg']))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('run'); ap.add_argument('--spec', nargs='*', default=[]); ap.add_argument('--ckpt', default=None); ap.add_argument('--out', default=None); ap.add_argument('--no_full', action='store_true'); ap.add_argument('--workers', type=int, default=min(os.cpu_count() or 1, 16)); a = ap.parse_args()
    import mujoco, onnxruntime as ort, torch
    from mjlab.scene import Scene
    import anyflip.mimic.rl.networks as networks
    from anyflip.mimic.env import DECIMATION, PHYSICS_DT, make_scene_cfg, make_sim
    from anyflip.mimic.mdp.motion import CONTROL_DT, GOAL_Q_OFFSET
    from anyflip.mimic.task import describe

    torch.set_num_threads(1); ctx = load_eval_context(a.run, 'cpu', spec_items=a.spec)
    robot, kin, motion, cfg, mdp, clips = (ctx[k] for k in ('robot', 'kin', 'motion', 'cfg', 'mdp', 'clips'))
    ckpt = resolve_ckpt(ctx, a.ckpt)
    out = a.out or os.path.join(a.run, 'web')
    if os.path.isdir(out): shutil.rmtree(out)
    os.makedirs(os.path.join(out, 'reference'))
    golden_map = {fam: pick for fam, prefs in PREFERRED_GOLDENS.items() if (pick := next((n for n in prefs if n in clips), None) or next((n for n in clips if family(n) == fam), None))}
    J, jn = robot.num_joints, list(robot.joint_names)
    q0, alpha, vel, vlim = np.array(robot.default_joint_pos_list(), float), np.array(robot.action_scale_list(), float), np.array(robot.velocity_mask(), bool), np.full(J, np.inf)
    for w, l in zip(robot.velocity_joints, robot.velocity_limit): vlim[jn.index(w)] = l

    sim_cfg = make_sim(robot).mujoco; scene = Scene(make_scene_cfg(robot, 1), device='cpu'); spec = scene.spec; m_mem = scene.compile(); sim_cfg.apply(m_mem)
    for k in ('timestep', 'impratio', 'iterations', 'tolerance', 'ls_iterations', 'ls_tolerance', 'ccd_iterations', 'integrator', 'cone', 'solver', 'jacobian', 'disableflags', 'enableflags'):
        setattr(spec.option, k, getattr(m_mem.opt, k))
    spec.option.gravity = m_mem.opt.gravity.copy()
    for g in spec.geoms:
        if g.parent.name in ('world', '') or g.name.startswith('robot/') or g.parent.name.startswith('robot/'): fr = list(g.friction); fr[0] = 1.0; g.friction = fr
    scene.write(Path(out)); rob_dir = Path(robot.mjcf_path).parent; comp = ET.parse(robot.mjcf_path).getroot().find('compiler')
    mesh_dir = rob_dir / comp.get('meshdir') if (comp is not None and comp.get('meshdir')) else rob_dir
    tex_dir = rob_dir / comp.get('texturedir') if (comp is not None and comp.get('texturedir')) else rob_dir
    find_asset = lambda rel, *roots: next((p for p in (*(r / rel for r in roots), *rob_dir.parent.rglob(Path(rel).name)) if p.is_file()), None)
    for item, sub, roots in (*((ms, 'assets', (mesh_dir, rob_dir, rob_dir.parent / 'meshes')) for ms in spec.meshes), *((tx, '', (tex_dir, mesh_dir, rob_dir, rob_dir / 'textures')) for tx in spec.textures)):
        dst = Path(out) / sub / item.file if sub else Path(out) / item.file
        if item.file and not dst.exists() and (src := find_asset(item.file, *roots)): dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)

    m_ref = scene.compile(); sim_cfg.apply(m_ref); m_ref.geom_friction[:, 0] = 1.0; mujoco.mj_saveModel(m_ref, os.path.join(out, 'scene.mjb'), None)
    m, m_xml = mujoco.MjModel.from_binary_path(os.path.join(out, 'scene.mjb')), mujoco.MjModel.from_xml_path(os.path.join(out, 'scene.xml'))
    mjb_exact, xml_rel = True, {}
    for k in dir(m_ref):
        if k.startswith('_'): continue
        try: x, y, z = getattr(m_ref, k), getattr(m, k), getattr(m_xml, k)
        except Exception: continue
        if isinstance(x, np.ndarray) and x.dtype.kind in 'fiu' and x.size:
            mjb_exact &= bool(np.array_equal(x, y))
            if x.shape == z.shape and x.dtype.kind == 'f' and not k.startswith(('bvh', 'light', 'cam', 'stat')): xml_rel[k] = float(np.nanmax(np.abs(x - z) / (np.abs(x) + 1e-9)))
    assert mjb_exact
    checks = {}
    for k in MODEL_CHECK_FIELDS:
        x, y = m_xml, m_ref
        for part in k.split('.'): x, y = getattr(x, part), getattr(y, part)
        x, y = np.asarray(x, float), np.asarray(y, float); checks[k] = bool(x.shape == y.shape and np.allclose(x, y, rtol=1e-5, atol=1e-9))
    assert all(checks.values()), {k: v for k, v in checks.items() if not v}

    jid = [m.joint('robot/' + n).id for n in jn]; qadr, dadr = [int(m.jnt_qposadr[j]) for j in jid], [int(m.jnt_dofadr[j]) for j in jid]
    act_of = {int(m.actuator_trnid[u, 0]): u for u in range(m.nu)}; aidx = [act_of[j] for j in jid]
    free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]; assert len(free) == 1
    rq, rd = int(m.jnt_qposadr[free[0]]), int(m.jnt_dofadr[free[0]])

    ck = torch.load(ckpt, map_location='cpu', weights_only=False); pi, K, H = load_policy(ck, robot, mdp, motion, 'cpu'); networks.AMP_DTYPE = None
    G, O, onnx_path = motion.goal_dim(K), mdp.obs_dim, os.path.join(out, 'policy.onnx')
    with torch.no_grad():
        torch.onnx.export(pi, (torch.zeros(1, H, O), torch.zeros(1, G)), onnx_path, input_names=['obs_hist', 'goal'], output_names=['action'], opset_version=17, dynamo=False, do_constant_folding=True)
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider']); assert not glob.glob(os.path.join(out, '*.data')), 'external data'
    act_onnx = lambda oh, g: sess.run(['action'], {'obs_hist': oh.astype(np.float32)[None], 'goal': g.astype(np.float32)[None]})[0][0]
    def act_torch(oh, g, bf16=False):
        with torch.no_grad():
            inp = (torch.as_tensor(oh, dtype=torch.float32)[None], torch.as_tensor(g, dtype=torch.float32)[None])
            if bf16:
                with torch.autocast('cpu', dtype=torch.bfloat16): return pi(*inp).float()[0].numpy()
            return pi(*inp)[0].numpy()

    with torch.no_grad():
        allf = torch.arange(motion.num_frames); goal_all = motion.goal(allf, K).numpy().astype(np.float32)
        rp, rR, rv, rw, rq_, rqd = (x.numpy() for x in motion.ref_state(allf))
    rquat, starts, lens = mat_to_quat(rR), motion.clip_start.numpy(), motion.clip_len.numpy()
    ref_cols = [('goal', G), ('ref_root_pos', 3), ('ref_root_quat_wxyz', 4), ('ref_root_v_world', 3), ('ref_root_w_world', 3), ('ref_q', J), ('ref_qd', J)]
    ref_index = {}
    # Write fp32 reference/<clip>.bin and evaluate CPU ONNX against the exact quantized reference
    # (matching eval_robustness.py and browser WASM bit-for-bit, with unit-renormalized quaternions).
    goal_bin, rp_bin, rquat_bin, rR_bin, rv_bin, rw_bin, rq_bin, rqd_bin = (
        np.empty_like(goal_all), np.empty(rp.shape, np.float64), np.empty(rquat.shape, np.float64), np.empty(rR.shape, np.float64),
        np.empty(rv.shape, np.float64), np.empty(rw.shape, np.float64), np.empty(rq_.shape, np.float64), np.empty(rqd.shape, np.float64),
    )
    row_size = sum(s_ for _, s_ in ref_cols)
    for c, n in enumerate(clips):
        s, L = int(starts[c]), int(lens[c])
        bin_path = os.path.join(out, 'reference', n + '.bin')
        arr = np.concatenate((goal_all[s:s + L], rp[s:s + L], rquat[s:s + L], rv[s:s + L], rw[s:s + L], rq_[s:s + L], rqd[s:s + L]), 1).astype('<f4')
        arr.tofile(bin_path)
        ref_index[n] = dict(frames=L, family=family(n))
        raw = arr.reshape(L, row_size)
        o = 0
        goal_bin[s:s + L] = raw[:, o:o + G]; o += G
        rp_bin[s:s + L] = raw[:, o:o + 3].astype(np.float64); o += 3
        qt = raw[:, o:o + 4].astype(np.float64); o += 4
        qt /= np.maximum(np.linalg.norm(qt, axis=1, keepdims=True), 1e-12)
        rquat_bin[s:s + L] = qt
        rR_bin[s:s + L] = quat_to_mat(qt)
        rv_bin[s:s + L] = raw[:, o:o + 3].astype(np.float64); o += 3
        rw_bin[s:s + L] = raw[:, o:o + 3].astype(np.float64); o += 3
        rq_bin[s:s + L] = raw[:, o:o + J].astype(np.float64); o += J
        rqd_bin[s:s + L] = raw[:, o:o + J].astype(np.float64); o += J
    goal_all, rp, rquat, rR, rv, rw, rq_, rqd = goal_bin, rp_bin, rquat_bin, rR_bin, rv_bin, rw_bin, rq_bin, rqd_bin

    d, legs, rdesc = mujoco.MjData(m), [j for j in range(J) if not vel[j]], describe(robot.name)
    kp = [float(m.actuator_gainprm[u, 0]) if m.actuator_biastype[u] == 1 and m.actuator_biasprm[u, 1] != 0 else 0.0 for u in aidx]
    kd = [float(-m.actuator_biasprm[u, 2]) for u in aidx]
    tau_max = np.array([float(m.actuator_forcerange[u, 1]) for u in aidx], np.float64)
    w_max = np.array([float(rdesc.velocity_limit[n_]) for n_ in jn], np.float64)
    wk_meta = dict(rq=rq, rd=rd, qadr=qadr, dadr=dadr, aidx=aidx, J=J, H=H, vel=vel, q0=q0, alpha=alpha, vlim=vlim,
                   qlo=kin.q_lo.numpy(), qhi=kin.q_hi.numpy(), dec=DECIMATION, th_h=cfg.term_height, th_t=cfg.term_tilt,
                   th_o=cfg.term_ori, legs=legs, run=a.run, init_height=float(rdesc.init_height),
                   kp=np.array(kp, np.float64), kd=np.array(kd, np.float64), tau_max=tau_max, w_max=w_max,
                   pmsm_clip=True, motor_knee=float(MOTOR_KNEE))
    def run_clip(c, policy='onnx', record=False, model_cur=None, data_cur=None):
        s, L = int(starts[c]), int(lens[c]); sl = slice(s, s + L)
        af = act_onnx if policy == 'onnx' else (lambda oh, g: act_torch(oh, g, policy == 'bf16'))
        return _rollout_cpu(model_cur or m, data_cur or d, af, goal_all[sl], rp[sl], rquat[sl], rR[sl], rv[sl], rw[sl], rq_[sl], rqd[sl], wk_meta, record=record, act_torch_fn=act_torch)
    metrics = lambda c, tr, fl: clip_metrics(tr['p'][:-1], tr['quat'][:-1], tr['q'][:-1], rp[int(starts[c]) + tr['f'][:-1]], rR[int(starts[c]) + tr['f'][:-1]], rq_[int(starts[c]) + tr['f'][:-1]], legs, int(lens[c]), fl < 0, init_height=float(rdesc.init_height))
    gold, gold_info = {}, {}
    for fam, n in golden_map.items():
        c, t0 = clips.index(n), time.time(); traj, fail, rec = run_clip(c, 'onnx', record=True)
        for k, v in rec.items(): gold[f'{n}/{k}'] = v.astype(np.float32) if v.dtype == np.float64 else v
        bf = np.array([act_torch(h, g, True) for h, g in zip(rec['obs_hist'], rec['goal'])]); gpu, cmp = _gpu_rollout(a.run, n), None
        if gpu is not None:
            T = min(len(gpu['root_pos']), len(traj['p'])); dp = np.linalg.norm(gpu['root_pos'][:T] - traj['p'][:T], axis=1)
            dang = np.degrees(np.arccos(np.clip((np.einsum('tij,tij->t', quat_to_mat(gpu['root_quat_wxyz'][:T]), quat_to_mat(traj['quat'][:T])) - 1) / 2, -1, 1)))
            cmp = dict(steps_compared=int(T), root_pos_diff_max_m=float(dp.max()), root_pos_diff_end_m=float(dp[-1]), root_ori_diff_max_deg=float(dang.max()), root_ori_diff_end_deg=float(dang[-1]), gpu_success_strict=bool(gpu['success_strict']), gpu_drot_deg=float(gpu['drot_deg']))
        gold_info[n] = dict(family=fam, steps=int(len(rec['action'])), clip_frames=int(lens[c]), failed_at=int(fail), seconds_cpu=round(time.time() - t0, 2), strict=metrics(c, traj, fail), pmsm=pmsm_audit(traj['sub_tau'], traj['sub_qd'], tau_max, w_max, knee=float(MOTOR_KNEE)), self_collision=self_collision_audit(m, traj['qpos']), onnx_vs_torch_fp32_action_max_abs=float(np.abs(rec['action'] - rec['action_torch_fp32']).max()), fp32_vs_bf16_action_max_abs_same_inputs=float(np.abs(bf - rec['action']).max()), cpu_fp32_vs_gpu_warp_bf16=cmp)
    np.savez_compressed(os.path.join(out, 'golden.npz'), **gold)

    n0 = golden_map.get('pitch') or next(iter(golden_map.values()), clips[0]); c0 = clips.index(n0)
    tb, fb, _ = run_clip(c0, 'onnx'); tx, fx, _ = run_clip(c0, 'onnx', model_cur=m_xml, data_cur=mujoco.MjData(m_xml)); T0 = min(len(tb['p']), len(tx['p']))
    xml_vs_mjb = dict(clip=n0, steps=int(T0), root_pos_diff_max_m=float(np.linalg.norm(tb['p'][:T0] - tx['p'][:T0], axis=1).max()), xml_strict=metrics(c0, tx, fx)['task_success'], mjb_strict=metrics(c0, tb, fb)['task_success'])
    rng = np.random.default_rng(0)
    worst = max(float(np.abs(act_onnx(oh := rng.normal(size=(H, O)) * 2, g := goal_all[rng.integers(motion.num_frames)]) - act_torch(oh, g)).max()) for _ in range(50))
    if not a.no_full:
        rows = {}
        if a.workers > 1 and len(clips) > 1:
            tasks = [(n, goal_all[sl], rp[sl], rquat[sl], rR[sl], rv[sl], rw[sl], rq_[sl], rqd[sl]) for c, n in enumerate(clips) for sl in (slice(int(starts[c]), int(starts[c]) + int(lens[c])),)]
            with ProcessPoolExecutor(max_workers=min(a.workers, len(clips)), initializer=_init_cpu_worker, initargs=(os.path.join(out, 'scene.mjb'), onnx_path, wk_meta)) as ex:
                for n, row in ex.map(_eval_one_clip_cpu, tasks): rows[n] = row
        else:
            for c, n in enumerate(clips):
                tr, fl, _ = run_clip(c, 'onnx'); gpu = _gpu_rollout(a.run, n)
                rows[n] = dict(family=family(n), **metrics(c, tr, fl), pmsm=pmsm_audit(tr['sub_tau'], tr['sub_qd'], tau_max, w_max, knee=float(MOTOR_KNEE)), self_collision=self_collision_audit(m, tr['qpos']), failed_at=int(fl), gpu_success_strict=None if gpu is None else bool(gpu['success_strict']), gpu_drot_deg=None if gpu is None else float(gpu['drot_deg']))
        fam_s = {fm: dict(clips=len(rs), cpu_success_strict=sum(r['task_success'] for r in rs), gpu_success_strict=sum(bool(r['gpu_success_strict']) for r in rs)) for fm in FAMILIES if (rs := [r for r in rows.values() if r['family'] == fm])}
        json.dump(dict(n=len(rows), cpu_tracked_to_end=sum(r['full'] for r in rows.values()), cpu_success_strict=sum(r['task_success'] for r in rows.values()), gpu_success_strict=sum(bool(r['gpu_success_strict']) for r in rows.values()), agree=sum(r['task_success'] == r['gpu_success_strict'] for r in rows.values()), max_pmsm_env=round(max(r['pmsm']['max_pmsm_env'] for r in rows.values()), 4) if rows else 0.0, max_self_pen_mm=round(max(r['self_collision']['max_self_pen_mm'] for r in rows.values()), 3) if rows else 0.0, by_family=fam_s, clips=rows), open(os.path.join(out, 'cpu_eval.json'), 'w'), indent=1)

    max_dz, max_xy = min(MAX_DZ, 0.25 * float(rdesc.init_height)), max(0.35, 0.75 * float(rdesc.init_height))
    spec_json = dict(format='blinkmimic2 deploy spec v1', run=os.path.abspath(a.run), ckpt=os.path.abspath(ckpt), robot=robot.name, init_height_m=round(float(rdesc.init_height), 4), robot_spec_overrides=ctx['ov'], mujoco_version=mujoco.__version__, motion_dir=ctx['mdir'],
                     onnx=dict(file='policy.onnx', opset=17, inputs={'obs_hist': [1, H, O], 'goal': [1, G]}, outputs={'action': [1, J]}, dtype='float32', check=dict(onnxruntime_vs_torch_fp32_max_abs_random_inputs=worst)),
                     timing=dict(physics_dt=PHYSICS_DT, decimation=DECIMATION, control_dt=CONTROL_DT, reference_fps=1.0 / CONTROL_DT),
                     sim=dict(scene='scene.mjb', scene_xml='scene.xml', meshdir='assets', integrator='implicitfast', cone='pyramidal', solver='newton', iterations=int(m.opt.iterations), ls_iterations=int(m.opt.ls_iterations), tolerance=float(m.opt.tolerance), ccd_iterations=int(m.opt.ccd_iterations), exported_model_check=dict(mjb_bitwise_equal=mjb_exact, xml_within_rtol_1e5=checks), xml_vs_mjb_closed_loop=xml_vs_mjb),
                     joints=dict(names=jn, qpos_adr=qadr, dof_adr=dadr, actuator=aidx, root_qpos_adr=rq, root_dof_adr=rd, velocity_joints=list(robot.velocity_joints), tracked_bodies=list(robot.tracked_bodies)),
                     action=dict(default_q=q0.tolist(), action_scale=alpha.tolist(), velocity_limit=[None if not np.isfinite(x) else float(x) for x in vlim], joint_velocity_limit=[None if not np.isfinite(x) else float(x) for x in w_max], kp=kp, kd=kd, effort_limit=tau_max.tolist(), pmsm_clip=True, motor_knee=float(MOTOR_KNEE)),
                     observation=dict(dim=O, goal_q_offset=GOAL_Q_OFFSET), history=dict(length=H), goal=dict(dim=G, frames=K),
                     reference=dict(files='reference/<clip>.bin', dtype='float32 little-endian', row_per_frame=True, columns=[dict(name=n_, size=s_) for n_, s_ in ref_cols], row_size=sum(s_ for _, s_ in ref_cols), clips=ref_index),
                     termination=dict(height_m=cfg.term_height, tilt=cfg.term_tilt, ori_rad=cfg.term_ori), strict_success=f'|drot| < {MAX_DROT} deg, ori_end < {MAX_ORI_END} deg, z_max < {max_dz:.4f} m, xy_end < {max_xy:.4f} m', golden=dict(file='golden.npz', clips=gold_info))
    json.dump(spec_json, open(os.path.join(out, 'policy_spec.json'), 'w'), indent=1)
    json.dump(dict(clips=gold_info, onnx_check=worst, xml_vs_mjb_closed_loop=xml_vs_mjb), open(os.path.join(out, 'golden.json'), 'w'), indent=1)
    print(f'web export -> {out} (onnx max abs {worst:.2e})')

if __name__ == '__main__':
    main()
