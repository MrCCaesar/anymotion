"""Unified Stage-2 Mimic evaluation, checkpoint averaging, strict metrics, rollout export, and clip recording.

Subcommands:
  python -m anyflip.mimic.scripts.eval avg      --run_dir D --ckpts 100,200 --out_dir OUT
  python -m anyflip.mimic.scripts.eval eval     --run_dir D --tag all [--robot R] [--ckpts ...] [--group 1]
  python -m anyflip.mimic.scripts.eval summary  RUN_DIR [--tag all]
  python -m anyflip.mimic.scripts.eval strict   TRAJ.npz [--wheels ...]
  python -m anyflip.mimic.scripts.eval rollouts RUN [--motions M] [--out O] [--spec ...] [--fp32]
  python -m anyflip.mimic.scripts.eval record   --ckpt CKPT --clips C1 C2 ... --out OUT.npz
"""
import argparse, dataclasses, glob, json, os, shutil, time
from collections import defaultdict
import numpy as np

FAMILIES = ('pitch', 'twist', 'roll', 'jump', 'transition')
MAX_DROT, MAX_ORI_END, MAX_DZ = 30.0, 30.0, 0.10


def family(name: str) -> str:
    if '_twist' in name: return 'twist'
    if '_back' in name or '_front' in name: return 'pitch'
    if '_left' in name or '_right' in name: return 'roll'
    return 'jump' if '_jump' in name else 'transition'


def parse_spec(items):
    return {k: (tuple(float(x) for x in v.split(',') if x) if k == 'velocity_limit' else float(v))
            for it in (items or ()) for k, v in (it.split('=', 1),)}


def quat_to_mat(q):
    w, x, y, z = np.moveaxis(np.asarray(q, np.float64), -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def mat_to_quat(R):
    import mujoco
    out = np.zeros(R.shape[:-2] + (4,), dtype=np.float64)
    for i, r in enumerate(R.reshape(-1, 9)):
        mujoco.mju_mat2Quat(out.reshape(-1, 4)[i], r.astype(np.float64))
    return out


def rotvec(R):
    th = np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(th)
    return v * np.where(s > 1e-6, th / (2 * np.maximum(s, 1e-12)), 0.5)[..., None]


def cum_rot(R): return rotvec(R[1:] @ np.swapaxes(R[:-1], -1, -2)).sum(0)
def geo(Ra, Rb): return np.degrees(np.arccos(np.clip((np.trace(np.swapaxes(Ra, -1, -2) @ Rb, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def clip_metrics(root_p, root_quat, q, ref_p, ref_R, ref_q, legs, clip_len, never_failed=True, init_height: float | None = None):
    T, Rr = len(root_p), quat_to_mat(root_quat)
    cr, cf = cum_rot(Rr), cum_rot(ref_R)
    axis, ref_turn = cf / max(np.linalg.norm(cf), 1e-9), float(np.degrees(np.linalg.norm(cf)))
    drot = float(np.degrees(np.linalg.norm(cr - cf) if ref_turn < 30 else (cr @ axis - cf @ axis)))
    ori, dz, dxy = geo(Rr, ref_R), np.abs(root_p[:, 2] - ref_p[:, 2]), np.linalg.norm(root_p[-1, :2] - ref_p[-1, :2])
    dq, full = np.degrees(np.abs(q[:, legs] - ref_q[:, legs]).mean()), T >= clip_len - 1 and never_failed
    h0 = float(init_height) if init_height is not None else None
    max_dz = min(MAX_DZ, 0.25 * h0) if h0 is not None else MAX_DZ
    max_xy = max(0.35, 0.75 * h0) if h0 is not None else max(0.35, 0.75 * float(ref_p[0, 2]))
    ok = full and abs(drot) < MAX_DROT and ori[-1] < MAX_ORI_END and dz.max() < max_dz and dxy < max_xy
    return dict(ref_turn=ref_turn, drot=drot, ori_max=float(ori.max()), ori_end=float(ori[-1]), z_max=float(dz.max()),
                xy_end=float(dxy), q_mean=float(dq), max_dz_m=float(max_dz), max_xy_m=float(max_xy),
                full=bool(full), task_success=bool(ok))


def pmsm_audit(tau, qd, tau_max, w_max, knee: float = 0.70) -> dict:
    """Closed-loop PMSM torque-speed envelope audit: max |tau|/tau_max and |(1-knee)*tau/tau_max + qd/w_max|."""
    tau_a = np.asarray(tau, np.float64)
    qd_a = np.asarray(qd, np.float64)
    tmax = np.maximum(np.asarray(tau_max, np.float64), 1e-6)
    wmax = np.asarray(w_max, np.float64)
    if tau_a.size == 0:
        return dict(max_tau_ratio=0.0, p99_tau_ratio=0.0, max_pmsm_env=0.0, p99_pmsm_env=0.0, pct_env_over_1=0.0)
    u = tau_a / tmax
    fin = np.isfinite(wmax) & (wmax > 0.0)
    w = np.where(fin, qd_a / np.where(fin, wmax, 1.0), 0.0)
    tau_r = np.abs(u)
    env = np.abs((1.0 - knee) * u + w)
    return dict(
        max_tau_ratio=round(float(tau_r.max()), 4),
        p99_tau_ratio=round(float(np.percentile(tau_r, 99)), 4),
        max_pmsm_env=round(float(env.max()), 4),
        p99_pmsm_env=round(float(np.percentile(env, 99)), 4),
        pct_env_over_1=round(float(100.0 * (env > 1.0).mean()), 3),
    )


def self_collision_audit(m, qpos_traj, *, stride: int = 1) -> dict:
    """Replay rollout qpos trajectory with intra-robot self-collision enabled and measure max penetration."""
    import mujoco
    qtraj = np.asarray(qpos_traj, np.float64)
    if qtraj.ndim == 1:
        qtraj = qtraj[None, :]
    ct_orig, ca_orig = m.geom_contype.copy(), m.geom_conaffinity.copy()
    bct_orig, bca_orig = m.body_contype.copy(), m.body_conaffinity.copy()
    d = mujoco.MjData(m)
    max_pen, n_over_5, n_over_10, worst_pair, n_chk = 0.0, 0, 0, '', 0
    try:
        m.body_contype[:] = 0
        m.body_conaffinity[:] = 0
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            if b > 0 and (ct_orig[g] or ca_orig[g]):
                m.geom_contype[g], m.geom_conaffinity[g] = 1, 1
                w = int(m.body_weldid[b])
                m.body_contype[b] |= 1
                m.body_conaffinity[b] |= 1
                m.body_contype[w] |= 1
                m.body_conaffinity[w] |= 1
            else:
                m.geom_contype[g], m.geom_conaffinity[g] = 0, 0
        for t in range(0, len(qtraj), max(int(stride), 1)):
            d.qpos[:] = qtraj[t]
            mujoco.mj_forward(m, d)
            n_chk += 1
            f_pen = 0.0
            for ci in range(d.ncon):
                con = d.contact[ci]
                if con.dist >= 0.0:
                    continue
                b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
                if b1 <= 0 or b2 <= 0 or b1 == b2 or int(m.body_rootid[b1]) != int(m.body_rootid[b2]):
                    continue
                pen = -float(con.dist)
                if pen > f_pen:
                    f_pen = pen
                if pen > max_pen:
                    max_pen = pen
                    worst_pair = f'{m.body(b1).name}:{m.body(b2).name}'
            if f_pen > 0.005:
                n_over_5 += 1
            if f_pen > 0.010:
                n_over_10 += 1
    finally:
        m.geom_contype[:] = ct_orig
        m.geom_conaffinity[:] = ca_orig
        m.body_contype[:] = bct_orig
        m.body_conaffinity[:] = bca_orig
    return dict(
        max_self_pen_mm=round(max_pen * 1000.0, 3),
        n_frames_checked=n_chk,
        n_frames_over_5mm=n_over_5,
        n_frames_over_10mm=n_over_10,
        worst_pair=worst_pair,
    )


def load_policy(ck, robot, mdp, motion, dev):
    from anyflip.mimic.rl.networks import Policy, policy_kwargs
    a_ = ck['args']
    widths = lambda key: tuple(int(x) for x in a_.get(key, '2048,1024,512,256').split(','))
    pi = Policy(mdp.obs_dim, motion.goal_dim(a_['goal_frames']), robot.num_joints, hist=a_['hist'],
                enc_hidden=widths('enc_hidden'), dec_hidden=widths('dec_hidden'), **policy_kwargs(a_, robot)).to(dev)
    pi.load_state_dict(ck['pi'])
    return pi.eval(), a_['goal_frames'], a_['hist']


def load_eval_context(run_dir, dev, *, robot_name=None, motion_dir=None, spec_items=None, clips_filter=None, motion_store='full'):
    import torch
    from anyflip.mimic.mdp.dr import XiLayout
    from anyflip.mimic.mdp.kinematics import Kinematics
    from anyflip.mimic.mdp.mdp import MDP, reward_cfg
    from anyflip.mimic.mdp.motion import MotionLib
    from anyflip.mimic.task import get_robot
    pdir = os.path.join(run_dir, 'policy') if os.path.isdir(os.path.join(run_dir, 'policy')) else run_dir
    ckpts = sorted(p for p in glob.glob(os.path.join(pdir, 'ckpt_*.pt')) if '_eval' not in p)
    args_path = os.path.join(pdir, 'args.json')
    run_args = json.load(open(args_path)) if os.path.exists(args_path) else torch.load(ckpts[0], map_location='cpu', weights_only=False)['args']
    rname = robot_name or run_args.get('robot')
    if not rname:
        raise ValueError(f'Missing robot name in CLI and {args_path}')
    robot, ov = get_robot(rname), parse_spec(spec_items)
    if ov:
        robot = dataclasses.replace(robot, **ov)
    mdir = os.path.abspath(motion_dir or run_args.get('motion_dir') or robot.motion_dir)
    files = ([os.path.join(mdir, c + os.path.splitext(robot.motion_glob)[1]) for c in clips_filter]
             if clips_filter is not None else sorted(glob.glob(os.path.join(mdir, '*.npz'))))
    clips, kin = [os.path.splitext(os.path.basename(f))[0] for f in files], Kinematics(robot, dev)
    motion = MotionLib(files, kin, dev, robot.load_motion) if clips_filter is not None else MotionLib.load(robot, kin, dev, mdir, store=motion_store)
    layout, cfg = XiLayout(robot, dev), reward_cfg(robot)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing, cfg)
    return dict(pdir=pdir, ckpts=ckpts, run_args=run_args, robot=robot, ov=ov, mdir=mdir, files=files,
                clips=clips, kin=kin, motion=motion, layout=layout, cfg=cfg, mdp=mdp)


def _cmd_avg(a):
    import torch
    its = [int(x) for x in a.ckpts.split(',')]
    cks = [torch.load(os.path.join(a.run_dir, f'ckpt_{it:06d}.pt'), map_location='cpu', weights_only=False) for it in its]
    last = cks[-1]
    keep = lambda k: ('_norm.' in k) or not torch.is_floating_point(last['pi'][k])
    avg = {k: (v.clone() if keep(k) else torch.stack([c['pi'][k].float() for c in cks]).mean(0).to(v.dtype)) for k, v in last['pi'].items()}
    os.makedirs(a.out_dir, exist_ok=False)
    shutil.copy(os.path.join(a.run_dir, 'args.json'), os.path.join(a.out_dir, 'args.json'))
    torch.save(dict(last, pi=avg, averaged_from=its, averaged_run=a.run_dir), os.path.join(a.out_dir, f'ckpt_{its[-1]:06d}.pt'))
    json.dump({'run_dir': a.run_dir, 'ckpts': its, 'kept_from_last': [k for k in avg if keep(k)]},
              open(os.path.join(a.out_dir, 'avg_info.json'), 'w'), indent=1)
    print(f'averaged {len(its)} checkpoints -> {a.out_dir}/ckpt_{its[-1]:06d}.pt')


def _cmd_summary(a):
    for path in sorted(glob.glob(os.path.join(a.run_dir, f'ckpt_*_eval_{a.tag}.json'))):
        r = json.load(open(path))
        per, fail = r['per_clip'], set(r['failed'])
        tot, bad, score = defaultdict(int), defaultdict(int), defaultdict(float)
        for n, s in per.items():
            f = family(n); tot[f] += 1; bad[f] += n in fail; score[f] += s
        print(f"{os.path.basename(path)}: {len(per) - len(fail)}/{len(per)} tracked, score {r['norm_return']:.4f}")
        out = {'clips': len(per), 'failed': sorted(fail), 'score': r['norm_return'],
               'by_family': {f: {'clips': tot[f], 'failed': bad[f], 'score': score[f] / max(tot[f], 1)} for f in FAMILIES}}
        json.dump(out, open(path.replace('.json', '_families.json'), 'w'), indent=1)


def _cmd_strict(a):
    d = np.load(a.traj)
    names = [str(n) for n in d['names']]
    skip = a.wheels if a.wheels is not None else [j for j in range(d['ref_q'].shape[1]) if np.abs(d['ref_q'][:, j]).max() < 1e-9]
    legs, rows = [j for j in range(d['ref_q'].shape[1]) if j not in skip], {}
    for c, n in enumerate(names):
        T = int(d['alive'][:, c].sum()); f = d['f'][:T, c]
        r = clip_metrics(d['root_p'][:T, c], d['root_quat'][:T, c], d['q'][:T, c], d['ref_root_p'][f], d['ref_root_R'][f],
                         d['ref_q'][f], legs, int(d['clip_len'][c]), int(d['rep_fail_f'][:, c].max()) < 0,
                         init_height=float(d['ref_root_p'][f[0], 2]))
        rows[n] = dict(family=family(n), **r, replicas_failed=int((d['rep_fail_f'][:, c] >= 0).sum()), norm=float(d['rep_norm'][:, c].mean()))
    print(f"all task_success {sum(r['task_success'] for r in rows.values())}/{len(rows)}")
    wheel = None
    if 'qd' in d.files and skip:
        w = np.abs(d['qd'][:, :, skip])[d['alive'].astype(bool)].ravel()
        wheel = dict(max=float(w.max()), p99=float(np.percentile(w, 99)), p50=float(np.percentile(w, 50)))
    json.dump({'clips': rows, 'wheel_qd': wheel} if wheel else rows, open(a.traj.replace('.npz', '_strict.json'), 'w'), indent=1)


def _cmd_eval(args):
    import torch, anyflip.mimic.rl.networks as networks
    from anyflip.mimic.env import TrackingSim, make_sim
    from anyflip.mimic.mdp.mdp import MAX_STEP_REWARD
    torch.backends.cuda.matmul.allow_tf32 = True; dev = 'cuda:0'
    ctx = load_eval_context(args.run_dir, dev, robot_name=args.robot)
    robot, motion, mdp = ctx['robot'], ctx['motion'], ctx['mdp']
    C, L = len(motion.names), motion.clip_len.cpu()
    W = min(args.worlds or max(2048, int(-(-int(L.sum()) // int(L.max())) + 255) // 256 * 256), C)
    ORDER = torch.argsort(L, descending=True, stable=True).to(dev)
    out_csv = os.path.join(args.run_dir, f'eval_{args.tag}.csv')
    done = {int(ln.split(',')[0]) for ln in open(out_csv).read().strip().splitlines()[1:]} if os.path.exists(out_csv) else set()
    if not os.path.exists(out_csv):
        open(out_csv, 'w').write('iteration,train_wall_h,saved_at,eval_at,norm_return,norm_return_framew,n_failed,failed\n')
    todo = [c for c in ctx['ckpts'] if int(os.path.basename(c)[5:11]) not in done]
    if args.ckpts:
        want = {int(x) for x in args.ckpts.split(',')}
        todo = [c for c in todo if int(os.path.basename(c)[5:11]) in want]
    env = None
    with torch.no_grad():
        for s in range(0, len(todo), args.group):
            paths = todo[s : s + args.group]
            cks = [torch.load(p, map_location='cpu', weights_only=False) for p in paths]
            if env is None or env.N != W * len(paths):
                env = TrackingSim(make_sim(robot), W * len(paths), robot, motion, mdp, dev, eval_mode=True)
            t0 = time.time()
            M, N = len(cks), env.N
            loaded = [load_policy(ck, robot, mdp, motion, dev) for ck in cks]
            pis, K, Hh = [x[0] for x in loaded], loaded[0][1], loaded[0][2]
            networks.AMP_DTYPE = torch.bfloat16 if cks[0]['args'].get('amp', 'none') == 'bf16' and not args.fp32 else None
            blk, qpos = torch.arange(N, device=dev) // W, torch.arange(N, device=dev) % W
            nxt, cur, active = torch.full((M,), W, dtype=torch.long, device=dev), ORDER[qpos], torch.ones(N, dtype=torch.bool, device=dev)
            ret_c, fail_c = torch.zeros(M, C, device=dev), torch.zeros(M, C, dtype=torch.bool, device=dev)
            failf_c, dmax_c = torch.full((M, C), -1, dtype=torch.long, device=dev), torch.zeros(M, C, device=dev)
            env.done_eval[:], env.failed_eval[:] = False, False
            env.reset(torch.arange(N, device=dev), motion.clip_start[cur].clone())
            ret, dmax, fail_f = torch.zeros(N, device=dev), torch.zeros(N, device=dev), torch.full((N,), -1, dtype=torch.long, device=dev)
            a_t, hist, steps = torch.zeros(N, robot.num_joints, device=dev), env.observe().unsqueeze(1).repeat(1, Hh, 1), 0
            while bool(active.any()):
                g = motion.goal(env.f, K)
                for m, pi in enumerate(pis):
                    sl = slice(m * W, (m + 1) * W); a_t[sl] = pi(hist[sl], g[sl])
                alive = active & ~env.done_eval; out = env.step(a_t); steps += 1
                if args.danger:
                    dmax = torch.where(alive, torch.maximum(dmax, mdp.danger(env.state(), env.f)), dmax)
                fail_f = torch.where(env.failed_eval & (fail_f < 0) & active, env.f - motion.clip_start[cur], fail_f)
                ret += torch.where(alive, out['r'], 0.0)
                ids = (active & env.done_eval).nonzero().flatten()
                if len(ids):
                    b, c = blk[ids], cur[ids]
                    ret_c[b, c], fail_c[b, c], failf_c[b, c], dmax_c[b, c] = ret[ids], env.failed_eval[ids], fail_f[ids], dmax[ids]
                    rank = torch.zeros_like(ids)
                    for m in b.unique().tolist():
                        sel = (b == m).nonzero().flatten(); rank[sel] = torch.arange(len(sel), device=dev)
                    pos = nxt[b] + rank; ok = pos < C; nxt.index_add_(0, b, torch.ones_like(b))
                    r_ids, r_pos = ids[ok], pos[ok]; active[ids[~ok]] = False
                    if len(r_ids):
                        cur[r_ids] = ORDER[r_pos]; env.reset(r_ids, motion.clip_start[cur[r_ids]].clone())
                        env.done_eval[r_ids], env.failed_eval[r_ids] = False, False; ret[r_ids], dmax[r_ids], fail_f[r_ids] = 0.0, 0.0, -1
                env.f = torch.minimum(env.f, motion.clip_end[cur] - 1)
                o = env.observe(); hist = torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
                if len(ids) and bool(ok.any()):
                    hist[r_ids] = o[r_ids].unsqueeze(1).repeat(1, Hh, 1)
            norm = ret_c / ((L.to(dev) - 1).float() * MAX_STEP_REWARD)
            for m, (p, ck) in enumerate(zip(paths, cks)):
                fi = fail_c[m].nonzero().flatten().tolist()
                res = dict(norm_return=norm[m].mean().item(), norm_return_framew=(ret_c[m].sum() / ((L - 1).sum().item() * MAX_STEP_REWARD)).item(),
                           n_failed=len(fi), failed=[motion.names[i] for i in fi], fail_at={motion.names[i]: [int(failf_c[m, i]), int(L[i])] for i in fi},
                           per_clip={motion.names[i]: round(norm[m, i].item(), 4) for i in range(C)},
                           layout={'refill': True, 'worlds_per_ckpt': W, 'group': [int(os.path.basename(q)[5:11]) for q in paths], 'steps': steps,
                                   'motion': {'clips': C, 'frames': motion.num_frames, 'names': motion.names}})
                if args.danger:
                    res['per_clip_danger'] = {motion.names[i]: round(dmax_c[m, i].item(), 4) for i in range(C)}
                it = int(os.path.basename(p)[5:11])
                open(out_csv, 'a').write(f"{it},{ck['wall_time']/3600:.6f},{ck['saved_at']},{time.strftime('%Y-%m-%d %H:%M:%S')},{res['norm_return']:.6f},{res['norm_return_framew']:.6f},{res['n_failed']:g},{'|'.join(res['failed'])}\n")
                json.dump(res, open(p.replace('.pt', f'_eval_{args.tag}.json'), 'w'), indent=1)
                print(f"[eval] it {it}: norm return {res['norm_return']:.4f}, failed {res['n_failed']}/{C} ({time.time()-t0:.0f}s)", flush=True)


def _rollout_clips(ckpt, robot, motion, mdp, dev, *, n_worlds, clip_of, fp32=False, rec_slice=None):
    import torch, anyflip.mimic.rl.networks as networks
    from anyflip.mimic.env import TrackingSim, make_sim
    from anyflip.mimic.mdp.rotations import mat_to_quat as t_mat_to_quat
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    pi, K, Hh = load_policy(ck, robot, mdp, motion, dev)
    networks.AMP_DTYPE = torch.bfloat16 if ck['args'].get('amp', 'none') == 'bf16' and not fp32 else None
    env = TrackingSim(make_sim(robot), n_worlds, robot, motion, mdp, dev, eval_mode=True)
    tr = {k: [] for k in ('p', 'quat', 'q_raw', 'q', 'qd', 'tau', 'sub_tau', 'sub_qd', 'f', 'alive')}
    sl = slice(None) if rec_slice is None else rec_slice
    ctrl_ids = env.robot.indexing.ctrl_ids
    with torch.no_grad():
        env.done_eval[:], env.failed_eval[:] = False, False
        env.reset(torch.arange(n_worlds, device=dev), motion.clip_start[clip_of].clone())
        clip_end, ret, fail_f, hist = motion.clip_end[clip_of], torch.zeros(n_worlds, device=dev), torch.full((n_worlds,), -1, dtype=torch.long, device=dev), None
        def snap(alive):
            S = env.state()
            tau_now = env.sim.data.actuator_force[:, ctrl_ids].clone()
            for k, v in (('p', S[0]), ('quat', t_mat_to_quat(S[1])), ('q', S[4]), ('qd', S[5]), ('tau', tau_now), ('q_raw', env.robot.data.joint_pos.clone()), ('f', env.f), ('alive', alive)):
                tr[k].append(v[sl].cpu())
        while not bool(env.done_eval.all()):
            o = env.observe()
            hist = o.unsqueeze(1).repeat(1, Hh, 1) if hist is None else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1)
            alive = ~env.done_eval.clone(); snap(alive)
            out = env.step(pi(hist, motion.goal(env.f, K)))
            tr['sub_tau'].append(env._sub_tau[:, sl].cpu())
            tr['sub_qd'].append(env._sub_qd[:, sl].cpu())
            fail_f = torch.where(env.failed_eval & (fail_f < 0), env.f - motion.clip_start[clip_of], fail_f)
            ret += torch.where(alive, out['r'], 0.0)
            env.f = torch.minimum(env.f, clip_end - 1)
        snap(~env.done_eval)
    return {k: torch.stack(v).numpy() for k, v in tr.items()}, fail_f, ret


def resolve_ckpt(ctx: dict, ckpt_arg: str | None = None) -> str:
    """Resolve explicit checkpoint path/iter, else `<pdir>/best.pt` if present, else latest `ckpt_*.pt`."""
    if ckpt_arg:
        if os.path.isfile(ckpt_arg):
            return ckpt_arg
        cand = os.path.join(ctx['pdir'], f'ckpt_{int(ckpt_arg):06d}.pt') if ckpt_arg.isdigit() else os.path.join(ctx['pdir'], ckpt_arg)
        if os.path.isfile(cand):
            return cand
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_arg}')
    best = os.path.join(ctx['pdir'], 'best.pt')
    return best if os.path.isfile(best) else ctx['ckpts'][-1]


def _cmd_select_best(a):
    import csv, torch
    from anyflip.mimic.mdp.mdp import MAX_STEP_REWARD
    from anyflip.mimic.task import describe
    torch.backends.cuda.matmul.allow_tf32 = True; dev = 'cuda:0'
    ctx = load_eval_context(a.run, dev, motion_dir=a.motions, spec_items=a.spec)
    robot, motion, mdp, clips, pdir = ctx['robot'], ctx['motion'], ctx['mdp'], ctx['clips'], ctx['pdir']
    rd = describe(robot.name)
    wheels = [robot.joint_names.index(w) for w in robot.velocity_joints]
    legs = [j for j in range(robot.num_joints) if j not in wheels]
    # Pick top candidate checkpoints from eval CSV (lowest n_failed, highest norm_return), always including latest.
    csv_files = sorted(glob.glob(os.path.join(pdir, 'eval_*.csv')))
    cands: list[str] = []
    if csv_files:
        rows = list(csv.DictReader(open(csv_files[-1])))
        rows.sort(key=lambda r: (int(float(r['n_failed'])), -float(r['norm_return'])))
        for r in rows[:a.top]:
            p = os.path.join(pdir, f"ckpt_{int(float(r['iteration'])):06d}.pt")
            if os.path.isfile(p) and p not in cands:
                cands.append(p)
    if ctx['ckpts']:
        for p in ctx['ckpts'][-min(3, len(ctx['ckpts'])):]:
            if p not in cands:
                cands.append(p)
    allf = torch.arange(motion.num_frames, device=dev)
    ref_R, ref_q_lib = motion.root_R[allf].cpu().numpy(), motion.q[allf].cpu().numpy()
    ref_p = motion.root_p.cpu().numpy()
    C = len(clips)
    best_key, best_path, best_rec = (-1, -1, -1e9), None, None
    results = []
    for p in cands:
        tr, fail_f, ret = _rollout_clips(p, robot, motion, mdp, dev, n_worlds=C, clip_of=torch.arange(C, device=dev), fp32=a.fp32)
        fail_np = fail_f.cpu().numpy()
        n_full = n_strict = 0
        failed_strict = []
        for c, n in enumerate(clips):
            T = int(tr['alive'][:, c].sum()); f = tr['f'][:T, c]; L = int(motion.clip_len[c])
            m = clip_metrics(tr['p'][:T, c], tr['quat'][:T, c], tr['q'][:T, c], ref_p[f], ref_R[f], ref_q_lib[f],
                             legs, L, fail_np[c] < 0, init_height=rd.init_height)
            n_full += int(m['full'])
            n_strict += int(m['task_success'])
            if not m['task_success']:
                failed_strict.append(n)
        score = float((ret / ((motion.clip_len - 1).float() * MAX_STEP_REWARD)).mean().item())
        key = (n_strict, n_full, score)
        rec = dict(ckpt=os.path.basename(p), n_strict=n_strict, n_full=n_full, n_clips=C, score=round(score, 5), failed_strict=failed_strict)
        results.append(rec)
        print(f"[select-best] {os.path.basename(p)}: strict {n_strict}/{C}, full {n_full}/{C}, score {score:.4f}", flush=True)
        if key > best_key:
            best_key, best_path, best_rec = key, p, rec
    if best_path is not None:
        dst = os.path.join(pdir, 'best.pt')
        shutil.copy2(best_path, dst + '.tmp')
        os.replace(dst + '.tmp', dst)
        json.dump(dict(selected=best_rec, candidates=results), open(os.path.join(pdir, 'best_info.json'), 'w'), indent=1)
        print(f"[select-best] -> {dst} ({best_rec['ckpt']}: strict {best_rec['n_strict']}/{C}, score {best_rec['score']:.4f})", flush=True)


def _cmd_rollouts(a):
    import mujoco, torch
    from anyto.math import MOTOR_KNEE
    from anyflip.mimic.mdp.rotations import mat_to_quat as t_mat_to_quat
    from anyflip.mimic.task import describe, self_col_exclude_pairs
    torch.backends.cuda.matmul.allow_tf32 = True; dev = 'cuda:0'
    ctx = load_eval_context(a.run, dev, motion_dir=a.motions, spec_items=a.spec)
    robot, motion, mdp, clips, files, ckpt = ctx['robot'], ctx['motion'], ctx['mdp'], ctx['clips'], ctx['files'], resolve_ckpt(ctx, a.ckpt)
    rd = describe(robot.name)
    tau_max = np.array([rd.effort[j] for j in robot.joint_names], np.float64)
    w_max = np.array([rd.velocity_limit[j] for j in robot.joint_names], np.float64)
    sc_spec = mujoco.MjSpec.from_file(robot.mjcf_path)
    for b1, b2 in self_col_exclude_pairs(robot.mjcf_path):
        sc_spec.add_exclude(bodyname1=b1, bodyname2=b2)
    m_sc = sc_spec.compile()
    sc_qadr = np.array([int(m_sc.jnt_qposadr[m_sc.joint(n).id]) for n in robot.joint_names], int)
    free_j = [j for j in range(m_sc.njnt) if m_sc.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    sc_rq = int(m_sc.jnt_qposadr[free_j[0]])
    C = len(clips)
    tr, fail_f, _ = _rollout_clips(ckpt, robot, motion, mdp, dev, n_worlds=C, clip_of=torch.arange(C, device=dev), fp32=a.fp32)
    allf = torch.arange(motion.num_frames, device=dev)
    ref_R, ref_q_lib = motion.root_R[allf].cpu().numpy(), motion.q[allf].cpu().numpy()
    ref_p, ref_quat = motion.root_p.cpu().numpy(), t_mat_to_quat(motion.root_R[allf]).cpu().numpy()
    wheels = [robot.joint_names.index(w) for w in robot.velocity_joints]; legs = [j for j in range(robot.num_joints) if j not in wheels]
    starts, fail_f, out_dir = motion.clip_start.cpu().numpy(), fail_f.cpu().numpy(), a.out or os.path.join(a.run, 'rollouts')
    os.makedirs(out_dir, exist_ok=True); index, wq = [], []
    for c, (n, path) in enumerate(zip(clips, files)):
        T = int(tr['alive'][:, c].sum()); f = tr['f'][:T + 1, c]; loc = f - starts[c]; src = np.load(path); L = int(motion.clip_len[c])
        assert np.abs(ref_p[f] - src['root_pos'][loc]).max() < 1e-4, n
        m = clip_metrics(tr['p'][:T, c], tr['quat'][:T, c], tr['q'][:T, c], ref_p[f[:T]], ref_R[f[:T]], ref_q_lib[f[:T]],
                         legs, L, fail_f[c] < 0, init_height=rd.init_height)
        pmsm = pmsm_audit(tr['sub_tau'][:T, :, c].reshape(-1, robot.num_joints), tr['sub_qd'][:T, :, c].reshape(-1, robot.num_joints), tau_max, w_max, knee=MOTOR_KNEE)
        qtraj = np.zeros((T + 1, m_sc.nq), np.float64)
        qtraj[:, sc_rq:sc_rq + 3] = tr['p'][:T + 1, c]
        qtraj[:, sc_rq + 3:sc_rq + 7] = tr['quat'][:T + 1, c]
        qtraj[:, sc_qadr] = tr['q_raw'][:T + 1, c]
        sc_res = self_collision_audit(m_sc, qtraj)
        if wheels: wq.append(np.abs(tr['qd'][:T, c][:, wheels]))
        rec = dict(clip=n, family=family(n), frames=T + 1, clip_frames=L, tracked_to_end=m['full'], failed_at_frame=int(fail_f[c]),
                   success_strict=m['task_success'], drot_deg=m['drot'], ref_turn_deg=m['ref_turn'], ori_end_deg=m['ori_end'],
                   ori_max_deg=m['ori_max'], z_max_m=m['z_max'], xy_end_m=m['xy_end'], leg_q_err_deg=m['q_mean'],
                   max_tau_ratio=pmsm['max_tau_ratio'], max_pmsm_env=pmsm['max_pmsm_env'],
                   max_self_pen_mm=sc_res['max_self_pen_mm'])
        np.savez_compressed(os.path.join(out_dir, n + '.npz'), fps=np.float32(50.0),
                            root_pos=tr['p'][:T + 1, c].astype(np.float32), root_quat_wxyz=tr['quat'][:T + 1, c].astype(np.float32),
                            joint_pos=tr['q_raw'][:T + 1, c].astype(np.float32), ref_root_pos=ref_p[f].astype(np.float32),
                            ref_root_quat_wxyz=ref_quat[f].astype(np.float32), ref_joint_pos=src['joint_pos'][loc].astype(np.float32),
                            joint_names=np.array(robot.joint_names), frame=loc.astype(np.int32),
                            **{k: np.array(v) for k, v in rec.items() if k not in ('clip', 'family')})
        index.append(rec)
    fam = {fm: dict(clips=len(rs), tracked_to_end=sum(r['tracked_to_end'] for r in rs), success_strict=sum(r['success_strict'] for r in rs))
           for fm in FAMILIES if (rs := [r for r in index if r['family'] == fm])}
    wheel = (dict(max=float(w.max()), p99=float(np.percentile(w, 99)), p50=float(np.percentile(w, 50)))
             if wq and (w := np.concatenate([x.ravel() for x in wq])).size else None)
    max_dz = min(MAX_DZ, 0.25 * rd.init_height)
    max_xy = max(0.35, 0.75 * rd.init_height)
    json.dump(dict(run=os.path.abspath(a.run), ckpt=os.path.abspath(ckpt), robot=robot.name, init_height_m=round(rd.init_height, 4),
                   motion_dir=ctx['mdir'], fps=50, joint_names=list(robot.joint_names), spec_overrides=dict(ctx['ov']),
                   success_rule=f'tracked_to_end and |drot| < {MAX_DROT} deg and ori_end < {MAX_ORI_END} deg and z_max < {max_dz:.4f} m and xy_end < {max_xy:.4f} m',
                   n_clips=C, n_tracked_to_end=sum(r['tracked_to_end'] for r in index),
                   n_success_strict=sum(r['success_strict'] for r in index),
                   pmsm_max_env=round(max(r['max_pmsm_env'] for r in index), 4) if index else 0.0,
                   max_self_pen_mm=round(max(r['max_self_pen_mm'] for r in index), 3) if index else 0.0,
                   by_family=fam, wheel_speed_rad_s=wheel, clips=index),
              open(os.path.join(out_dir, 'index.json'), 'w'), indent=1)
    print(f"{C} clips -> {out_dir}: strict {sum(r['success_strict'] for r in index)}/{C}")


def _cmd_record(a):
    import torch
    from anyflip.mimic.mdp.mdp import MAX_STEP_REWARD
    torch.backends.cuda.matmul.allow_tf32 = True; dev, clips = 'cuda:0', list(dict.fromkeys(a.clips))
    ctx = load_eval_context(os.path.dirname(os.path.abspath(a.ckpt)), dev, robot_name=a.robot, clips_filter=clips)
    robot, motion, mdp = ctx['robot'], ctx['motion'], ctx['mdp']
    C = len(clips); R = -(-a.min_worlds // C); N = C * R; clip_of = torch.arange(N, device=dev) % C
    tr, fail_f, ret = _rollout_clips(a.ckpt, robot, motion, mdp, dev, n_worlds=N, clip_of=clip_of, rec_slice=slice(0, C))
    allf = torch.arange(motion.num_frames, device=dev)
    norm = (ret / ((motion.clip_len[clip_of] - 1).float() * MAX_STEP_REWARD)).view(R, C).cpu().numpy()
    np.savez_compressed(a.out, names=np.array(clips), root_p=tr['p'], root_quat=tr['quat'], q=tr['q'], qd=tr['qd'],
                        f=tr['f'], alive=tr['alive'], ref_root_p=motion.root_p.cpu().numpy(),
                        ref_root_R=motion.root_R[allf].cpu().numpy(), ref_q=motion.q[allf].cpu().numpy(),
                        clip_start=motion.clip_start.cpu().numpy(), clip_len=motion.clip_len.cpu().numpy(),
                        rep_fail_f=fail_f.view(R, C).cpu().numpy(), rep_norm=norm, ckpt=np.array(a.ckpt))
    print(f'{C} clips x {R} replicas = {N} worlds; wrote {a.out}')


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('avg')
    for k in ('--run_dir', '--ckpts', '--out_dir'): p.add_argument(k, required=True)
    p = sub.add_parser('summary'); p.add_argument('run_dir'); p.add_argument('--tag', default='all')
    p = sub.add_parser('strict'); p.add_argument('traj'); p.add_argument('--wheels', type=int, nargs='*', default=None)
    p = sub.add_parser('eval')
    for nm, kw in (('--run_dir', dict(required=True)), ('--robot', dict(default=None)), ('--tag', dict(required=True)),
                   ('--ckpts', dict(default=None)), ('--group', dict(type=int, default=1)), ('--worlds', dict(type=int, default=0)),
                   ('--danger', dict(action='store_true')), ('--fp32', dict(action='store_true'))): p.add_argument(nm, **kw)
    p = sub.add_parser('rollouts'); p.add_argument('run'); p.add_argument('--motions', default=None); p.add_argument('--ckpt', default=None)
    p.add_argument('--out', default=None); p.add_argument('--spec', nargs='*', default=[]); p.add_argument('--fp32', action='store_true')
    p = sub.add_parser('select-best'); p.add_argument('run'); p.add_argument('--motions', default=None); p.add_argument('--top', type=int, default=8)
    p.add_argument('--spec', nargs='*', default=[]); p.add_argument('--fp32', action='store_true')
    p = sub.add_parser('record'); p.add_argument('--ckpt', required=True); p.add_argument('--clips', nargs='+', required=True)
    p.add_argument('--out', required=True); p.add_argument('--robot', default=None); p.add_argument('--min_worlds', type=int, default=2048)
    a = ap.parse_args()
    {'avg': _cmd_avg, 'summary': _cmd_summary, 'strict': _cmd_strict, 'eval': _cmd_eval, 'rollouts': _cmd_rollouts, 'select-best': _cmd_select_best, 'record': _cmd_record}[a.cmd](a)


if __name__ == '__main__':
    main()
