"""Unified Stage-2 BlinkMimic 2 Differentiable World-Model BPTT trainer & evaluator for AnyTask.

Generalizes the BlinkMimic 2 (SuperMimic-based) differentiable world-model paradigm to 3D terrain, apparatus,
and multi-body arenas:
  1. Collect real transitions from batched MuJoCo-Warp arenas (with friction, mass, PD-gain, and 0-20 ms full-command
     delay DR, physical 4-quadrant PMSM voltage-speed clipping, and non-adjacent self-collision).
  2. Fit semi-implicit residual ``WorldModel`` over multi-step rollout windows (``wm_window=8``).
  3. Unroll ``Policy`` (``hist=4``) through the frozen ``WorldModel`` + exact differentiable ``DiffFK`` + ``SceneMDP``
     (``horizon`` auto-selected in ``[32, 64]``) with observation noise and update ``Policy`` via analytic BPTT gradients + EMA target, plus ``Critic`` GAE.
  4. Evaluate nominal tracking + independent held-out DR robustness (``randomize=True, obs_noise=0.01``), export
     standalone FP32 ONNX, and run pure CPU MuJoCo + ONNX Runtime closed-loop audit (tracking, PMSM, self-col).

    python -m anytask.mimic.track wallflip webster poles
    python -m anytask.mimic.track all --max-iters 600
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from anytask.registry import TASKS
from anytask.robots import ROOT

from . import wm as wm_mod
from .reference import CACHE_DIR, CONTROL_DT, build_reference
from .sim import TrackingEnv
from .wm import Critic, MuonAdam, Policy, ReplayBuffer, SceneMDP, WorldModel, actor_objective

BENCH_DIR = ROOT / 'outputs' / 'anytask' / 'benchmarks'

DEFAULT_MAX_ITERS = 16000


def _auto_horizon(ref, *, h_min: int = 32, h_max: int = 64, pad: int = 12) -> int:
    """Derive BPTT horizon from the longest ballistic / unpinned span in ``ref`` (zero task-name coupling)."""
    best = 0
    if ref.grips:
        any_on = np.any([np.asarray(g['active'], bool) for g in ref.grips], axis=0)
        on_idx = np.where(any_on)[0]
        if len(on_idx) >= 2:
            cur = 0
            for v in any_on[on_idx[0]:on_idx[-1] + 1]:
                cur = 0 if v else cur + 1
                best = max(best, cur)
    for va in ref.root_vadr:
        az = np.diff(ref.qvel[:, va + 2]) / CONTROL_DT
        cur = 0
        for v in (np.abs(az + 9.81) < 2.0):
            cur = cur + 1 if v else 0
            best = max(best, cur)
    return int(np.clip(best + pad, h_min, h_max))


@torch.no_grad()
def evaluate_policy(eval_env: TrackingEnv, pi: Policy | None, *, n_robust: int = 16,
                    init_noise: float = 0.05, seed: int = 123, all_robust: bool = False) -> dict:
    """Evaluate tracking: nominal (env 0) + perturbed envs, or all envs under held-out DR when ``all_robust=True``."""
    env = eval_env
    n_eval = env.N
    n_rob = n_eval if all_robust else min(int(n_robust), max(0, n_eval - 1))
    rob_sl = slice(0, n_rob) if all_robust else slice(1, 1 + n_rob)
    H = pi.hist if pi is not None else 1
    env.stream.wait_stream(torch.cuda.current_stream(env.dev))
    with torch.cuda.stream(env.stream):
        env.reset_envs(torch.ones(n_eval, dtype=torch.bool, device=env.dev),
                       frames=torch.zeros(n_eval, dtype=torch.long, device=env.dev))
        if n_rob > 0 and init_noise > 0:
            gen = torch.Generator(device=env.dev).manual_seed(seed + 17)
            env.qpos[rob_sl, env.a_qadr] += init_noise * (2 * torch.rand(n_rob, env.nu, device=env.dev, generator=gen) - 1)
            env.qvel[rob_sl, env.a_vadr] += 2 * init_noise * (2 * torch.rand(n_rob, env.nu, device=env.dev, generator=gen) - 1)
            for a in env.root_v:
                env.qvel[rob_sl, a:a + 6] += 0.08 * (2 * torch.rand(n_rob, 6, device=env.dev, generator=gen) - 1)
        env.wp.capture_launch(env.g_fwd, stream=env.wp_stream)
        if env.ng:
            env._grip_latch()
            env.grip_force_log.zero_()
        obs = env._obs()
    env.stream.synchronize()

    obs_hist = obs.unsqueeze(1).repeat(1, H, 1)
    alive = torch.ones(n_eval, dtype=torch.bool, device=env.dev)
    steps = torch.zeros(n_eval, dtype=torch.long, device=env.dev)
    pos_hist, ori_hist, j_hist, b_hist = [], [], [], []
    zero_a = torch.zeros(n_eval, env.nu, device=env.dev)
    L = env.Tn - 1
    for _ in range(L):
        act = zero_a if pi is None else pi.act(obs_hist.flatten(1))
        obs, _, _, term, info = env.step(act)
        obs_hist = torch.cat((obs_hist[:, 1:], obs.unsqueeze(1)), 1)
        e = info['err']
        if bool(alive[0]):
            pos_hist.append(float(e['pos'][0]))
            ori_hist.append(math.degrees(float(e['ori'][0])))
            j_hist.append(float(e['jrmse'][0]))
            b_hist.append(float(e['body_mean'][0]))
        steps = steps + alive.long()
        alive = alive & (~term)
        if not bool(alive.any()):
            break

    s0 = int(steps[0])
    tracked_full = bool(alive[0]) and s0 >= L
    comp_pct = round(100.0 * s0 / max(L, 1), 2)
    rob_pct = round(100.0 * float(alive[rob_sl].float().mean()), 1) if n_rob > 0 else (100.0 if tracked_full else 0.0)
    peak_grip = float(env.grip_force_log[0].max()) if env.ng else 0.0
    return dict(
        tracked_full=tracked_full, steps=s0, total_steps=L,
        completion_pct=comp_pct, robust_success_pct=rob_pct,
        mean_pos_err_m=round(float(np.mean(pos_hist)) if pos_hist else 9.99, 4),
        max_pos_err_m=round(float(np.max(pos_hist)) if pos_hist else 9.99, 4),
        mean_ori_err_deg=round(float(np.mean(ori_hist)) if ori_hist else 180.0, 2),
        mean_joint_rmse_rad=round(float(np.mean(j_hist)) if j_hist else 9.99, 4),
        mean_body_err_m=round(float(np.mean(b_hist)) if b_hist else 9.99, 4),
        peak_grip_force_n=round(peak_grip, 2),
        dt_s=CONTROL_DT,
    )


def _score(ev: dict) -> tuple:
    rob_bucket = int(ev['robust_success_pct'] // 10) if ev['tracked_full'] else 0
    err = ev['mean_pos_err_m'] + 0.005 * ev['mean_ori_err_deg']
    return (1 if ev['tracked_full'] else 0, round(ev['completion_pct'], 1),
            rob_bucket, -round(err, 4), round(ev['robust_success_pct'], 1))


def _set_req_grad(m: nn.Module, flag: bool):
    for p in m.parameters():
        p.requires_grad_(flag)


@torch.no_grad()
def _ema_update(pi_avg: Policy, pi: Policy, decay: float):
    for p_t, p_s in zip(pi_avg.parameters(), pi.parameters()):
        p_t.lerp_(p_s, 1.0 - decay)
    for b_t, b_s in zip(pi_avg.buffers(), pi.buffers()):
        b_t.copy_(b_s)


def train_mimic_task(task: str, *, num_envs: int = 2048, horizon: int | None = None, wm_window: int = 8,
                     wm_batches: int = 5, wm_batch: int = 2048, pi_batch: int = 2048,
                     buffer_steps: int = 512, warmup_steps: int = 48, collect_steps: int = 1,
                     max_iters: int | None = None, eval_every: int = 200, min_iters: int = 600,
                     patience: int = 3, lr: float = 4e-4, gamma: float = 0.99, lam: float = 0.95,
                     pi_ema: float = 0.995, action_noise: float = 0.10, fail_penalty: float = 0.5,
                     hist: int = 4, pi_hidden: tuple[int, ...] = (1024, 512, 256),
                     device: str = 'cuda:0', seed: int = 0, export_web: bool = True,
                     output_dir: str | Path | None = None, cache_reference: bool = True,
                     update_benchmarks: bool = True, resume: bool = False) -> dict:
    """Train a BlinkMimic 2 Differentiable World-Model BPTT policy on one AnyTask 3D arena."""
    t_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)
    np.random.seed(seed)
    ref = build_reference(task, cache=cache_reference)
    horizon = int(_auto_horizon(ref) if horizon is None else horizon)
    iters_cap = int(max_iters or DEFAULT_MAX_ITERS)
    if ref.qpos.shape[1] >= 60:
        num_envs = min(num_envs, 1024)

    out_dir = Path(output_dir) if output_dir is not None else CACHE_DIR / task
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n=== [AnyTask BlinkMimic2-WM] {task} ({TASKS[task].domain}, {TASKS[task].robot}) '
          f'T={ref.n} ({ref.meta["duration_s"]:.2f}s) nq={ref.qpos.shape[1]} nu={ref.tau_ff.shape[1]} '
          f'grips={len(ref.grips)} envs={num_envs} H={horizon} W={wm_window} max_iters={iters_cap} ===', flush=True)

    if any(g.get('kind') == 'tether' for g in ref.grips):
        physics_dt, decimation, grip_k, grip_c, grip_fmax_mg = 0.002, 10, 5000.0, 90.0, 3.5
    else:
        physics_dt, decimation, grip_k, grip_c, grip_fmax_mg = 0.005, 4, 8000.0, 150.0, 3.5
    env_kw = dict(physics_dt=physics_dt, decimation=decimation, grip_k=grip_k, grip_c=grip_c, grip_fmax_mg=grip_fmax_mg)

    eval_env = TrackingEnv(ref, num_envs=17, device=device, train=False, randomize=False,
                           seed=seed, obs_noise=0.0, init_noise=0.0, **env_kw)
    pd_eval = evaluate_policy(eval_env, None, n_robust=0, seed=seed)
    print(f'  [PD+FF baseline] full={pd_eval["tracked_full"]} comp={pd_eval["completion_pct"]:.1f}% '
          f'pos={pd_eval["mean_pos_err_m"]:.4f}m ori={pd_eval["mean_ori_err_deg"]:.2f}deg', flush=True)

    env = TrackingEnv(ref, num_envs=num_envs, device=device, train=True, randomize=True, seed=seed,
                      init_noise=0.03, **env_kw)
    exam_target = env.n_exam
    phase1_iter = min(1000, max(200, iters_cap // 4))
    env.n_exam = 0  # Phase 0: uniform full-trajectory coverage before frontier focus
    dev = env.dev
    use_cuda = dev.type == 'cuda'
    prev_amp = wm_mod.AMP_DTYPE
    wm_mod.AMP_DTYPE = torch.bfloat16 if use_cuda else None
    try:
        mdp = SceneMDP(env)
        has_grips = env.ng > 0
        wm_kw = dict(r_base_ctrl=env.r_base_ctrl, act_scale=env.act_scale)
        if has_grips:
            from .wm import DiffFK
            g_ids = list(dict.fromkeys([int(b) for b in env.g_body.tolist()] +
                                       [int(b) for b in env.g_anchor_body_ref.unique().tolist() if int(b) > 0]))
            wm_grip_fk = DiffFK(env.m, np.asarray(g_ids, int), dev)
            wm_kw.update(grip_fk=wm_grip_fk, g_body=env.g_body, g_local=env.g_local,
                         g_kind_tether=env.g_kind_tether, g_anchor_world=env.g_anchor_world, g_len=env.g_len)
        wm = WorldModel(env.m, env.nu, env.xi_dim, env.Tn, hidden=(1024, 1024, 1024), dt=CONTROL_DT, **wm_kw).to(dev)
        pi = Policy(env.obs_dim, env.nu, hidden=pi_hidden, hist=hist).to(dev)
        critic = Critic(wm.feat_dim + env.obs_dim + env.xi_dim, hidden=(512, 256)).to(dev)
        resumed = False
        wm_warmup_iters = 0
        if resume and (out_dir / 'mimic_policy.pt').is_file():
            prev_ck = torch.load(out_dir / 'mimic_policy.pt', map_location=dev, weights_only=False)
            if (prev_ck.get('obs_dim') == env.obs_dim and prev_ck.get('act_dim') == env.nu
                    and prev_ck.get('hist') == hist and tuple(prev_ck.get('hidden', ())) == tuple(pi_hidden)):
                pi.load_state_dict(prev_ck['model'])
                resumed = True
                phase1_iter = 0
                env.n_exam = exam_target
                if 'wm_model' in prev_ck and 'critic_model' in prev_ck:
                    try:
                        wm.load_state_dict(prev_ck['wm_model'])
                        critic.load_state_dict(prev_ck['critic_model'])
                        wm_warmup_iters = 20
                    except (RuntimeError, KeyError, ValueError):
                        wm_warmup_iters = 400
                else:
                    wm_warmup_iters = 400
                print(f'  [resume] loaded {out_dir / "mimic_policy.pt"} (prev best_iter={prev_ck.get("best_iter")}, wm_warmup={wm_warmup_iters})', flush=True)
        pi_avg = copy.deepcopy(pi).eval()
        buf = ReplayBuffer(buffer_steps, num_envs, wm.state_dim, env.nu, env.xi_dim, dev, ng=env.ng)
        bptt_obs_noise = float(env.obs_noise)

        opt_wm = MuonAdam(wm, [wm.net], lr=lr, betas=(0.9, 0.999), fused=use_cuda)
        opt_pi = MuonAdam(pi, [pi.net], lr=lr * 1.6, betas=(0.9, 0.95), fused=use_cuda)
        opt_v = torch.optim.AdamW(critic.parameters(), lr=lr, fused=use_cuda)

        err_floor = torch.cat((torch.full((wm.nv,), 3e-3, device=dev), torch.full((wm.nv,), 3e-2, device=dev)))
        vmax = ((1.50 if has_grips else 1.20) * CONTROL_DT) / (1.0 - gamma)

        if has_grips:
            def _wm_loss_fn(s_w, s1_w, a_w, ap0, f_w, xi_w, mask_w, gon_w, gab_w, gal_w):
                s_cur, ap_cur = s_w[:, 0], ap0
                loss_acc = torch.zeros((), device=dev)
                denom = torch.maximum(wm.inc_norm.std(), err_floor)
                for k in range(wm_window):
                    s_cur = wm.step(s_cur, a_w[:, k], ap_cur, f_w[:, k], xi_w[:, k],
                                    g_on=gon_w[:, k], g_anc_body=gab_w[:, k], g_anc_local=gal_w[:, k])
                    ap_cur = a_w[:, k]
                    err = (wm.increments(s1_w[:, k], s_cur) / denom).pow(2).mean(-1)
                    loss_acc = loss_acc + (err * mask_w[:, k]).sum() / wm_batch
                return loss_acc / wm_window

            def _imag_step_fn(s_cur, oh_cur, ap_cur, f_cur, xi_n, g_on, g_ab, g_al):
                a_raw = pi(oh_cur.flatten(1))
                a_t = a_raw.clamp(-4.0, 4.0)
                s_nxt = wm.step(s_cur, a_t, ap_cur, f_cur, xi_n, g_on=g_on, g_anc_body=g_ab, g_anc_local=g_al)
                f_nxt = (f_cur + 1).clamp(max=env.Tn - 1)
                xb_nxt, all_p, all_R = mdp.fk.forward_all(s_nxt[..., :mdp.nq])
                g_on_n, g_ab_n, g_al_n = mdp.latch_grips(s_nxt, f_nxt, g_on, g_ab, g_al, fk_poses=(all_p, all_R))
                r_t, d_t = mdp.reward_and_soft_term(s_nxt, f_nxt, a_t, ap_cur, xb=xb_nxt, fk_poses=(all_p, all_R))
                r_t = ((r_t + 0.15 - 0.05 * (a_raw - a_t).pow(2).mean(-1)).clamp(min=0.0)) * CONTROL_DT
                o_nxt = mdp.obs(s_nxt, f_nxt, a_t, g_on=g_on_n, xb=xb_nxt)
                o_noisy = (o_nxt + bptt_obs_noise * torch.randn_like(o_nxt)).clamp(-100.0, 100.0) if bptt_obs_noise > 0 else o_nxt
                oh_nxt = torch.cat((oh_cur[:, 1:], o_noisy.unsqueeze(1)), 1) if hist > 1 else o_noisy.unsqueeze(1)
                return s_nxt, oh_nxt, o_nxt, a_t, r_t, d_t, f_nxt, g_on_n, g_ab_n, g_al_n

            _obs_init_fn = lambda s, f, ap, gon: mdp.obs(s, f, ap, g_on=gon)
            _norm_data_fn = lambda s0, s1, a, ap, f0, xn, gon, gab, gal: (
                wm.inputs(s0, a, ap, f0, xn, g_on=gon, g_anc_body=gab, g_anc_local=gal),
                wm.targets(s0, s1), wm.increments(s0, s1),
            )
        else:
            def _wm_loss_fn(s_w, s1_w, a_w, ap0, f_w, xi_w, mask_w):
                s_cur, ap_cur = s_w[:, 0], ap0
                loss_acc = torch.zeros((), device=dev)
                denom = torch.maximum(wm.inc_norm.std(), err_floor)
                for k in range(wm_window):
                    s_cur = wm.step(s_cur, a_w[:, k], ap_cur, f_w[:, k], xi_w[:, k])
                    ap_cur = a_w[:, k]
                    err = (wm.increments(s1_w[:, k], s_cur) / denom).pow(2).mean(-1)
                    loss_acc = loss_acc + (err * mask_w[:, k]).sum() / wm_batch
                return loss_acc / wm_window

            def _imag_step_fn(s_cur, oh_cur, ap_cur, f_cur, xi_n):
                a_raw = pi(oh_cur.flatten(1))
                a_t = a_raw.clamp(-4.0, 4.0)
                s_nxt = wm.step(s_cur, a_t, ap_cur, f_cur, xi_n)
                f_nxt = (f_cur + 1).clamp(max=env.Tn - 1)
                xb_nxt = mdp.fk(s_nxt[..., :mdp.nq])
                r_t, d_t = mdp.reward_and_soft_term(s_nxt, f_nxt, a_t, ap_cur, xb=xb_nxt)
                r_t = ((r_t + 0.15 - 0.05 * (a_raw - a_t).pow(2).mean(-1)).clamp(min=0.0)) * CONTROL_DT
                o_nxt = mdp.obs(s_nxt, f_nxt, a_t, xb=xb_nxt)
                o_noisy = (o_nxt + bptt_obs_noise * torch.randn_like(o_nxt)).clamp(-100.0, 100.0) if bptt_obs_noise > 0 else o_nxt
                oh_nxt = torch.cat((oh_cur[:, 1:], o_noisy.unsqueeze(1)), 1) if hist > 1 else o_noisy.unsqueeze(1)
                return s_nxt, oh_nxt, o_nxt, a_t, r_t, d_t, f_nxt

            _obs_init_fn = lambda s, f, ap: mdp.obs(s, f, ap)
            _norm_data_fn = lambda s0, s1, a, ap, f0, xn: (
                wm.inputs(s0, a, ap, f0, xn), wm.targets(s0, s1), wm.increments(s0, s1),
            )

        def _gae_fn(V_all, rd_det, dn_det):
            R, targs = V_all[-1], []
            for t in range(horizon - 1, -1, -1):
                R = rd_det[t] + gamma * (1.0 - dn_det[t]) * ((1.0 - lam) * V_all[t + 1] + lam * R)
                targs.append(R)
            return torch.stack(targs[::-1]).clamp(max=vmax)

        def _critic_loss_fn(x, y):
            return ((critic(x) - y) ** 2).mean()

        if use_cuda:
            wm_loss_c = torch.compile(_wm_loss_fn)
            imag_step_c = torch.compile(_imag_step_fn)
            gae_c = torch.compile(_gae_fn)
            critic_loss_c = torch.compile(_critic_loss_fn)
            obs_init_c = torch.compile(_obs_init_fn)
            state_feat_c = torch.compile(wm.state_features)
            norm_data_c = torch.compile(_norm_data_fn)
        else:
            wm_loss_c, imag_step_c, gae_c, critic_loss_c = _wm_loss_fn, _imag_step_fn, _gae_fn, _critic_loss_fn
            obs_init_c, state_feat_c, norm_data_c = _obs_init_fn, wm.state_features, _norm_data_fn

        obs = env.reset_all()
        obs_hist = obs.unsqueeze(1).repeat(1, hist, 1)
        sim_steps = 0

        @torch.no_grad()
        def collect(n_steps: int):
            nonlocal obs, obs_hist, sim_steps
            for _ in range(n_steps):
                obs_hist = torch.where(
                    (env.ep_len == 0)[:, None, None],
                    obs.unsqueeze(1).expand_as(obs_hist),
                    torch.cat((obs_hist[:, 1:], obs.unsqueeze(1)), 1) if hist > 1 else obs.unsqueeze(1),
                )
                oh_flat = obs_hist.flatten(1)
                pi.obs_norm.update(oh_flat)
                act = (pi.act(oh_flat) + action_noise * torch.randn(num_envs, env.nu, device=dev)).clamp(-4.0, 4.0)
                obs, _, done, _, info = env.step(act)
                cut = done | info['bad']
                tr = dict(s=info['s'], s1=info['s1'], a=info['a'], a_prev=info['a_prev'],
                          xi=info['xi'], f=info['f0'], ep_step=info['ep_step'], cut=cut, bad=info['bad'])
                if has_grips:
                    tr['g_on'], tr['g_anc_body'], tr['g_anc_local'] = info['g_on'], info['g_anc_body'], info['g_anc_local']
                buf.add(tr)
                ok = ~info['bad']
                if bool(ok.any()):
                    s0, s1 = info['s'][ok], info['s1'][ok]
                    xi_n = env.normalize_xi(info['xi'][ok])
                    if has_grips:
                        w_in, w_out, w_inc = norm_data_c(
                            s0, s1, info['a'][ok], info['a_prev'][ok], info['f0'][ok], xi_n,
                            info['g_on'][ok], info['g_anc_body'][ok], info['g_anc_local'][ok],
                        )
                    else:
                        w_in, w_out, w_inc = norm_data_c(s0, s1, info['a'][ok], info['a_prev'][ok], info['f0'][ok], xi_n)
                    wm.in_norm.update(w_in)
                    wm.out_norm.update(w_out)
                    wm.inc_norm.update(w_inc)
                sim_steps += num_envs

        collect(max(warmup_steps, wm_window + 2))

        best_ev, best_state, best_iter, stable_hits, prev_good_pos = None, None, 0, 0, None
        if resumed:
            init_ev = evaluate_policy(eval_env, pi_avg, n_robust=16, seed=seed)
            best_ev, best_iter = init_ev, 0
            best_state = {k: v.detach().cpu().clone() for k, v in pi_avg.state_dict().items()}
            print(f'  [resume init] full={init_ev["tracked_full"]} comp={init_ev["completion_pct"]:5.1f}% '
                  f'rob={init_ev["robust_success_pct"]:5.1f}% pos={init_ev["mean_pos_err_m"]:.4f}m ori={init_ev["mean_ori_err_deg"]:.2f}deg', flush=True)
        final_iter, last_wm_loss, history = 0, float('nan'), []

        for it in range(1, iters_cap + 1):
            final_iter = it
            if it == phase1_iter:
                env.n_exam = exam_target
            cur_fp = 0.0 if it < phase1_iter else fail_penalty
            cos = 0.5 * (1.0 + math.cos(math.pi * (it - 1) / max(iters_cap, 1)))
            cur_lr = lr * (0.08 + 0.92 * cos)
            opt_wm.set_lr(max(cur_lr, 0.3 * lr))
            opt_pi.set_lr(cur_lr * (0.6 if resumed else 1.6))
            for g in opt_v.param_groups:
                g['lr'] = max(cur_lr, 0.3 * lr)

            collect(collect_steps)

            # 1. Fit semi-implicit world model on multi-step rollout windows
            wm_losses = []
            for _ in range(wm_batches):
                w = buf.sample_windows(wm_batch, wm_window)
                if has_grips:
                    wm_loss = wm_loss_c(w['s'], w['s1'], w['a'], w['a_prev'][:, 0], w['f'],
                                        env.normalize_xi(w['xi']), w['mask'],
                                        w['g_on'], w['g_anc_body'], w['g_anc_local'])
                else:
                    wm_loss = wm_loss_c(w['s'], w['s1'], w['a'], w['a_prev'][:, 0], w['f'],
                                        env.normalize_xi(w['xi']), w['mask'])
                opt_wm.zero_grad()
                wm_loss.backward()
                wm_gn = nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
                if torch.isfinite(wm_loss) and torch.isfinite(wm_gn):
                    opt_wm.step()
                    wm_losses.append(float(wm_loss.detach()))
            last_wm_loss = float(np.mean(wm_losses)) if wm_losses else float('nan')

            # 2. Analytic BPTT policy update through frozen WorldModel + DiffFK + SceneMDP
            if hist > 1:
                st, h_st = buf.sample_starts(pi_batch, horizon, env.Tn, hist=hist)
            else:
                st, h_st = buf.sample_starts(pi_batch, horizon, env.Tn, hist=1), None
            s_t, a_prev, xi, f_t = st['s'], st['a_prev'], st['xi'], st['f']
            xi_n = env.normalize_xi(xi)
            _set_req_grad(wm, False)
            _set_req_grad(critic, False)
            rews_l, dones_l, obs_l, states_l = [], [], [], [s_t.detach()]
            with torch.no_grad():
                if hist > 1:
                    if has_grips:
                        oh_clean = obs_init_c(h_st['s'].flatten(0, 1), h_st['f'].flatten(0, 1),
                                              h_st['a_prev'].flatten(0, 1), h_st['g_on'].flatten(0, 1)).view(pi_batch, hist, env.obs_dim)
                    else:
                        oh_clean = obs_init_c(h_st['s'].flatten(0, 1), h_st['f'].flatten(0, 1),
                                              h_st['a_prev'].flatten(0, 1)).view(pi_batch, hist, env.obs_dim)
                else:
                    if has_grips:
                        oh_clean = obs_init_c(s_t, f_t, a_prev, st['g_on']).unsqueeze(1)
                    else:
                        oh_clean = obs_init_c(s_t, f_t, a_prev).unsqueeze(1)
                o_t = oh_clean[:, -1]
                oh_t = (oh_clean + bptt_obs_noise * torch.randn_like(oh_clean)).clamp(-100.0, 100.0) if bptt_obs_noise > 0 else oh_clean
            if has_grips:
                g_on, g_ab, g_al = st['g_on'], st['g_anc_body'], st['g_anc_local']
            obs_l.append(o_t.detach())
            for _ in range(horizon):
                if has_grips:
                    s_t, oh_t, o_t, a_prev, r_t, d_t, f_t, g_on, g_ab, g_al = imag_step_c(
                        s_t, oh_t, a_prev, f_t, xi_n, g_on, g_ab, g_al)
                else:
                    s_t, oh_t, o_t, a_prev, r_t, d_t, f_t = imag_step_c(s_t, oh_t, a_prev, f_t, xi_n)
                rews_l.append(r_t)
                dones_l.append(d_t)
                states_l.append(s_t.detach())
                obs_l.append(o_t.detach())
            rews, dones = torch.stack(rews_l), torch.stack(dones_l)
            rews_actor = rews - cur_fp * dones if cur_fp > 0.0 else rews
            v_boot = critic(torch.cat((state_feat_c(s_t), o_t, xi_n), -1)).clamp(max=vmax)
            J_val, _, surv = actor_objective(rews_actor, dones, v_boot, gamma)
            pi_loss = -J_val.mean()
            if it > wm_warmup_iters:
                opt_pi.zero_grad()
                pi_loss.backward()
                gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0)
                nn.utils.clip_grad_value_(pi.parameters(), 0.1)
                if torch.isfinite(gn):
                    opt_pi.step()
                    _ema_update(pi_avg, pi, pi_ema if (resumed or it > 1) else 0.0)
            else:
                gn = torch.zeros((), device=dev)
            _set_req_grad(wm, True)
            _set_req_grad(critic, True)

            # 3. Critic GAE update on imagined rollout
            with torch.no_grad():
                S_all = torch.stack(states_l)
                O_all = torch.stack(obs_l)
                X_all = torch.cat((state_feat_c(S_all), O_all, xi_n.unsqueeze(0).expand(horizon + 1, -1, -1)), -1)
                critic.norm.update(X_all)
                V_all = critic(X_all).clamp(max=vmax)
                targets = gae_c(V_all, rews.detach(), dones.detach())
            Xf, Yf = X_all[:-1].reshape(-1, X_all.shape[-1]), targets.reshape(-1)
            mb = max(Xf.shape[0] // 4, 1)
            for _ in range(4):
                perm = torch.randperm(Xf.shape[0], device=dev)
                for k in range(0, Xf.shape[0], mb):
                    idx = perm[k:k + mb]
                    v_loss = critic_loss_c(Xf[idx], Yf[idx])
                    opt_v.zero_grad(set_to_none=True)
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    opt_v.step()

            if it % eval_every == 0 or it == iters_cap:
                ev_avg = evaluate_policy(eval_env, pi_avg, n_robust=16, seed=seed)
                ev_raw = evaluate_policy(eval_env, pi, n_robust=16, seed=seed)
                if _score(ev_raw) > _score(ev_avg):
                    ev, pick_mod, pick_tag = ev_raw, pi, 'raw'
                else:
                    ev, pick_mod, pick_tag = ev_avg, pi_avg, 'ema'
                dt_el = time.time() - t_start
                imag_r = float(rews.detach().mean()) / CONTROL_DT
                history.append(dict(iter=it, elapsed_s=round(dt_el, 1), wm_loss=(round(last_wm_loss, 5) if np.isfinite(last_wm_loss) else None),
                                    pi_loss=round(float(pi_loss.detach()), 4), imag_rew=round(imag_r, 4),
                                    bptt_grad_norm=float(gn.detach()),
                                    completion_pct=ev['completion_pct'], robust_pct=ev['robust_success_pct'],
                                    pos_err_m=ev['mean_pos_err_m'], ori_err_deg=ev['mean_ori_err_deg'],
                                    tracked_full=ev['tracked_full']))
                print(f'  [it {it:4d}/{iters_cap} {dt_el:5.1f}s {it/max(dt_el,1e-3):4.1f}it/s {pick_tag}] '
                      f'wm={last_wm_loss:.4f} pi={float(pi_loss.detach()):.3f} '
                      f'imag_r={imag_r:.3f} surv={float(surv.detach().mean()):.2f} full={ev["tracked_full"]} '
                      f'comp={ev["completion_pct"]:5.1f}% rob={ev["robust_success_pct"]:5.1f}% '
                      f'pos={ev["mean_pos_err_m"]:.4f}m ori={ev["mean_ori_err_deg"]:5.2f}deg', flush=True)
                if best_ev is None or _score(ev) > _score(best_ev):
                    best_ev, best_iter = ev, it
                    best_state = {k: v.detach().cpu().clone() for k, v in pick_mod.state_dict().items()}

                good = (ev['tracked_full'] and ev['robust_success_pct'] >= 95.0
                        and ev['mean_pos_err_m'] <= 0.045 and ev['mean_ori_err_deg'] <= 6.0)
                if good and it >= min_iters:
                    cur_err = ev['mean_pos_err_m'] + 0.005 * ev['mean_ori_err_deg']
                    stable_hits = (stable_hits + 1) if (prev_good_pos is not None and (prev_good_pos - cur_err) < 0.004) else 1
                    prev_good_pos = min(prev_good_pos, cur_err) if prev_good_pos is not None else cur_err
                    if stable_hits >= patience:
                        print(f'  [early-stop] converged at iter {it} (best={best_iter}, pos={best_ev["mean_pos_err_m"]:.4f}m, ori={best_ev["mean_ori_err_deg"]:.2f}deg)', flush=True)
                        break
                else:
                    stable_hits = 0

        train_s = round(time.time() - t_start, 2)
        obs_dim, act_dim = int(env.obs_dim), int(env.nu)
        wm_state = {k: v.detach().cpu().clone() for k, v in wm.state_dict().items()}
        critic_state = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()}
        del eval_env, env, buf, wm, pi, pi_avg, critic, opt_wm, opt_pi, opt_v, mdp
    finally:
        wm_mod.AMP_DTYPE = prev_amp
        if use_cuda:
            torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()

    # Independent held-out DR robustness evaluation (real DR + obs noise + held-out seed)
    best_pi = Policy(obs_dim, act_dim, hidden=pi_hidden, hist=hist).to(device).eval()
    best_pi.load_state_dict(best_state)
    dr_eval_env = TrackingEnv(ref, num_envs=32, device=device, train=False, randomize=True,
                              seed=seed + 1009, obs_noise=0.01, init_noise=0.0, **env_kw)
    dr_ev = evaluate_policy(dr_eval_env, best_pi, n_robust=32, init_noise=0.05, seed=seed + 1009, all_robust=True)
    del dr_eval_env, best_pi
    gc.collect()
    torch.cuda.empty_cache()
    best_ev = dict(best_ev, sel_robust_pct=best_ev['robust_success_pct'],
                   robust_success_pct=dr_ev['robust_success_pct'])
    print(f'  [Held-out DR eval (32 envs, seed={seed + 1009})] rob={best_ev["robust_success_pct"]:.1f}% '
          f'(sel_rob={best_ev["sel_robust_pct"]:.1f}%)', flush=True)

    ck = dict(
        task=task, algorithm='BlinkMimic2-WM', obs_dim=obs_dim, act_dim=act_dim, hist=hist,
        hidden=pi_hidden, model=best_state, wm_model=wm_state, critic_model=critic_state,
        best_iter=best_iter, final_iter=final_iter,
        train_s=train_s, train_steps=sim_steps, num_envs=num_envs, horizon=horizon, wm_window=wm_window,
        wm_loss=(round(last_wm_loss, 5) if np.isfinite(last_wm_loss) else None), eval=best_ev, pd_baseline=pd_eval,
        physics_dt=physics_dt, decimation=decimation, grip_k=grip_k, grip_c=grip_c, grip_fmax_mg=grip_fmax_mg,
    )
    torch.save(ck, out_dir / 'mimic_policy.pt')

    cpu_eval = None
    if export_web:
        from .export_web import export_mimic_web
        web_info = export_mimic_web(task, verify=True, output_dir=out_dir)
        cpu_eval = web_info.get('cpu_eval')
        print(f'  [CPU ONNX] full={cpu_eval["tracked_full"]} comp={cpu_eval["completion_pct"]:.1f}% '
              f'pos={cpu_eval["mean_pos_err_m"]:.4f}m pmsm={cpu_eval["max_pmsm_ratio"]:.3f} '
              f'self_pen={cpu_eval["max_self_pen_mm"]:.2f}mm grip={cpu_eval["peak_grip_force_n"]:.1f}N '
              f'onnx={web_info["onnx_mb"]:.2f}MB', flush=True)

    summary = dict(
        task=task, domain=TASKS[task].domain, robot=TASKS[task].robot, algorithm='BlinkMimic2-WM',
        task_success=bool(best_ev['tracked_full'] and (cpu_eval is None or cpu_eval['tracked_full'])),
        tracked_full=bool(best_ev['tracked_full']),
        completion_pct=best_ev['completion_pct'],
        robust_success_pct=best_ev['robust_success_pct'],
        wm_loss=(round(last_wm_loss, 5) if np.isfinite(last_wm_loss) else None),
        mean_pos_err_m=best_ev['mean_pos_err_m'],
        max_pos_err_m=best_ev['max_pos_err_m'],
        mean_ori_err_deg=best_ev['mean_ori_err_deg'],
        mean_joint_rmse_rad=best_ev['mean_joint_rmse_rad'],
        mean_body_err_m=best_ev['mean_body_err_m'],
        peak_grip_force_n=cpu_eval['peak_grip_force_n'] if cpu_eval else best_ev['peak_grip_force_n'],
        max_pmsm_ratio=cpu_eval['max_pmsm_ratio'] if cpu_eval else None,
        max_self_pen_mm=cpu_eval['max_self_pen_mm'] if cpu_eval else None,
        cpu_onnx_tracked_full=bool(cpu_eval['tracked_full']) if cpu_eval else None,
        cpu_onnx_completion_pct=cpu_eval['completion_pct'] if cpu_eval else None,
        cpu_onnx_pos_err_m=cpu_eval['mean_pos_err_m'] if cpu_eval else None,
        cpu_onnx_ori_err_deg=cpu_eval['mean_ori_err_deg'] if cpu_eval else None,
        pd_baseline_tracked_full=bool(pd_eval['tracked_full']),
        pd_baseline_completion_pct=pd_eval['completion_pct'],
        pd_baseline_pos_err_m=pd_eval['mean_pos_err_m'],
        train_s=train_s, train_steps=sim_steps, train_iters=final_iter, best_iter=best_iter,
        num_envs=num_envs, ref_duration_s=round(float(ref.meta['duration_s']), 2),
        n_grips=len(ref.grips), steps=best_ev['steps'], total_steps=best_ev['total_steps'], dt_s=CONTROL_DT,
        history=history,
    )
    (out_dir / 'mimic_eval.json').write_text(json.dumps(summary, indent=2) + '\n')
    if update_benchmarks:
        update_rl_benchmarks()
    return summary


def update_rl_benchmarks() -> dict:
    """Aggregate all trained BlinkMimic 2 policies into outputs/anytask/benchmarks/."""
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in TASKS:
        mp = CACHE_DIR / t / 'mimic_eval.json'
        if mp.is_file():
            rows.append(json.loads(mp.read_text()))
    n_ok = sum(1 for r in rows if r.get('tracked_full'))
    n_cpu = sum(1 for r in rows if r.get('cpu_onnx_tracked_full'))
    summary = dict(
        paradigm='BlinkMimic 2 Differentiable World-Model BPTT',
        n_tasks_total=len(TASKS), n_mimic_trained=len(rows),
        n_mimic_gpu_pass=n_ok, n_mimic_cpu_onnx_pass=n_cpu,
        total_mimic_train_s=round(sum(float(r.get('train_s', 0)) for r in rows), 1),
        tasks={r['task']: {k: v for k, v in r.items() if k != 'history'} for r in rows},
    )
    (BENCH_DIR / 'anytask_rl_bench.json').write_text(json.dumps(summary, indent=2) + '\n')
    cols = [
        'task', 'domain', 'robot', 'algorithm', 'task_success', 'tracked_full', 'completion_pct',
        'robust_success_pct', 'wm_loss', 'mean_pos_err_m', 'max_pos_err_m', 'mean_ori_err_deg',
        'mean_joint_rmse_rad', 'mean_body_err_m', 'max_pmsm_ratio', 'max_self_pen_mm', 'peak_grip_force_n',
        'cpu_onnx_tracked_full', 'cpu_onnx_pos_err_m', 'pd_baseline_tracked_full',
        'pd_baseline_completion_pct', 'pd_baseline_pos_err_m', 'train_s', 'train_steps',
        'train_iters', 'best_iter', 'num_envs', 'ref_duration_s', 'n_grips',
    ]
    with (BENCH_DIR / 'anytask_rl_tasks.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description='Train BlinkMimic 2 World-Model BPTT policies for AnyTask')
    ap.add_argument('tasks', nargs='+', help='Task names or "all" / "parkour" / "apparatus" / "multibody"')
    ap.add_argument('--num-envs', type=int, default=2048)
    ap.add_argument('--horizon', type=int, default=None, help='BPTT rollout horizon (default: auto from ballistic span in [32, 64])')
    ap.add_argument('--wm-window', type=int, default=8)
    ap.add_argument('--hist', type=int, default=4)
    ap.add_argument('--max-iters', type=int, default=None)
    ap.add_argument('--eval-every', type=int, default=200)
    ap.add_argument('--min-iters', type=int, default=600)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-export', action='store_true')
    ap.add_argument('--out-dir', type=Path, default=None)
    ap.add_argument('--no-reference-cache', action='store_true')
    ap.add_argument('--no-benchmark-update', action='store_true')
    ap.add_argument('--skip-done', action='store_true')
    ap.add_argument('--resume', action='store_true', help='Warm-start policy from existing mimic_policy.pt checkpoint')
    args = ap.parse_args(argv)

    names = []
    for a in args.tasks:
        if a == 'all':
            names.extend(TASKS.keys())
        elif a in ('parkour', 'apparatus', 'multibody'):
            names.extend(k for k, v in TASKS.items() if v.domain == a)
        elif a in TASKS:
            names.append(a)
        else:
            raise SystemExit(f'Unknown task/domain: {a}')
    for t in list(dict.fromkeys(names)):
        task_out = args.out_dir / t if args.out_dir and len(names) > 1 else args.out_dir
        ev_p = (task_out or CACHE_DIR / t) / 'mimic_eval.json'
        if args.skip_done and ev_p.is_file():
            old = json.loads(ev_p.read_text())
            if old.get('algorithm') == 'BlinkMimic2-WM' and old.get('tracked_full') and old.get('cpu_onnx_tracked_full'):
                print(f'=== [skip] {t} already passed GPU + CPU ONNX ===', flush=True)
                continue
        train_mimic_task(
            t, num_envs=args.num_envs, horizon=args.horizon, wm_window=args.wm_window, hist=args.hist,
            max_iters=args.max_iters, eval_every=args.eval_every, min_iters=args.min_iters,
            seed=args.seed, export_web=not args.no_export,
            output_dir=task_out,
            cache_reference=not args.no_reference_cache,
            update_benchmarks=not args.no_benchmark_update,
            resume=args.resume,
        )


if __name__ == '__main__':
    main()
