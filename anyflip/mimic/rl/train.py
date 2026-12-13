"""BlinkMimic 2 world-model RL training: collect -> fit world model -> BPTT policy & critic with exams and frontier practice."""
from __future__ import annotations
import argparse, json, math, os, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def default_phase(T: int) -> str:
    return (f"0:exam_frac=0,front_share=0,fail_penalty=0,reset_aprev_ref=0,lr_decay_iters=250000,lr_end=0.03,wstream_frac=0;"
            f"2000:exam_frac=0.5,front_share=1,fail_penalty=3,reset_aprev_ref=1,lr_decay_iters={max(2500, int(0.95 * T))},lr_end=0.08;"
            f"3000:exam_frac=0.5,lr_decay_iters={max(3500, int(0.97 * T))},lr_end=0.08,wstream_frac=0.25,critic_epochs=1;4500:exam_frac=0.9")

parser = argparse.ArgumentParser()
for nm, kw in [
    ("--iterations", dict(type=int, default=None)), ("--seed", dict(type=int, default=1)), ("--log_dir", dict(type=str, default=os.path.join(ROOT, "outputs", "mimic", "run"))), ("--resume", dict(type=str, default=None)),
    ("--early_stop_patience", dict(type=int, default=0)), ("--early_stop_min_iters", dict(type=int, default=5000)), ("--early_stop_tol", dict(type=float, default=0.003)),
    ("--ckpt_every", dict(type=int, default=500)), ("--log_every", dict(type=int, default=100)), ("--motion_dir", dict(type=str, default=None)),
    ("--motion_store", dict(type=str, default="fp32", choices=["full", "fp32", "fp16"])), ("--robot", dict(type=str, required=True)),
    ("--amp", dict(type=str, default="bf16", choices=["none", "bf16"])), ("--num_envs", dict(type=int, default=4096)),
    ("--buffer_steps", dict(type=int, default=1000)), ("--warmup_steps", dict(type=int, default=64)), ("--utd", dict(type=float, default=0.4)),
    ("--horizon", dict(type=int, default=32)), ("--goal_frames", dict(type=int, default=10)), ("--hist", dict(type=int, default=10)),
    ("--wm_window", dict(type=int, default=8)), ("--wm_batches", dict(type=int, default=5)), ("--wm_batch", dict(type=int, default=2048)),
    ("--wm_hidden", dict(type=str, default="1024,1024,1024")), ("--wm_mirror", dict(type=float, default=0.5)),
    ("--enc_hidden", dict(type=str, default="2048,1024,512,256")), ("--dec_hidden", dict(type=str, default="2048,1024,512,256")),
    ("--pi_batch", dict(type=int, default=2048)), ("--pi_ref_skip", dict(action=argparse.BooleanOptionalAction, default=True)),
    ("--lr", dict(type=float, default=4e-4)), ("--pi_lr_mult", dict(type=float, default=1.6)), ("--lr_decay_iters", dict(type=int, default=250_000)),
    ("--lr_end", dict(type=float, default=0.03)), ("--wm_lr_floor", dict(type=float, default=0.3)), ("--pi_beta1", dict(type=float, default=0.9)),
    ("--pi_clip_value", dict(type=float, default=0.1)), ("--pi_ema", dict(type=float, default=0.995)), ("--gamma", dict(type=float, default=0.99)),
    ("--lam", dict(type=float, default=0.95)), ("--action_noise", dict(type=float, default=0.1)), ("--critic_epochs", dict(type=int, default=5)),
    ("--critic_minibatches", dict(type=int, default=4)), ("--contact_reward", dict(type=float, default=0.25)), ("--fail_reset", dict(type=float, default=0.3)),
    ("--phase", dict(type=str, default=None)), ("--phase_refill", dict(action=argparse.BooleanOptionalAction, default=True)),
    ("--share_ramp", dict(type=str, default="0.5,0.9,50,0.1")), ("--exam_frac", dict(type=float, default=0.9)), ("--exam_mix", dict(type=str, default="0.35,0.15")),
    ("--exam_s0", dict(type=float, default=0.15)), ("--exam_v", dict(type=float, default=5e-5)), ("--exam_every", dict(type=int, default=250)),
    ("--exam_pre_every", dict(type=int, default=500)), ("--exam_pre_steps", dict(type=int, default=300)), ("--exam_pre_s", dict(type=float, default=0.2)),
    ("--exam_pre_near", dict(type=float, default=0.3)), ("--exam_pre_rot", dict(type=int, default=8)), ("--front_share", dict(type=float, default=1.0)),
    ("--front_win", dict(type=int, default=50)), ("--front_every", dict(type=int, default=50)), ("--start_prac_frac", dict(type=float, default=0.2)),
    ("--fail_penalty", dict(type=float, default=3.0)), ("--pen_horizon_only", dict(action=argparse.BooleanOptionalAction, default=True)),
    ("--reset_aprev_ref", dict(action=argparse.BooleanOptionalAction, default=True)), ("--wstream_frac", dict(type=float, default=0.25)),
    ("--wstream_worlds", dict(type=int, default=8192)), ("--wstream_steps", dict(type=int, default=2)), ("--wstream_burn", dict(type=int, default=300)),
]:
    parser.add_argument(nm, **kw)
args = parser.parse_args()
if args.iterations is None:
    from anyflip import load_spec
    args.iterations = int(load_spec(args.robot).get("mimic", {}).get("iterations", 20000))
if args.phase is None: args.phase = default_phase(args.iterations)

import torch, torch.nn as nn
import anyflip.mimic.mdp.rotations as rotations, anyflip.mimic.rl.networks as networks
from anyflip.mimic.env import TrackingSim, make_sim
from anyflip.mimic.mdp.dr import XiLayout
from anyflip.mimic.mdp.kinematics import Kinematics
from anyflip.mimic.mdp.mdp import MAX_STEP_REWARD, MDP, flatten_state, inv_dim, reward_cfg, unflatten_state
from anyflip.mimic.mdp.mirror import Mirror
from anyflip.mimic.mdp.motion import CONTROL_DT, MotionLib
from anyflip.mimic.rl.buffer import ReplayBuffer
from anyflip.mimic.rl.networks import Critic, Policy, WorldModel, policy_kwargs
from anyflip.mimic.rl.objective import actor_objective
from anyflip.mimic.rl.optim import MuonAdam
from anyflip.mimic.task import get_robot

torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
torch.manual_seed(args.seed); networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
networks.RunningNorm.no_sync = True; rotations.ELEMENTWISE = True; dev = "cuda:0"
os.makedirs(args.log_dir, exist_ok=True); json.dump(vars(args), open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)

robot = get_robot(args.robot); J = robot.num_joints; kin = Kinematics(robot, dev); VEL_IDX = kin.vel_mask.nonzero().flatten()
A_LIM = torch.tensor(robot.action_limit_list(), dtype=torch.float32, device=dev)
motion = MotionLib.load(robot, kin, dev, args.motion_dir, args.motion_store)
print(f"motion library: {motion.merge_tail_bins()} clip-end bins merged, {motion.num_bins} bins", flush=True)
layout = XiLayout(robot, dev); normalize_xi = layout.normalize
mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing, reward_cfg(robot))
K, Hh, HZ = args.goal_frames, args.hist, args.horizon; GOAL_DIM = motion.goal_dim(K)
widths = lambda s: tuple(int(x) for x in s.split(","))
wm = WorldModel(J, layout.dim, hidden=widths(args.wm_hidden), dt=CONTROL_DT, pos_mask=kin.pos_mask).to(dev)
pi = Policy(mdp.obs_dim, GOAL_DIM, J, hist=Hh, enc_hidden=widths(args.enc_hidden), dec_hidden=widths(args.dec_hidden), **policy_kwargs(vars(args), robot)).to(dev)
critic = Critic(inv_dim(J) + mdp.critic_extra + GOAL_DIM).to(dev)

N_EX = int(round(args.exam_frac * args.num_envs))
PH_TYPES = {"exam_frac": float, "front_share": float, "fail_penalty": float, "start_prac_frac": float, "reset_aprev_ref": lambda v: bool(int(v)),
            "lr_decay_iters": int, "lr_end": float, "wstream_frac": float, "critic_epochs": int, "wm_batches": int}
PHASES = sorted(((int(e.split(":")[0]), {k: PH_TYPES[k](v) for k, v in (kv.split("=") for kv in e.split(":")[1].split(",") if kv)}) for e in args.phase.split(";") if e.strip()), key=lambda p: p[0])
PHASE, PH_ITS = bool(PHASES), {p[0] for p in PHASES}
PEN = torch.full((), args.fail_penalty, device=dev) if PHASE else args.fail_penalty
PH_BASE = {k: getattr(args, k) for k in PH_TYPES}
RAMP = tuple(float(x) for x in args.share_ramp.split(",")) if args.share_ramp else None
RAMP_OV: dict = {}

def phase_at(it: int) -> dict:
    cur = dict(PH_BASE)
    for p_it, ov in PHASES:
        if p_it <= it: cur.update(ov)
    if RAMP_OV and cur["exam_frac"] > 0: cur.update(RAMP_OV)
    return cur

VMAX = (MAX_STEP_REWARD + max(args.contact_reward, 0.0) * 2 * CONTROL_DT) / (1 - args.gamma); VCL = torch.zeros(4, device=dev)
opt_wm = MuonAdam(wm, [wm.net], lr=args.lr, betas=(0.9, 0.999), fused=True, capturable=True)
opt_pi = MuonAdam(pi, [pi.enc, pi.dec], lr=args.lr, betas=(args.pi_beta1, 0.95), fused=True, capturable=True)
opt_v = torch.optim.Adam(critic.parameters(), fused=True, capturable=True, lr=torch.tensor(args.lr, device=dev))
NONFINITE = torch.zeros((), dtype=torch.long, device=dev)
pi_avg = torch.optim.swa_utils.AveragedModel(pi, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.pi_ema), use_buffers=True) if args.pi_ema > 0 else None
FEET = [robot.tracked_bodies.index(b) for b in robot.feet]; mdp.feet, mdp.contact_z = FEET, torch.as_tensor(robot.contact_z, device=dev, dtype=torch.float32); motion.set_ref_contact(FEET)
ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2), torch.full((3,), 5e-2), torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(dev)

def _wm_rollout(s, a, a_prev0, xi):
    S, ap, preds = unflatten_state(s[:, 0]), a_prev0, []
    for j in range(args.wm_window):
        S = wm.step(S, a[:, j], ap, normalize_xi(xi[:, j])); ap = a[:, j]; preds.append(S)
    return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))

def _wm_err(S_hat, s1, mask):
    e = (wm.state_error(S_hat, unflatten_state(s1)) / torch.maximum(wm.inc_norm.std(), ERR_FLOOR)).pow(2).mean(-1)
    return (e * mask).sum() / s1.shape[0], e[:, -1]

def _imag_step(S, o_hist, f, xi, xi_n, g, a_prev):
    a_raw = pi(o_hist, g); a = torch.clamp(a_raw, -A_LIM, A_LIM); S1 = wm.step(S, a, a_prev, xi_n); f1 = f + 1
    return S1, a, a_raw, torch.cat((o_hist[:, 1:], mdp.add_noise(mdp.obs(S1, a, xi, f1)).unsqueeze(1)), 1), f1, motion.goal(f1, K)

def _gae_targets(V, rews, dones):
    R, targets = V[-1], []
    for t in range(HZ - 1, -1, -1): R = rews[t] + args.gamma * (1 - dones[t]) * ((1 - args.lam) * V[t + 1] + args.lam * R); targets.append(R)
    return torch.stack(targets[::-1])

wm_rollout, wm_err, imag_step, gae_targets_c = (torch.compile(fn) for fn in (_wm_rollout, _wm_err, _imag_step, _gae_targets))
reward_term = torch.compile(lambda S, f, a, ap: (mdp.reward(S, f, a, ap, w_contact=args.contact_reward), mdp.soft_termination(S, f, scale=1.0)))
critic_input_c = torch.compile(lambda S, f, xn, g: torch.cat((mdp.critic_features(S, f, xn), g), -1))
wm_norm_data_c = torch.compile(lambda S0, S1, a, ap, xi: (wm.inputs(S0, a, ap, normalize_xi(xi)), wm.targets(S0, S1), WorldModel.increments(S0, S1)))
critic_loss_c = torch.compile(lambda X, Y: ((critic(X) - Y) ** 2).mean())

def lr_at(it: int) -> float:
    if it >= args.lr_decay_iters: return args.lr * args.lr_end
    return args.lr * (args.lr_end + (0.97 if args.lr_end == 0.03 else 1.0 - args.lr_end) * 0.5 * (1 + math.cos(math.pi * it / args.lr_decay_iters)))

def set_requires_grad(m: nn.Module, flag: bool):
    for p in m.parameters(): p.requires_grad_(flag)

mirror = Mirror(robot, layout.slices, dev)

def wm_update():
    w = buffer.sample_windows(args.wm_batch, args.wm_window); n = int(args.wm_batch * args.wm_mirror)
    ms = lambda x: flatten_state(mirror.state(unflatten_state(x)))
    w = dict(w, **{k: torch.cat((fn(w[k][:n]), w[k][n:])) for k, fn in (("s", ms), ("s1", ms), ("a", mirror.joints), ("a_prev", mirror.joints), ("xi", mirror.xi))})
    loss, e_last = wm_err(wm_rollout(w["s"], w["a"], w["a_prev"][:, 0], w["xi"]), w["s1"], w["mask"])
    opt_wm.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(wm.parameters(), 1.0); opt_wm.step()
    m = w["mask"][:, -1]; return loss.detach() / args.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)

WS, WS_ON, WS_ACTIVE, WST = args.wstream_frac > 0, torch.zeros((), dtype=torch.bool, device=dev), [False], {}

def sample_valid_starts(B: int):
    s, h = buffer.sample_starts(2 * B, Hh); ok = s["f"] + HZ <= motion.clip_end[motion.clip_id[s["f"]]]
    idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
    s, h = {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}
    if WS:
        k = int(B * args.wstream_frac); j = (torch.rand(k, device=dev) * args.wstream_worlds).long().clamp(max=args.wstream_worlds - 1)
        ok_w = WS_ON & (WST["s"]["f"][j] + HZ <= motion.clip_end[motion.clip_id[WST["s"]["f"][j]]])
        for d, b in ((s, WST["s"]), (h, WST["h"])):
            for key in d: v = b[key][j]; d[key][-k:] = torch.where(ok_w.view(-1, *([1] * (v.dim() - 1))), v, d[key][-k:])
    return s, h

@torch.no_grad()
def ema_update():
    torch._foreach_lerp_(list(pi_avg.module.parameters()) + list(pi_avg.module.buffers()), [t.detach() for t in list(pi.parameters()) + list(pi.buffers())], 1 - args.pi_ema)

class Graphed:
    def __init__(self, fn, ready, warmup: int = 3):
        self.fn, self.ready, self.warmup, self.calls, self.graph, self.out = fn, ready, warmup, 0, None, None
    def __call__(self):
        if self.graph is None and not self.ready(): return self.fn()
        self.calls += 1
        if self.calls <= self.warmup:
            side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side): out = self.fn()
            torch.cuda.current_stream().wait_stream(side); return out
        if self.graph is None:
            torch.cuda.synchronize(); torch.cuda.empty_cache(); self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph): self.out = self.fn()
            torch.cuda.synchronize()
        self.graph.replay(); return tuple(x.clone() for x in self.out)

def policy_update():
    s, h = sample_valid_starts(args.pi_batch); S, xi, f, a_prev = unflatten_state(s["s"]), s["xi"], s["f"], s["a_prev"]; xi_n = normalize_xi(xi)
    with torch.no_grad(): o_hist = mdp.add_noise(mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"]))
    set_requires_grad(wm, False); set_requires_grad(critic, False)
    B, g0, S0 = args.pi_batch, motion.goal(f, K), S; g = g0; Ss, As, As_raw, Aps, Fs, Gs = [], [], [], [], [], []
    for _ in range(HZ):
        Aps.append(a_prev); S, a_prev, a_raw, o_hist, f, g = imag_step(S, o_hist, f, xi, xi_n, g, a_prev)
        Ss.append(S); As.append(a_prev); As_raw.append(a_raw); Fs.append(f); Gs.append(g)
    flat = lambda xs: torch.stack(xs).flatten(0, 1)
    r, d = reward_term(tuple(flat([St[i] for St in Ss]) for i in range(6)), flat(Fs), flat(As), flat(Aps))
    r, d = r.view(HZ, B), d.view(HZ, B); r_log = r
    r = r - (PEN * d if args.fail_penalty > 0 else 0.0) - 0.1 * (flat(As_raw) - flat(As)).pow(2).sum(-1).view(HZ, B) * CONTROL_DT
    rews, dones = (r_log if args.pen_horizon_only else r).detach(), d.detach()
    v_boot = critic(critic_input_c(S, f, xi_n, g)); VCL[2].add_((v_boot.detach() > VMAX).float().mean())
    J_val, c_t, c = actor_objective(r, d, v_boot.clamp(max=VMAX), args.gamma, 1.0, loop_cumprod=True)
    opt_pi.zero_grad(set_to_none=True); (-J_val.mean()).backward()
    gn = nn.utils.clip_grad_norm_(pi.parameters(), 1.0); nn.utils.clip_grad_value_(pi.parameters(), args.pi_clip_value)
    finite = torch.isfinite(gn); NONFINITE.add_((~finite).long())
    for p in pi.parameters():
        if p.grad is not None: p.grad.copy_(torch.where(finite, p.grad, 0.0))
    opt_pi.step(ok=finite)
    if pi_avg is not None: (ema_update() if int(pi_avg.n_averaged) > 0 else pi_avg.update_parameters(pi))
    set_requires_grad(wm, True); set_requires_grad(critic, True)
    with torch.no_grad():
        S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
        X = critic_input_c(S_c, torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten(), xi_n.unsqueeze(0).expand(HZ + 1, -1, -1).flatten(0, 1), torch.cat((g0.unsqueeze(0), torch.stack(Gs)), 0).flatten(0, 1)).view(HZ + 1, B, -1)
    critic.norm.update(X)
    with torch.no_grad():
        Vx = critic(X); VCL[0].add_((Vx > VMAX).float().mean()); targets = gae_targets_c(Vx.clamp(max=VMAX), rews, dones)
        VCL[1].add_((targets > VMAX).float().mean()); VCL[3].add_(1.0); targets = targets.clamp(max=VMAX)
    Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1); mb, v_loss = Xf.shape[0] // args.critic_minibatches, torch.zeros(())
    for _ in range(args.critic_epochs):
        perm = torch.randperm(Xf.shape[0], device=dev)
        for i in range(args.critic_minibatches):
            idx = perm[i * mb:(i + 1) * mb]; v_loss = critic_loss_c(Xf[idx], Yf[idx])
            opt_v.zero_grad(set_to_none=True); v_loss.backward(); nn.utils.clip_grad_norm_(critic.parameters(), 1.0); opt_v.step()
    return (-J_val.mean()).detach(), v_loss.detach(), ((c_t * r_log).detach().sum(0) / HZ / 0.1).mean(), gn.detach(), c.mean().detach()

mdp.reward, mdp.termination, mdp.obs, motion.goal = (torch.compile(x) for x in (mdp.reward, mdp.termination, mdp.obs, motion.goal))
env = TrackingSim(make_sim(robot), args.num_envs, robot, motion, mdp, dev, gamma=args.gamma, fail_reset=args.fail_reset, bin_fix=True)
env.aprev_ref = args.reset_aprev_ref; NC = len(motion.names)
if PHASE: env.aprev_gate = torch.ones((), dtype=torch.bool, device=dev)

if N_EX:
    EX_CLIPS = torch.arange(NC, device=dev); env.set_exam(N_EX, EX_CLIPS); EX_MASK = torch.ones(NC, dtype=torch.bool, device=dev)
    EX_D, EX_PD, EX_FF, EX_PF = (torch.full((NC,), float("nan"), device=dev) for _ in range(4))
    EX_T, EX_PT, EX_K, EX_P = (torch.zeros(NC, device=dev) for _ in range(4))
    EX_RUN, EX_WPI = torch.zeros(N_EX, device=dev), torch.full((N_EX,), 1.0 / NC, device=dev)
    EX_SRC, IT_T, EX_ENDS, EX_FAILS = torch.zeros(3, device=dev), torch.zeros((), device=dev), torch.zeros((), device=dev), torch.zeros(NC, device=dev)
    if args.exam_mix:
        _p, _q = (float(x) for x in args.exam_mix.split(",")); EX_MIXW = torch.tensor([_p, _q, max(0.0, 1.0 - _p - _q)], device=dev)
        EX_CAP = max(16, min(N_EX // 6, 8 * N_EX // NC))
        def exam_weights():
            sd = torch.sqrt(args.exam_s0 ** 2 + args.exam_v * (IT_T - EX_T).clamp(min=0))
            if args.exam_pre_every:
                sp, hr = torch.sqrt(args.exam_pre_s ** 2 + args.exam_v * (IT_T - EX_PT).clamp(min=0)), torch.isfinite(EX_D)
                D, sd, seen = torch.where(hr, torch.nan_to_num(EX_D), torch.nan_to_num(EX_PD)), torch.where(hr, sd, sp), (hr | torch.isfinite(EX_PD)) & EX_MASK
            else: D, seen = torch.nan_to_num(EX_D), torch.isfinite(EX_D) & EX_MASK
            z, ok = (1 - D) / sd, EX_P < EX_CAP
            return torch.where(seen & (z <= 2) & ok, torch.exp(-0.5 * z.clamp(min=0.0) ** 2) / sd, 0.0), torch.zeros(NC, device=dev).scatter_reduce_(0, motion.bin_clip, env.bin_fail, "amax") * EX_MASK * ok
        def _exam_draw(dn):
            n = len(dn); src = torch.multinomial(EX_MIXW, n, replacement=True); c = EX_CLIPS[(torch.rand(n, device=dev) * NC).long().clamp(max=NC - 1)]; wp, prior = exam_weights()
            for s_id, wv in ((0, wp), (1, prior)):
                has = wv.sum() > 0; i_draw = torch.multinomial(torch.where(has, wv.clamp(min=0.0), EX_MASK.float()), n, replacement=True)
                c, src = torch.where(dn & (src == s_id) & has, i_draw, c), torch.where(dn & (src == s_id) & ~has, s_id + 1, src)
            EX_SRC.add_((torch.where(dn, src, 3).unsqueeze(1) == torch.arange(3, device=dev)).sum(0).float()); EX_P.index_add_(0, c, dn.to(EX_P.dtype))
            pi_c = (EX_MIXW[0] * wp[c] / wp.sum().clamp(min=1e-30) + EX_MIXW[1] * prior[c] / prior.sum().clamp(min=1e-30) + EX_MIXW[2] / NC).clamp(min=1e-12)
            if n == N_EX: EX_WPI.copy_(torch.where(dn, pi_c, EX_WPI))
            return c
        env.exam_sampler, env.exam_sampler_masked = (lambda n: _exam_draw(torch.ones(n, dtype=torch.bool, device=dev))), _exam_draw
    if args.exam_pre_every:
        _e1 = TrackingSim(make_sim(robot), 1, robot, motion, mdp, dev, eval_mode=True)
        EX_XI1, EX_XIN1 = _e1.xi[:1].clone(), layout.normalize(_e1.xi)[:1].clone(); del _e1
        EX_ROTK, EX_PRE_N = torch.randperm(NC, generator=torch.Generator().manual_seed(args.seed + 7919)).to(dev), [0]
        @torch.no_grad()
        def exam_preexam(it):
            todo = EX_CLIPS
            if args.exam_pre_near > 0 and bool(torch.isfinite(EX_PD[EX_CLIPS]).all()):
                sd = torch.sqrt(args.exam_s0 ** 2 + args.exam_v * (float(it) - EX_T).clamp(min=0))
                sp = torch.sqrt(args.exam_pre_s ** 2 + args.exam_v * (float(it) - EX_PT).clamp(min=0))
                pr, pp = torch.where(torch.isfinite(EX_D), sd ** -2, 0.0), sp ** -2
                D = (pr * torch.nan_to_num(EX_D) + pp * EX_PD) / (pr + pp)
                todo = EX_CLIPS[(D[EX_CLIPS] >= args.exam_pre_near) | ((EX_ROTK[EX_CLIPS] % args.exam_pre_rot) == (EX_PRE_N[0] % args.exam_pre_rot))]
            EX_PRE_N[0] += 1
            for b0 in range(0, len(todo), 16384):
                c = todo[b0:b0 + 16384]; n = len(c); f, end = motion.clip_start[c].clone(), motion.clip_end[c]
                S = tuple(x.clone() for x in motion.ref_state(f)); a_prev, xi, xin = torch.zeros(n, J, device=dev), EX_XI1.expand(n, -1), EX_XIN1.expand(n, -1)
                hist = mdp.obs(S, a_prev, xi, f).unsqueeze(1).repeat(1, Hh, 1)
                dmax, alive, ff = torch.zeros(n, device=dev), torch.ones(n, dtype=torch.bool, device=dev), torch.full((n,), -1, dtype=torch.long, device=dev)
                for t in range(args.exam_pre_steps):
                    a = torch.clamp(pi_avg.module(hist, motion.goal(f, K)), -A_LIM, A_LIM); S = wm.step(S, a, a_prev, xin); f1 = torch.minimum(f + 1, end); d = mdp.danger(S, f1)
                    dmax, ff = torch.where(alive, torch.maximum(dmax, d), dmax), torch.where(alive & (d >= 1), f1, ff); alive &= (f1 < end) & (d < 1)
                    if t % 50 == 49 and not bool(alive.any()): break
                    f = torch.minimum(f1, end - 1); hist = torch.cat((hist[:, 1:], mdp.obs(S, a, xi, f).unsqueeze(1)), 1); a_prev = a
                EX_PD[c], EX_PF[c], EX_PT[c] = dmax, ff.float(), float(it)
            torch.cuda.synchronize()
        if not PHASE or phase_at(0)["exam_frac"] > 0: exam_preexam(0)

buffer, obs_hist = ReplayBuffer(args.buffer_steps, args.num_envs, dev, J, layout.dim), torch.zeros(args.num_envs, Hh, mdp.obs_dim, device=dev)
if args.start_prac_frac >= 0:
    SPLIT_N0, SPLIT_P = torch.full((), args.num_envs - N_EX, device=dev), torch.full((), args.start_prac_frac, device=dev)
    buffer.start_split = (SPLIT_N0, SPLIT_P) if PHASE else (args.num_envs - N_EX, args.start_prac_frac)

@torch.no_grad()
def exam_record(out):
    global EX_ENDS
    term, f, done_ex = out["term"][-N_EX:], out["f"][-N_EX:], out["done"][-N_EX:]
    if PHASE: term, done_ex = term & env.exam[-N_EX:], done_ex & env.exam[-N_EX:]
    EX_ENDS += done_ex.float().sum(); EX_FAILS.index_add_(0, motion.clip_id[f], term.float())
    if args.exam_mix:
        rho = mdp.danger(unflatten_state(out["s"][-N_EX:]), f)
        EX_RUN.copy_(torch.where(out["ep_step"][-N_EX:] == 0, rho, torch.maximum(EX_RUN, rho)))
        cl = motion.clip_id[f]; k = torch.where(term, EX_K[cl] + 1, torch.zeros_like(EX_K[cl]))
        d = torch.where(term, 1.0 + 0.1 * (k - 1), EX_RUN.clamp(max=0.999)); EX_P.index_add_(0, cl, -done_ex.float()); idx = torch.where(done_ex, cl, NC)
        for tab, val in ((EX_D, d), (EX_K, k), (EX_T, IT_T.expand_as(d)), (EX_FF, torch.where(term, f.float(), -1.0))):
            tab.copy_(torch.cat((tab, tab[:1])).index_put_((idx,), val)[:-1])

@torch.no_grad()
def front_refresh(it):
    Fb = torch.where(torch.isfinite(EX_FF), EX_FF, torch.nan_to_num(EX_PF, nan=-1.0))[motion.bin_clip]
    w = torch.where(Fb >= 0, (motion.bin_end.float() - torch.maximum(motion.bin_start.float(), Fb - args.front_win)).clamp(min=0), 0.0)
    q = w / torch.zeros(NC, device=dev).index_add_(0, motion.bin_clip, w)[motion.bin_clip].clamp(min=1e-9); on = float(q.sum()) > 0
    env.set_focus(q / q.sum() if on else torch.full_like(q, 1.0 / len(q)), args.front_share if on else 0.0)

CG: dict = {"calls": 0}

@torch.no_grad()
def _collect_core():
    o, oh = env.observe(), CG["obs_hist"]
    oh_new = torch.where((env.ep_step == 0)[:, None, None], o.unsqueeze(1).expand_as(oh), torch.cat((oh[:, 1:], o.unsqueeze(1)), 1))
    g = motion.goal(env.f, K); pi.obs_norm.update(o); pi.goal_norm.update(g)
    a = torch.clamp(pi(oh_new, g) + args.action_noise * torch.randn(args.num_envs, J, device=dev), -A_LIM, A_LIM)
    if N_EX:
        ae = torch.clamp(pi_avg.module(oh_new[-N_EX:], g[-N_EX:]).to(a.dtype) + args.action_noise * torch.randn(N_EX, J, device=dev), -A_LIM, A_LIM)
        a = torch.cat((a[:-N_EX], torch.where(env.exam[-N_EX:, None], ae, a[-N_EX:]) if PHASE else ae))
    out = env.step_core(a)
    if N_EX: exam_record(out)
    buffer.add_device(out); S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
    wm_in, wm_out, wm_inc = wm_norm_data_c(S0, S1, out["a"], out["a_prev"], out["xi"])
    wm.in_norm.update(wm_in); wm.out_norm.update(wm_out); wm.inc_norm.update(wm_inc)
    oh.copy_(oh_new); CG["f"].copy_(env.f); CG["ep_step"].copy_(env.ep_step); CG["a_prev"].copy_(env.a_prev)
    env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]; core = {"r_mean": out["r"].mean() / 0.1}
    if kin.has_vel: wqd = S1[5][:, VEL_IDX].abs(); core.update(wqd_max=wqd.max(), wqd_mean=wqd.mean())
    out = env.step_tail_masked(out); n = out["n_done"]; nan = torch.full((), float("nan"), device=dev)
    core.update(ep_len=torch.where(n > 0, out["ep_len_sum"] / n.clamp(min=1), nan), ep_ret=torch.where(n > 0, out["ep_ret_norm_sum"] / n.clamp(min=1), nan), term_sum=out["term"].float().sum(), done_sum=n)
    return core

@torch.no_grad()
def collect(n_steps: int, stats: dict):
    import warp as wp
    from mjlab.sim.sim_data import TorchArray
    global obs_hist, sim_steps
    for _ in range(n_steps):
        if CG["calls"] == 0:
            CG.update(obs_hist=obs_hist.clone(), f=env.f.clone(), ep_step=env.ep_step.clone(), a_prev=env.a_prev.clone())
            env.f, env.ep_step, env.a_prev = CG["f"], CG["ep_step"], CG["a_prev"]
        CG["calls"] += 1
        if CG["calls"] <= 3: core = _collect_core()
        elif "graph" not in CG:
            torch.cuda.synchronize(); CG["graph"] = torch.cuda.CUDAGraph(); si, env.sim.use_cuda_graph = TorchArray.__setitem__, False
            TorchArray.__setitem__ = lambda self, idx, val: self._tensor.__setitem__(idx, val)
            try:
                with torch.cuda.graph(CG["graph"], capture_error_mode="thread_local"):
                    ws = wp.stream_from_torch(torch.cuda.current_stream())
                    with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                        wp.capture_begin(stream=ws, external=True)
                        try: CG["out"] = _collect_core()
                        finally: CG["wp_graph"] = wp.capture_end(stream=ws)
            finally: TorchArray.__setitem__, env.sim.use_cuda_graph = si, True
            torch.cuda.synchronize(); CG["graph"].replay(); core = CG["out"]
        else: CG["graph"].replay(); core = CG["out"]
        buffer.advance_host(); obs_hist = CG["obs_hist"]; sim_steps += args.num_envs; stats["r"].append(core["r_mean"].clone())
        for ks, kc in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"), ("term", "term_sum"), ("done", "done_sum")): stats[ks].append(core[kc].clone())
        if kin.has_vel: stats.setdefault("wqd_max", []).append(core["wqd_max"].clone()); stats.setdefault("wqd_mean", []).append(core["wqd_mean"].clone())

env.use_static_focus(); buffer.use_device_ptr(device_size=True)
wm_update_g, policy_update_g = Graphed(wm_update, lambda: True), Graphed(policy_update, lambda: int(pi_avg.n_averaged if pi_avg is not None else 1) > 0)

if WS:
    _V = args.wstream_worlds; _f0 = motion.clip_start[torch.zeros(_V, dtype=torch.long, device=dev)]
    _fl, _xi = flatten_state(tuple(x.clone() for x in motion.ref_state(_f0))), EX_XI1.expand(_V, -1).clone()
    WST.update(s={"s": _fl.clone(), "a_prev": torch.zeros(_V, J, device=dev), "xi": _xi, "f": _f0.clone()},
               h={"s": _fl.unsqueeze(1).repeat(1, Hh, 1), "a_prev": torch.zeros(_V, Hh, J, device=dev), "xi": _xi.unsqueeze(1).repeat(1, Hh, 1), "f": _f0.unsqueeze(1).repeat(1, Hh)},
               o=torch.zeros(_V, Hh, mdp.obs_dim, device=dev), xin=EX_XIN1.expand(_V, -1).clone(), ends=torch.zeros((), device=dev), fails=torch.zeros((), device=dev))
    _len = (motion.clip_end - motion.clip_start + 1).to(torch.float64); WST["cdf"] = torch.cumsum(_len ** (-1.0) / (_len ** (-1.0)).sum(), 0)
    @torch.no_grad()
    def ws_draw():
        c = torch.searchsorted(WST["cdf"], torch.rand(_V, device=dev, dtype=torch.float64) * WST["cdf"][-1], right=True).clamp(max=NC - 1)
        f = motion.clip_start[c]; S = tuple(x.clone() for x in motion.ref_state(f))
        return f, S, mdp.obs(S, torch.zeros(_V, J, device=dev), WST["s"]["xi"], f)
    @torch.no_grad()
    def ws_advance():
        st, hi = WST["s"], WST["h"]
        for _ in range(args.wstream_steps):
            S, f, end = unflatten_state(st["s"]), st["f"], motion.clip_end[motion.clip_id[st["f"]]]
            a = torch.clamp(pi_avg.module(WST["o"], motion.goal(f, K)).float(), -A_LIM, A_LIM); S1 = wm.step(S, a, st["a_prev"], WST["xin"]); f1 = torch.minimum(f + 1, end)
            fail = mdp.danger(S1, f1) >= 1; done = fail | (f1 >= end); fn, Sn, on = ws_draw()
            S2 = tuple(torch.where(done.view(-1, *([1] * (x.dim() - 1))), xn, x) for xn, x in zip(Sn, S1))
            f2, a2 = torch.where(done, fn, f1), torch.where(done.unsqueeze(-1), 0.0, a)
            fl, o2 = flatten_state(S2), torch.where(done.unsqueeze(-1), on, mdp.obs(S2, a2, st["xi"], f2)); d2, d1 = done.view(_V, 1, 1), done.view(_V, 1)
            WST["o"].copy_(torch.where(d2, o2.unsqueeze(1).expand_as(WST["o"]), torch.cat((WST["o"][:, 1:], o2.unsqueeze(1)), 1)))
            hi["s"].copy_(torch.where(d2, fl.unsqueeze(1).expand_as(hi["s"]), torch.cat((hi["s"][:, 1:], fl.unsqueeze(1)), 1)))
            hi["a_prev"].copy_(torch.where(d2, 0.0, torch.cat((hi["a_prev"][:, 1:], a2.unsqueeze(1)), 1)))
            hi["f"].copy_(torch.where(d1, f2.unsqueeze(1).expand_as(hi["f"]), torch.cat((hi["f"][:, 1:], f2.unsqueeze(1)), 1)))
            st["s"].copy_(fl); st["a_prev"].copy_(a2); st["f"].copy_(f2); WST["ends"] += done.float().sum(); WST["fails"] += fail.float().sum()
        return (WST["ends"],)
    ws_advance_g = Graphed(ws_advance, lambda: True)
    @torch.no_grad()
    def ws_set(on: bool):
        if on and not WS_ACTIVE[0]:
            f, S, o = ws_draw(); fl = flatten_state(S)
            WST["s"]["s"].copy_(fl); WST["s"]["a_prev"].zero_(); WST["s"]["f"].copy_(f); WST["o"].copy_(o.unsqueeze(1).expand_as(WST["o"]))
            WST["h"]["s"].copy_(fl.unsqueeze(1).expand_as(WST["h"]["s"])); WST["h"]["a_prev"].zero_(); WST["h"]["f"].copy_(f.unsqueeze(1).expand_as(WST["h"]["f"]))
            for _ in range(args.wstream_burn): ws_advance_g()
            torch.cuda.synchronize()
        WS_ACTIVE[0] = on; WS_ON.fill_(on)

PH_STATE = {"cur": None, "pre_at": None}; ph_exams = lambda: not PHASE or PH_STATE["cur"]["exam_frac"] > 0

@torch.no_grad()
def ramp_eval(it: int) -> bool:
    lo, hi, n0, st = RAMP
    s = min(hi, lo + st * round((hi - (hi - lo) * min(1.0, int((EX_PD[EX_CLIPS] >= 1).sum()) / n0) - lo) / st))
    old = PH_STATE["cur"]["exam_frac"] if PH_STATE["cur"] is not None else None; RAMP_OV["exam_frac"] = s
    return old is not None and abs(old - s) >= 1e-9

def phase_apply(it: int, initial: bool = False, ramp: bool = False):
    global policy_update_g
    new, old = phase_at(it), PH_STATE["cur"]; PH_STATE["cur"] = new; args.wm_batches = new["wm_batches"]
    if new["critic_epochs"] != args.critic_epochs:
        args.critic_epochs = new["critic_epochs"]; ready = policy_update_g.ready; policy_update_g = None; policy_update_g = Graphed(policy_update, ready)
    n_act, n_old = int(round(new["exam_frac"] * args.num_envs)), N_EX if old is None else int(round(old["exam_frac"] * args.num_envs))
    args.lr_decay_iters, args.lr_end, args.front_share = new["lr_decay_iters"], new["lr_end"], new["front_share"]
    PEN.fill_(new["fail_penalty"]); env.aprev_gate.fill_(new["reset_aprev_ref"])
    if WS: ws_set(new["wstream_frac"] > 0)
    if n_act > 0 and n_old == 0 and not initial and args.exam_pre_every:
        exam_preexam(it); PH_STATE["pre_at"] = it
        if RAMP: ramp_eval(it); new = phase_at(it); PH_STATE["cur"] = new; n_act = int(round(new["exam_frac"] * args.num_envs))
    if n_act != n_old or initial:
        ex_old = env.exam.clone(); changed = env.set_exam_active(n_act)
        if not initial: EX_P.index_add_(0, motion.clip_id[env.f[-N_EX:]], -(changed & ex_old)[-N_EX:].float())
        if bool(changed.any()):
            if buffer.size > 0:
                last = (buffer.ptr_t - 1) % buffer.T
                for k in ("cut", "done"): buffer.data[k][last.view(1)] = buffer.data[k][last.view(1)] | changed
            env.reset_masked(changed)
            if args.phase_refill and not initial and not ramp:
                if args.front_share > 0 and old["front_share"] == 0: front_refresh(it)
                SPLIT_N0.fill_(args.num_envs - n_act); collect(args.buffer_steps, {k: [] for k in ("r", "ep_len", "ep_ret", "term", "done")})
    p = new["start_prac_frac"]; SPLIT_N0.fill_(args.num_envs - n_act)
    SPLIT_P.fill_(1.0 if n_act == 0 else (p if p >= 0 else (args.num_envs - n_act) / args.num_envs))
    if args.front_share == 0: env.set_focus(torch.full_like(env.focus_q, 1.0 / len(env.focus_q)), 0.0)
    elif n_act > 0 and (initial or old["front_share"] == 0) and it % args.front_every: front_refresh(it)

sim_steps, start_it, wall_off, stats = 0, 0, 0.0, {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
if args.resume:
    ck = torch.load(args.resume, map_location=dev, weights_only=False)
    if "wm" in ck: wm.load_state_dict(ck["wm"])
    pi.load_state_dict(ck.get("pi_live", ck["pi"]))
    if "critic" in ck: critic.load_state_dict(ck["critic"])
    if pi_avg is not None and ck.get("pi_avg") is not None: pi_avg.load_state_dict(ck["pi_avg"])
    for opt, key in ((opt_wm, "opt_wm"), (opt_pi, "opt_pi"), (opt_v, "opt_v")):
        if key in ck: opt.load_state_dict(ck[key])
    start_it, sim_steps, wall_off = int(ck.get("iteration", 0)), int(ck.get("sim_steps", 0)), float(ck.get("wall_time", 0.0))
    print(f"[resume] loaded {args.resume} at it {start_it} ({sim_steps} steps, {wall_off:.0f}s)", flush=True)
    if PHASE: phase_apply(start_it, initial=True)
    elif WS: ws_set(True)
    collect(max(args.warmup_steps, min(args.buffer_steps, 256)), stats)
else:
    if PHASE: phase_apply(0, initial=True)
    elif WS: ws_set(True)
    collect(args.warmup_steps, stats)
log_path = os.path.join(args.log_dir, "train_log.csv")
need_hdr = not (args.resume and os.path.isfile(log_path) and os.path.getsize(log_path) > 0)
log_f = open(log_path, "a")
if need_hdr:
    log_f.write("iteration,wall_h,sim_steps,wm_loss,wm_err8,pi_loss,v_loss,imag_rew,pi_gradnorm,imag_survival,sim_rew,ep_len,ep_ret_norm,term_frac,it_per_s,lr,pi_lr,pi_mult,nonfinite\n"); log_f.flush()
CKPT_POOL, CKPT_PENDING = ThreadPoolExecutor(max_workers=1), []
def _save_atomic(obj, path): torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path)

t_start = t_log = time.time(); step_acc, agg = 0.0, {k: [] for k in ("wm", "wm8", "pi", "v", "ir", "gn", "surv")}
es_best, es_best_it, es_hist = -1e9, start_it, []
for it in range(start_it, args.iterations):
    if N_EX: IT_T.fill_(it)
    if PHASE and it in PH_ITS and it != 0: phase_apply(it)
    lr = lr_at(it); wm_v_lr = max(lr, args.wm_lr_floor * args.lr)
    for o, lrv in ((opt_wm, wm_v_lr), (opt_pi, lr * args.pi_lr_mult), (opt_v, wm_v_lr)):
        for gp in o.param_groups:
            if torch.is_tensor(gp["lr"]): gp["lr"].fill_(lrv)
            else: gp["lr"] = lrv
    step_acc += 1.0 / args.utd; n = int(step_acc); step_acc -= n
    if N_EX and args.exam_pre_every and it > 0 and it % args.exam_pre_every == 0 and ph_exams() and PH_STATE["pre_at"] != it:
        exam_preexam(it)
        if RAMP and ramp_eval(it): phase_apply(it, ramp=True)
    if args.front_share and it % args.front_every == 0: front_refresh(it)
    collect(n, stats)
    for _ in range(args.wm_batches): l, e8 = wm_update_g()
    agg["wm"].append(l); agg["wm8"].append(e8); n_avg0 = int(pi_avg.n_averaged) if pi_avg is not None else 0
    if WS and WS_ACTIVE[0]: ws_advance_g()
    pl, vl, ir, gn, surv = policy_update_g()
    if pi_avg is not None and int(pi_avg.n_averaged) == n_avg0: pi_avg.n_averaged += 1
    for k, v in zip(("pi", "v", "ir", "gn", "surv"), (pl, vl, ir, gn, surv)): agg[k].append(v)
    if (it + 1) % args.log_every == 0:
        mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1)); mean_nn = lambda x: mean([v for v in (float(v) for v in x) if v == v])
        ips, t_log = args.log_every / (time.time() - t_log), time.time()
        row = [it + 1, (wall_off + time.time() - t_start) / 3600, sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]), mean(agg["v"]), mean(agg["ir"]), mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]), mean_nn(stats["ep_len"]), mean_nn(stats["ep_ret"]), float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1)), ips, lr, lr * args.pi_lr_mult, float(args.pi_lr_mult), int(NONFINITE)]
        log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n"); log_f.flush(); VCL.zero_()
        es_hist.append(row[7])
        print(f"it {it + 1} | wm {row[3]:.4f} pi {row[5]:.3f} v {row[6]:.4f} imag_r {row[7]:.3f} sim_r {row[10]:.3f} | {ips:.2f} it/s", flush=True)
        stats = {k: [] for k in stats}; agg = {k: [] for k in agg}
    early_stop = False
    if args.early_stop_patience > 0 and (it + 1) % args.ckpt_every == 0 and it + 1 >= args.early_stop_min_iters and it + 1 < args.iterations:
        ex_ok = (not N_EX) or bool((torch.isfinite(EX_D) & (EX_D < 0.85)).all())
        cur_r = sum(es_hist[-5:]) / max(len(es_hist[-5:]), 1)
        if not ex_ok:
            es_best, es_best_it = cur_r, it + 1
        elif cur_r > es_best + args.early_stop_tol:
            es_best, es_best_it = cur_r, it + 1
        elif (it + 1) - es_best_it >= args.early_stop_patience:
            early_stop = True
            print(f"[early_stop] converged at it {it + 1} (all {NC} clips passed exam, imag_r={cur_r:.4f}, best={es_best:.4f} @ it {es_best_it})", flush=True)
    if (it + 1) % args.ckpt_every == 0 or it + 1 == args.iterations or early_stop:
        while CKPT_PENDING and (CKPT_PENDING[0].done() or len(CKPT_PENDING) > 2): CKPT_PENDING.pop(0).result()
        sd = pi_avg.module.state_dict() if pi_avg is not None else pi.state_dict()
        small = {"pi": {k: v.detach().to("cpu", copy=True) for k, v in sd.items()}, "iteration": it + 1, "wall_time": wall_off + time.time() - t_start, "sim_steps": sim_steps, "args": vars(args), "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        path = os.path.join(args.log_dir, f"ckpt_{it + 1:06d}.pt")
        if it + 1 == args.iterations or early_stop:
            if early_stop:
                json.dump(dict(vars(args), stopped_at=it + 1), open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)
            _save_atomic(dict(small, wm=wm.state_dict(), pi_live=pi.state_dict(), critic=critic.state_dict(), opt_wm=opt_wm.state_dict(), opt_pi=opt_pi.state_dict(), opt_v=opt_v.state_dict(), pi_avg=pi_avg.state_dict() if pi_avg is not None else None), os.path.join(args.log_dir, "last.pt"))
            _save_atomic(dict(small, wm=wm.state_dict(), pi_live=pi.state_dict()), path)
            if early_stop: break
        else: CKPT_PENDING.append(CKPT_POOL.submit(_save_atomic, small, path))
while CKPT_PENDING: CKPT_PENDING.pop(0).result()
CKPT_POOL.shutdown()
