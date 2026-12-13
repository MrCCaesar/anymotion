"""Model-free asymmetric actor-critic PPO tracking baseline on AnyFlip's Stage-2 environment.

Uses the exact same TrackingSim (MuJoCo-Warp), reward (including w_contact=0.25 and fail_penalty=3.0),
termination, domain randomization, adaptive start-frame sampling, observation history, goal encoding,
50% L/R mirror symmetry augmentation, matched actor/critic capacity, and residual reference skip as
BlinkMimic 2; only the learning algorithm differs (on-policy clipped PPO with per-joint mean analytical
Gaussian KL actor LR schedule and independent critic optimizer instead of world-model BPTT).
Checkpoints use the BlinkMimic 2 format so ``anyflip.mimic.scripts.eval rollouts`` evaluates them with
the identical strict gate.
"""
from __future__ import annotations
import argparse, json, math, os, time
import torch, torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

_MIR_W = (-1.0, 1.0, -1.0)
_MIR_V = (1.0, -1.0, 1.0)
_MIR_R6 = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)


def mirror_obs(o: torch.Tensor, mirror, J: int) -> torch.Tensor:
    """Exact sagittal-plane (L/R) mirror of MDP.obs (q-q0-dq0, qd, w_b, -g_b, a_prev, rel_6d)."""
    s_w = o.new_tensor(_MIR_W)
    s_v = o.new_tensor(_MIR_V)
    s_r6 = o.new_tensor(_MIR_R6)
    return torch.cat((
        mirror.joints(o[..., 0:J]),
        mirror.joints(o[..., J:2 * J]),
        o[..., 2 * J:2 * J + 3] * s_w,
        o[..., 2 * J + 3:2 * J + 6] * s_v,
        mirror.joints(o[..., 2 * J + 6:3 * J + 6]),
        o[..., 3 * J + 6:3 * J + 12] * s_r6,
    ), -1)


def mirror_goal(g: torch.Tensor, mirror, K: int, J: int) -> torch.Tensor:
    """Exact sagittal-plane (L/R) mirror of MotionLib.goal (K frames x [dp, R_6d, v_loc, w_loc, qf, qdf])."""
    lead = g.shape[:-1]
    x = g.reshape(*lead, K, 15 + 2 * J)
    s_v = g.new_tensor(_MIR_V)
    s_w = g.new_tensor(_MIR_W)
    s_r6 = g.new_tensor(_MIR_R6)
    xm = torch.cat((
        x[..., 0:3] * s_v,
        x[..., 3:9] * s_r6,
        x[..., 9:12] * s_v,
        x[..., 12:15] * s_w,
        mirror.joints(x[..., 15:15 + J]),
        mirror.joints(x[..., 15 + J:15 + 2 * J]),
    ), -1)
    return xm.reshape(*lead, K * (15 + 2 * J))


def main():
    p = argparse.ArgumentParser()
    for nm, kw in [
        ("--robot", dict(type=str, required=True)), ("--motion_dir", dict(type=str, default=None)), ("--log_dir", dict(type=str, required=True)),
        ("--seed", dict(type=int, default=1)), ("--num_envs", dict(type=int, default=4096)), ("--steps_per_env", dict(type=int, default=24)),
        ("--max_env_steps", dict(type=float, default=2.5e8)), ("--max_minutes", dict(type=float, default=1e9)),
        ("--milestones", dict(type=str, default="6.07e7,1.21e8,2.43e8")), ("--time_milestones", dict(type=str, default="")),
        ("--goal_frames", dict(type=int, default=10)), ("--hist", dict(type=int, default=10)),
        ("--enc_hidden", dict(type=str, default="2048,1024,512,256")), ("--dec_hidden", dict(type=str, default="2048,1024,512,256")),
        ("--critic_hidden", dict(type=str, default="2048,1024,512,256")), ("--init_std", dict(type=float, default=0.8)),
        ("--lr", dict(type=float, default=5e-4)), ("--critic_lr", dict(type=float, default=1e-3)),
        ("--max_lr", dict(type=float, default=2e-3)), ("--min_std", dict(type=float, default=0.1)),
        ("--desired_kl", dict(type=float, default=0.001)), ("--epochs", dict(type=int, default=5)),
        ("--minibatches", dict(type=int, default=4)), ("--gamma", dict(type=float, default=0.99)), ("--lam", dict(type=float, default=0.95)),
        ("--clip", dict(type=float, default=0.2)), ("--entropy", dict(type=float, default=0.01)), ("--vf_coef", dict(type=float, default=1.0)),
        ("--max_grad_norm", dict(type=float, default=1.0)), ("--reward_scale", dict(type=float, default=1.0)),
        ("--contact_reward", dict(type=float, default=0.25)), ("--fail_penalty", dict(type=float, default=3.0)),
        ("--fail_penalty_warmup", dict(type=int, default=2000, help="iters before enabling fail_penalty (matches BlinkMimic 2)")),
        ("--weight_decay", dict(type=float, default=1e-4)),
        ("--mirror_aug", dict(type=float, default=0.5)), ("--sym_coef", dict(type=float, default=0.02)),
        ("--amp", dict(type=str, default="none", choices=["none", "bf16"])),
        ("--fail_reset", dict(type=float, default=0.3)), ("--log_every", dict(type=int, default=20)),
        ("--pd_replay", dict(action="store_true", help="save the zero-residual policy (open-loop PD reference replay) and exit")),
    ]:
        p.add_argument(nm, **kw)
    args = p.parse_args()

    import anyflip.mimic.mdp.rotations as rotations
    import anyflip.mimic.rl.networks as networks
    from anyflip.mimic.env import TrackingSim, make_sim
    from anyflip.mimic.mdp.dr import XiLayout
    from anyflip.mimic.mdp.kinematics import Kinematics
    from anyflip.mimic.mdp.mdp import MDP, reward_cfg, unflatten_state
    from anyflip.mimic.mdp.mirror import Mirror
    from anyflip.mimic.mdp.motion import MotionLib
    from anyflip.mimic.rl.networks import Policy, RunningNorm, mlp, policy_kwargs, run_mlp
    from anyflip.mimic.task import get_robot

    torch.manual_seed(args.seed); torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    networks.AMP_DTYPE = torch.bfloat16 if args.amp == "bf16" else None
    rotations.ELEMENTWISE = True; dev = "cuda:0"
    if args.motion_dir is None: args.motion_dir = os.path.join(ROOT, "outputs", "anyflip", "motions", args.robot)
    os.makedirs(args.log_dir, exist_ok=True)
    run_args = dict(vars(args), algo="ppo_asym", pi_ref_skip=True)
    json.dump(run_args, open(os.path.join(args.log_dir, "args.json"), "w"), indent=2)

    robot = get_robot(args.robot); J = robot.num_joints; kin = Kinematics(robot, dev)
    A_LIM = torch.tensor(robot.action_limit_list(), dtype=torch.float32, device=dev)
    motion = MotionLib.load(robot, kin, dev, args.motion_dir, "fp32"); motion.merge_tail_bins()
    layout = XiLayout(robot, dev)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=dev), layout.dim, robot.sensing, reward_cfg(robot))
    FEET = [robot.tracked_bodies.index(b) for b in robot.feet]
    mdp.feet, mdp.contact_z = FEET, torch.as_tensor(robot.contact_z, device=dev, dtype=torch.float32)
    motion.set_ref_contact(FEET)
    mirror = Mirror(robot, layout.slices, dev)

    K, Hh, N, T = args.goal_frames, args.hist, args.num_envs, args.steps_per_env
    GOAL_DIM = motion.goal_dim(K); widths = lambda s: [int(x) for x in s.split(",")]
    pi = Policy(mdp.obs_dim, GOAL_DIM, J, hist=Hh, enc_hidden=widths(args.enc_hidden), dec_hidden=widths(args.dec_hidden), **policy_kwargs(run_args, robot)).to(dev)
    log_std = nn.Parameter(torch.full((J,), math.log(args.init_std), device=dev))
    C_IN = mdp.critic_extra + 13 + 2 * J + GOAL_DIM
    critic, c_norm = mlp(C_IN, widths(args.critic_hidden), 1).to(dev), RunningNorm(C_IN).to(dev)
    actor_params = list(pi.parameters()) + [log_std]
    opt_pi = torch.optim.AdamW(actor_params, lr=args.lr, weight_decay=args.weight_decay)
    opt_v = torch.optim.AdamW(critic.parameters(), lr=args.critic_lr, weight_decay=args.weight_decay)
    lr = args.lr
    log_std_lo, log_std_hi = math.log(args.min_std), math.log(2.0)

    mdp_reward_contact = torch.compile(lambda S, f, a, ap: mdp.reward(S, f, a, ap, w_contact=args.contact_reward))
    mdp.reward, mdp.termination, mdp.obs, motion.goal = (torch.compile(x) for x in (mdp.reward, mdp.termination, mdp.obs, motion.goal))
    env = TrackingSim(make_sim(robot), N, robot, motion, mdp, dev, gamma=args.gamma, fail_reset=args.fail_reset, bin_fix=True)
    env.aprev_ref = True
    crit_x = lambda S, f, xi: torch.cat((mdp.critic_features(S, f, layout.normalize(xi)), motion.goal(f, K)), -1)
    value = lambda x: run_mlp(critic, c_norm(x)).squeeze(-1)

    def get_mu_std(oh, g):
        mu = pi(oh, g); std = log_std.clamp(log_std_lo, log_std_hi).exp().expand_as(mu)
        return mu, std

    obs_hist = env.observe().unsqueeze(1).repeat(1, Hh, 1)
    B = {k: torch.zeros(T, N, *s, device=dev) for k, s in (
        ("oh", (Hh, mdp.obs_dim)), ("g", (GOAL_DIM,)), ("cx", (C_IN,)), ("a", (J,)),
        ("mu", (J,)), ("std", (J,)), ("logp", ()), ("v", ()), ("r", ()), ("d", ()),
    )}
    milestones = sorted(float(x) for x in args.milestones.split(",") if x); next_ms = 0
    t_ms = sorted(float(x) for x in args.time_milestones.split(",") if x); next_tms = 0
    log_f = open(os.path.join(args.log_dir, "train_log.csv"), "a")
    log_f.write("iteration,wall_min,env_steps,mean_r,ep_len,term_frac,kl,lr,std,v_loss,pg_loss,fps\n"); log_f.flush()
    t0 = time.time(); env_steps, it = 0, 0; ST = torch.zeros(4, device=dev)

    def save(tag: str):
        sd = {k: v.detach().to("cpu", copy=True) for k, v in pi.state_dict().items()}
        d = os.path.join(args.log_dir, tag); os.makedirs(d, exist_ok=True)
        json.dump(run_args, open(os.path.join(d, "args.json"), "w"), indent=2)
        torch.save({"pi": sd, "iteration": it, "wall_time": time.time() - t0, "sim_steps": env_steps, "args": run_args,
                    "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "log_std": log_std.detach().cpu()}, os.path.join(d, f"ckpt_{it:06d}.pt"))
        print(f"[save] {tag}: it {it}, {env_steps/1e6:.1f}M env steps, {(time.time()-t0)/60:.1f} min", flush=True)

    if args.pd_replay:  # zero residual: joint targets = reference joint angles (open-loop PD reference replay)
        with torch.no_grad(): pi.dec[-1].weight.zero_(); pi.dec[-1].bias.zero_()
        run_args["algo"] = "pd_replay"; save("pd_replay"); raise SystemExit

    # Seed normalizers on initial state before first rollout so rollout and PPO update share identical norm stats
    with torch.no_grad():
        o0 = env.observe(); g0 = motion.goal(env.f, K); cx0 = crit_x(env.state(), env.f, env.xi)
        pi.obs_norm.update(o0); pi.goal_norm.update(g0); c_norm.update(cx0)
        if args.mirror_aug > 0:
            pi.obs_norm.update(mirror_obs(o0, mirror, J))
            pi.goal_norm.update(mirror_goal(g0, mirror, K, J))

    while env_steps < args.max_env_steps and (time.time() - t0) / 60 < args.max_minutes:
        pi.eval()
        with torch.no_grad():
            for t in range(T):
                g = motion.goal(env.f, K); S = env.state(); cx = crit_x(S, env.f, env.xi)
                o = env.observe()
                obs_hist = torch.where((env.ep_step == 0)[:, None, None], o.unsqueeze(1).expand_as(obs_hist), torch.cat((obs_hist[:, 1:], o.unsqueeze(1)), 1))
                mu, std = get_mu_std(obs_hist, g); dd = torch.distributions.Normal(mu, std)
                a_raw = dd.sample()
                a_exec = torch.clamp(a_raw, -A_LIM, A_LIM)
                logp = dd.log_prob(a_raw).sum(-1); v = value(cx)
                out = env.step_tail_masked(env.step_core(a_exec))
                S1 = unflatten_state(out["s1"]); f1 = (out["f"] + 1).clamp(max=motion.num_frames - 1)
                term, done = out["term"], out["done"]
                fp_cur = args.fail_penalty if it >= args.fail_penalty_warmup else 0.0
                r_step = mdp_reward_contact(S1, f1, a_exec, out["a_prev"]) - fp_cur * term.float()
                r = r_step * args.reward_scale
                r = r + args.gamma * torch.where(done & ~term, value(crit_x(S1, f1, out["xi"])), 0.0)
                for k_, x_ in (("oh", obs_hist), ("g", g), ("cx", cx), ("a", a_raw), ("mu", mu), ("std", std),
                               ("logp", logp), ("v", v), ("r", r), ("d", done.float())): B[k_][t] = x_
                ST[0] += out["r"].mean(); ST[1] += out["ep_len_sum"]; ST[2] += out["n_done"]; ST[3] += term.float().sum()
            v_last = value(crit_x(env.state(), env.f, env.xi))
            adv, last = torch.zeros(T, N, device=dev), torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nv = v_last if t == T - 1 else B["v"][t + 1]; nd = 1.0 - B["d"][t]
                delta = B["r"][t] + args.gamma * nv * nd - B["v"][t]; last = delta + args.gamma * args.lam * nd * last; adv[t] = last
            ret = adv + B["v"]; adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        env_steps += T * N; pi.train()
        flat = {k: v.flatten(0, 1) for k, v in B.items()}; fa, fr = adv.flatten(), ret.flatten(); M = T * N; mb = M // args.minibatches
        kl_m = vl_m = pg_m = 0.0
        early_stop_actor = False
        for _ in range(args.epochs):
            perm = torch.randperm(M, device=dev)
            kl_ep_vals = []
            for i in range(args.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                if not early_stop_actor:
                    oh_b, g_b, a_b = flat["oh"][idx], flat["g"][idx], flat["a"][idx]
                    o_mu, o_std = flat["mu"][idx], flat["std"][idx]
                    mu, std = get_mu_std(oh_b, g_b); dd = torch.distributions.Normal(mu, std)
                    logp = dd.log_prob(a_b).sum(-1)
                    with torch.no_grad():  # per-joint mean analytical Gaussian KL (actor LR only)
                        kl = (torch.log(std / o_std + 1e-5) + (o_std.pow(2) + (o_mu - mu).pow(2)) / (2.0 * std.pow(2)) - 0.5).mean()
                        kl_cur = float(kl)
                        kl_ep_vals.append(kl_cur)
                    if kl_cur > 5.0 * args.desired_kl:
                        early_stop_actor = True
                    else:
                        ratio = (logp - flat["logp"][idx]).clamp(-10.0, 10.0).exp(); A_ = fa[idx]
                        pg = -torch.min(ratio * A_, ratio.clamp(1.0 - args.clip, 1.0 + args.clip) * A_).mean()
                        ent = dd.entropy().mean()
                        sym_loss = torch.zeros((), device=dev)
                        if args.mirror_aug > 0 and args.sym_coef > 0 and kl_cur < 2.5 * args.desired_kl:
                            nm = int(oh_b.shape[0] * args.mirror_aug)
                            if nm > 0:
                                mu_mir = pi(mirror_obs(oh_b[:nm], mirror, J), mirror_goal(g_b[:nm], mirror, K, J))
                                sym_loss = torch.nn.functional.smooth_l1_loss(mu_mir, mirror.joints(mu[:nm].detach()))
                        bound_loss = (mu - mu.clamp(-A_LIM, A_LIM)).pow(2).mean()
                        pg_loss = pg - args.entropy * ent + args.sym_coef * sym_loss + 0.1 * bound_loss
                        opt_pi.zero_grad(set_to_none=True); pg_loss.backward()
                        gn_pi = nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                        if torch.isfinite(gn_pi):
                            opt_pi.step()
                            with torch.no_grad():
                                log_std.clamp_(log_std_lo, log_std_hi)
                        pg_m = float(pg.detach())

                v_pred = value(flat["cx"][idx])
                vl = (v_pred - fr[idx]).pow(2).mean()
                opt_v.zero_grad(set_to_none=True); (args.vf_coef * vl).backward()
                gn_v = nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
                if torch.isfinite(gn_v):
                    opt_v.step()
                vl_m = float(vl.detach())
            if kl_ep_vals:
                kl_m = sum(kl_ep_vals) / len(kl_ep_vals)
                if kl_m > 2.0 * args.desired_kl: lr = max(1e-5, lr / 1.25)
                elif 0.0 < kl_m < args.desired_kl / 2.0: lr = min(args.max_lr, lr * 1.25)
                for gp in opt_pi.param_groups: gp["lr"] = lr
        # Update running normalizers AFTER PPO update so rollout and PPO epochs always share exact norm stats
        with torch.no_grad():
            o_all = flat["oh"][:, -1]
            pi.obs_norm.update(o_all); pi.goal_norm.update(flat["g"]); c_norm.update(flat["cx"])
            if args.mirror_aug > 0:
                pi.obs_norm.update(mirror_obs(o_all, mirror, J))
                pi.goal_norm.update(mirror_goal(flat["g"], mirror, K, J))
        it += 1
        if it % args.log_every == 0:
            wm_ = (time.time() - t0) / 60; st = ST.tolist(); el = st[1] / max(st[2], 1); tf = st[3] / max(st[2], 1)
            row = [it, wm_, env_steps, st[0] / (args.log_every * T) / 0.1, el, tf, kl_m, lr, float(log_std.detach().clamp(log_std_lo, log_std_hi).exp().mean()), vl_m, pg_m, env_steps / max(wm_ * 60, 1e-6)]
            log_f.write(",".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in row) + "\n"); log_f.flush()
            print(f"it {it} | {env_steps/1e6:.1f}M steps {wm_:.1f} min | r {row[3]:.3f} ep_len {el:.0f} term {tf:.2f} | kl {kl_m:.4f} lr {lr:.1e} std {row[8]:.3f}", flush=True)
            ST.zero_()
        while next_ms < len(milestones) and env_steps >= milestones[next_ms]:
            save(f"steps_{milestones[next_ms]/1e6:.0f}M"); next_ms += 1
        while next_tms < len(t_ms) and (time.time() - t0) / 60 >= t_ms[next_tms]:
            save(f"min_{t_ms[next_tms]:g}"); next_tms += 1
    save("final")


if __name__ == "__main__":
    main()
