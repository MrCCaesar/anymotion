"""Batched motion-tracking simulator on mjlab (MuJoCo-Warp) with zero-host-sync CUDA-graph paths."""
from __future__ import annotations
import mujoco_warp as mjwarp, numpy as np, torch, warp as wp
from anyto.math import MOTOR_KNEE
from mjlab.entity.data import EntityData
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply_inverse
from anyflip.mimic.mdp.dr import DomainRandomizer, XiLayout
from anyflip.mimic.mdp.mdp import MAX_STEP_REWARD, MDP, flatten_state
from anyflip.mimic.mdp.motion import CONTROL_DT, MotionLib
from anyflip.mimic.mdp.rotations import mat_to_quat, quat_to_mat, so3_exp
from anyflip.mimic.task import RobotSpec

DECIMATION = 4
PHYSICS_DT = CONTROL_DT / DECIMATION
_dev_scalar = lambda t, v: torch.full((), v, dtype=t.dtype, device=t.device)

def _clear_state(self, env_ids=None) -> None:
    if self.is_actuated:
        env_ids = self._resolve_env_ids(env_ids)
        for t in (self.joint_pos_target, self.joint_vel_target, self.joint_effort_target, self.tendon_len_target, self.tendon_vel_target, self.tendon_effort_target, self.site_effort_target):
            t[env_ids] = _dev_scalar(t, 0.0)

def _sim_reset(self, env_ids=None) -> None:
    with wp.ScopedDevice(self.wp_device):
        if env_ids is None: self._reset_mask.fill_(True)
        else: self._reset_mask.fill_(False); self._reset_mask[env_ids] = _dev_scalar(self._reset_mask._tensor, True)
        if self.use_cuda_graph and self.reset_graph is not None: wp.capture_launch(self.reset_graph)
        else: mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)

EntityData.clear_state, Simulation.reset = _clear_state, _sim_reset
make_scene_cfg = lambda robot, num_envs: SceneCfg(num_envs=num_envs, env_spacing=0.0, terrain=TerrainEntityCfg(terrain_type="plane"), entities={"robot": robot.robot_cfg()})
make_sim = lambda robot: SimulationCfg(njmax=robot.njmax, nconmax=robot.nconmax, mujoco=MujocoCfg(timestep=PHYSICS_DT, integrator="implicitfast", cone="pyramidal", solver="newton", iterations=robot.solver[0], ls_iterations=robot.solver[1], tolerance=robot.solver[2], ccd_iterations=robot.solver[3]))

def _bin_ema_w(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float) -> torch.Tensor:
    sums, cnt = torch.zeros_like(stat).index_add_(0, bins, x * wt), torch.zeros_like(stat).index_add_(0, bins, wt)
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)

_bin_ema = lambda stat, bins, x, old: _bin_ema_w(stat, bins, x, torch.ones_like(x), old)

class TrackingSim:
    """Batched motion-tracking simulator for ``robot``."""
    def __init__(self, sim_cfg: SimulationCfg, num_envs: int, robot: RobotSpec, motion: MotionLib, mdp: MDP, device: str,
                 gamma: float = 0.99, eval_mode: bool = False, max_episode_steps: int = 500, reset_noise: bool = True,
                 randomize: bool | None = None, fail_reset: float = 0.0, bin_fix: bool = False):
        self.device = dev = device
        self.scene = Scene(make_scene_cfg(robot, num_envs), device=dev)
        self.sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=self.scene.compile(), device=dev)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.robot = self.scene["robot"]; assert list(self.robot.joint_names) == list(robot.joint_names), self.robot.joint_names
        self.N, self.J, self.spec, self.motion, self.mdp, self.gamma = num_envs, robot.num_joints, robot, motion, mdp, gamma
        self.eval_mode, self.randomize = eval_mode, ((not eval_mode) if randomize is None else randomize)
        self.max_episode_steps, self.reset_noise = (max_episode_steps if not eval_mode else 10**9), (reset_noise and not eval_mode)
        self.default_q, self.alpha = self.robot.data.default_joint_pos[0].clone(), torch.tensor(robot.action_scale_list(), device=dev)
        self.has_vel, self.pos_mask, self.vel_scale, self.vel_lim = mdp.kin.has_vel, mdp.kin.pos_mask, self.alpha * mdp.kin.vel_mask.float(), None
        if robot.velocity_limit:
            assert len(robot.velocity_limit) == len(robot.velocity_joints)
            lim = dict(zip(robot.velocity_joints, robot.velocity_limit))
            self.vel_lim = torch.tensor([lim.get(n, float("inf")) for n in robot.joint_names], device=dev)
        self.xi_layout = self.layout = XiLayout(robot, dev); assert self.xi_layout.dim == mdp.xi_dim, (self.xi_layout.dim, mdp.xi_dim)
        self.xi = torch.zeros(self.N, self.xi_layout.dim, device=dev)
        self.randomizer = DomainRandomizer(robot, self.xi_layout, self, eval_mode=not self.randomize); self.randomizer.startup(self.xi)
        self.f, self.ep_step, self.start_bin = (torch.zeros(self.N, dtype=torch.long, device=dev) for _ in range(3))
        self.a_prev, self.ep_disc_ret, self.ep_ret = torch.zeros(self.N, self.J, device=dev), torch.zeros(self.N, device=dev), torch.zeros(self.N, device=dev)
        self.max_delay = max(int(robot.dr.action_delay_substeps[1]), 0)
        self._act_ring = torch.zeros(self.N, self.max_delay + 1, self.J, device=dev)
        self._env_ar = torch.arange(self.N, device=dev)
        cids_np = self.robot.indexing.ctrl_ids.cpu().numpy()
        mj_m = self.sim.mj_model
        g0 = torch.as_tensor(mj_m.actuator_gainprm[cids_np, 0], dtype=torch.float32, device=dev)
        kd_ = torch.as_tensor(-mj_m.actuator_biasprm[cids_np, 2], dtype=torch.float32, device=dev)
        self._kp = torch.where(mdp.kin.vel_mask, torch.zeros_like(g0), g0)
        self._kd = kd_
        self._kv = torch.where(mdp.kin.vel_mask, g0, torch.zeros_like(g0))
        self._tau_max = torch.as_tensor(np.abs(mj_m.actuator_forcerange[cids_np, 1]), dtype=torch.float32, device=dev).clamp(min=1e-6)
        wmax_seq = robot.joint_velocity_limit if robot.joint_velocity_limit else (float("inf"),) * self.J
        wmax = torch.tensor(wmax_seq, dtype=torch.float32, device=dev)
        self._inv_wmax = torch.where(torch.isfinite(wmax) & (wmax > 0), 1.0 / wmax, torch.zeros_like(wmax))
        self.pmsm_clip, self.motor_knee = True, float(MOTOR_KNEE)
        self._record_substep = bool(eval_mode)
        self._sub_qd = torch.zeros(DECIMATION, self.N, self.J, device=dev) if eval_mode else None
        self._sub_tau = torch.zeros(DECIMATION, self.N, self.J, device=dev) if eval_mode else None
        self.G_max, self.bin_G, self.bin_w_avg = MAX_STEP_REWARD / (1 - gamma), torch.zeros(motion.num_bins, device=dev), torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        self.fail_reset, self.bin_fix, self.focus_q, self.focus_share, self.focus_static, self.focus_share_t = fail_reset, bin_fix, None, 0.0, False, None
        self.aprev_ref, self.aprev_gate, self.exam, self.bin_fail = False, None, None, torch.zeros(motion.num_bins, device=dev)
        prev = torch.arange(motion.num_bins, device=dev) - 1
        self.bin_prev = torch.where((prev >= 0) & (motion.bin_clip[prev.clamp(min=0)] == motion.bin_clip), prev, prev + 1)
        self.done_eval, self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev), torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    @property
    def num_envs(self) -> int: return self.N

    def set_exam(self, n_ex: int, clips: torch.Tensor):
        assert not self.eval_mode
        self.exam = torch.arange(self.N, device=self.device) >= self.N - n_ex
        self.exam_clips, self.exam_sampler, self.exam_sampler_masked, self.n_ex, self.max_ep_base = clips, None, None, n_ex, self.max_episode_steps
        self.max_episode_steps = torch.where(self.exam, 10**9, self.max_episode_steps)
        ids = self.exam.nonzero(as_tuple=False).squeeze(-1); self.reset(ids, self.exam_frames(len(ids)))

    def set_exam_active(self, n_act: int) -> torch.Tensor:
        assert 0 <= n_act <= self.n_ex
        new = torch.arange(self.N, device=self.device) >= self.N - n_act; changed = new != self.exam
        self.exam.copy_(new); self.max_episode_steps.copy_(torch.where(self.exam, 10**9, self.max_ep_base)); return changed

    def exam_frames(self, n: int) -> torch.Tensor:
        return self.motion.clip_start[self.exam_sampler(n) if self.exam_sampler is not None else self.exam_clips[torch.randint(0, len(self.exam_clips), (n,), device=self.device)]]

    def state(self):
        idx = self.robot.indexing; root_q, root_v = self.sim.data.qpos[:, idx.free_joint_q_adr], self.sim.data.qvel[:, idx.free_joint_v_adr]
        R, d = quat_to_mat(root_q[:, 3:7]), self.robot.data; q = d.joint_pos * self.pos_mask if self.has_vel else d.joint_pos.clone()
        return (root_q[:, :3] - self.scene.env_origins, R, root_v[:, :3].clone(), (R @ root_v[:, 3:6].unsqueeze(-1)).squeeze(-1), q, d.joint_vel.clone())

    def sample_frames(self, n: int, gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        m, soft = self.motion, torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        if gate is None: self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        else: self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
        probs = 0.5 / m.num_bins + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        if self.fail_reset > 0:
            fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail); fail = fail / fail.sum().clamp(min=1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fail.sum() > 0, fail, probs)
        if self.focus_static: probs = (1 - self.focus_share_t) * probs + self.focus_share_t * self.focus_q
        elif self.focus_q is not None and self.focus_share > 0: probs = (1 - self.focus_share) * probs + self.focus_share * self.focus_q
        bins = torch.multinomial(probs, n, replacement=True); start, end = m.bin_start[bins], m.bin_end[bins]
        return start + (torch.rand(n, device=self.device) * (end - start).float()).long(), bins

    def _ref_reset_state(self, frames: torch.Tensor):
        c, n, dev = self.spec.dr, len(frames), self.device; p, R, v, w, q, qd = (x.clone() for x in self.motion.ref_state(frames))
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(n, device=dev).uniform_(-h, h) for h in half], -1)
            p, R, v, w = p + u(c.reset_pos), so3_exp(u(c.reset_rot)) @ R, v + u(c.reset_lin_vel), w + u(c.reset_ang_vel)
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0: qd = qd + torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel)
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        return p, R, v, w, (q * self.pos_mask if self.has_vel else q), qd

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0: return
        frames, bins = self.sample_frames(len(env_ids)) if frames is None else (frames, self.motion.frame_bin[frames])
        p, R, v, w, q, qd = self._ref_reset_state(frames); self.sim.reset(env_ids); self.scene.reset(env_ids)
        self.robot.write_root_link_pose_to_sim(torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), -1), env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim(q, env_ids=env_ids); self.robot.write_joint_velocity_to_sim(qd, env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids); self.f[env_ids], self.start_bin[env_ids] = frames, bins
        self.ep_step.index_fill_(0, env_ids, 0); self.a_prev.index_fill_(0, env_ids, 0.0)
        if self.aprev_ref and not self.eval_mode:
            first = frames == self.motion.clip_start[self.motion.clip_id[frames]]
            if self.aprev_gate is not None: first = first | ~self.aprev_gate
            self.a_prev[env_ids] = torch.where(first.unsqueeze(-1), 0.0, (q - self.default_q) / self.alpha)
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0); self.ep_ret.index_fill_(0, env_ids, 0.0); self.randomizer.reset(self.xi, env_ids)
        self._act_ring[env_ids] = self.a_prev[env_ids].unsqueeze(1)

    def use_static_focus(self):
        self.focus_static, self.focus_q, self.focus_share_t = True, torch.full((self.motion.num_bins,), 1.0 / self.motion.num_bins, device=self.device), torch.zeros((), device=self.device)

    def set_focus(self, q: torch.Tensor, share: float):
        if self.focus_static: self.focus_q.copy_(q); self.focus_share_t.fill_(share)
        else: self.focus_q, self.focus_share = q, share

    def reset_masked(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        assert not self.eval_mode
        N, dev, m, d, d1 = self.N, self.device, self.motion, mask, mask.unsqueeze(-1)
        if frames is None:
            frames, bins = self.sample_frames(N, gate=d.any())
            if self.exam is not None:
                n = self.n_ex; ex = self.exam[N - n :]
                ec = (self.exam_sampler_masked(d[N - n :] & ex) if self.exam_sampler_masked is not None else
                      self.exam_clips[(torch.rand(n, device=dev) * len(self.exam_clips)).long().clamp(max=len(self.exam_clips) - 1)])
                ef = m.clip_start[ec]; ef, eb = torch.where(ex, ef, frames[N - n :]), torch.where(ex, m.frame_bin[ef], bins[N - n :])
                frames, bins = torch.cat((frames[: N - n], ef)), torch.cat((bins[: N - n], eb))
        else: bins = m.frame_bin[frames]
        p, R, v, w, q, qd = self._ref_reset_state(frames); sim = self.sim; sim._reset_mask.copy_(d)
        with wp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and sim.reset_graph is not None: wp.capture_launch(sim.reset_graph)
            else: mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        ed = self.robot.data
        for t in (ed.joint_pos_target, ed.joint_vel_target, ed.joint_effort_target, ed.tendon_len_target, ed.tendon_vel_target, ed.tendon_effort_target, ed.site_effort_target):
            t.masked_fill_(d.view(-1, *([1] * (t.dim() - 1))), 0.0)
        idx, qpos, qvel = self.robot.indexing, sim.data.qpos, sim.data.qvel; pose = torch.cat((p + self.scene.env_origins, mat_to_quat(R)), -1)
        qpos[:, idx.free_joint_q_adr] = torch.where(d1, pose, qpos[:, idx.free_joint_q_adr])
        qvel[:, idx.free_joint_v_adr] = torch.where(d1, torch.cat((v, quat_apply_inverse(pose[:, 3:7], w)), -1), qvel[:, idx.free_joint_v_adr])
        qpos[:, idx.joint_q_adr], qvel[:, idx.joint_v_adr] = torch.where(d1, q, qpos[:, idx.joint_q_adr]), torch.where(d1, qd, qvel[:, idx.joint_v_adr])
        ed.joint_pos_target.copy_(torch.where(d1, q, ed.joint_pos_target)); self.f.copy_(torch.where(d, frames, self.f))
        self.ep_step.masked_fill_(d, 0); self.a_prev.masked_fill_(d1, 0.0)
        if self.aprev_ref and not self.eval_mode:
            mid = d & (frames != m.clip_start[m.clip_id[frames]])
            if self.aprev_gate is not None: mid = mid & self.aprev_gate
            self.a_prev.copy_(torch.where(mid.unsqueeze(-1), (q - self.default_q) / self.alpha, self.a_prev))
        self.start_bin.copy_(torch.where(d, bins, self.start_bin)); self.ep_disc_ret.masked_fill_(d, 0.0); self.ep_ret.masked_fill_(d, 0.0)
        self.randomizer.reset_masked(self.xi, d)
        self._act_ring.copy_(torch.where(d1.unsqueeze(1), self.a_prev.unsqueeze(1), self._act_ring))

    def step_tail_masked(self, out: dict) -> dict:
        assert self.bin_fix, "reset_masked needs --bin_fix"
        done, term, f = out["done"], out["term"], out["f"]; dw = (done & ~self.exam).float() if self.exam is not None else done.float()
        T = self.ep_step.float().clamp(min=1.0); G = self.ep_disc_ret + torch.where(term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma))
        fb = self.motion.frame_bin[f.clamp(max=self.motion.num_frames - 1)]; self.bin_G.copy_(_bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        if self.fail_reset > 0: self.bin_fail.copy_(_bin_ema_w(torch.where(dw.sum() > 0, self.bin_fail * 0.999, self.bin_fail), fb, term.float(), dw, 0.9))
        out.update(n_done=dw.sum(), ep_len_sum=(T * dw).sum(), ep_ret_norm_sum=(self.ep_ret / (T * MAX_STEP_REWARD) * dw).sum())
        self.reset_masked(done); return out

    def refresh(self): self.sim.forward()
    def observe(self) -> torch.Tensor: o = self.mdp.obs(self.state(), self.a_prev, self.xi, self.f); return self.mdp.add_noise(o) if self.randomize else o

    def step(self, a: torch.Tensor) -> dict:
        out = self.step_core(a)
        if self.eval_mode: self.failed_eval |= out["term"] & ~self.done_eval; self.done_eval |= out["done"]; return out
        return self.step_tail(out)

    def step_core(self, a: torch.Tensor) -> dict:
        S, f, xi, a_prev, ep_step = self.state(), self.f.clone(), self.xi.clone(), self.a_prev.clone(), self.ep_step.clone()
        dq0 = xi[:, self.xi_layout.slices["joint_offset"]]
        ps = xi[:, self.xi_layout.slices["pd_scale"]]
        d_idx = self.randomizer.delay_substeps.clamp(0, self.max_delay)
        idx = self.robot.indexing
        kp_eff, kd_eff, kv_eff = self._kp.unsqueeze(0) * ps, self._kd.unsqueeze(0) * ps, self._kv.unsqueeze(0) * ps
        k_m = 1.0 - self.motor_knee
        for s_i in range(DECIMATION):
            if self.max_delay > 0:
                self._act_ring.copy_(torch.cat((a.unsqueeze(1), self._act_ring[:, :-1]), 1))
                a_exec = self._act_ring[self._env_ar, d_idx]
            else:
                a_exec = a
            u_pos = self.default_q + dq0 + self.alpha * a_exec
            vt = self.vel_scale * a_exec if self.has_vel else None
            if self.has_vel and self.vel_lim is not None:
                vt = torch.minimum(torch.maximum(vt, -self.vel_lim), self.vel_lim)
            q_now = self.sim.data.qpos[:, idx.joint_q_adr]
            qd_now = self.sim.data.qvel[:, idx.joint_v_adr]
            if self._record_substep:
                self._sub_qd[s_i].copy_(qd_now)
            if self.pmsm_clip:
                w_r = qd_now * self._inv_wmax
                tau_lo = self._tau_max * torch.clamp((-1.0 - w_r) / k_m, -1.0, 1.0)
                tau_hi = self._tau_max * torch.clamp((1.0 - w_r) / k_m, -1.0, 1.0)
                u_lo = q_now + (tau_lo + kd_eff * qd_now) / kp_eff.clamp(min=1e-6)
                u_hi = q_now + (tau_hi + kd_eff * qd_now) / kp_eff.clamp(min=1e-6)
                u_pos = torch.where(self.mdp.kin.vel_mask, u_pos, torch.minimum(torch.maximum(u_pos, u_lo), u_hi))
                if self.has_vel:
                    v_lo = qd_now + tau_lo / kv_eff.clamp(min=1e-6)
                    v_hi = qd_now + tau_hi / kv_eff.clamp(min=1e-6)
                    vt = torch.minimum(torch.maximum(vt, v_lo), v_hi)
            self.robot.set_joint_position_target(u_pos)
            if self.has_vel:
                self.robot.set_joint_velocity_target(vt)
            self.scene.write_data_to_sim(); self.sim.step(); self.scene.update(PHYSICS_DT)
            if self._record_substep:
                self._sub_tau[s_i].copy_(self.sim.data.actuator_force[:, idx.ctrl_ids])
        S1, f1 = self.state(), (f + 1).clamp(max=self.motion.num_frames - 1)
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True); term = self.mdp.termination(S1, f1)
        done = term | (f1 >= self.motion.clip_end[self.motion.clip_id[f]]) | (ep_step + 1 >= self.max_episode_steps)
        out = {"s": flatten_state(S), "a": a.clone(), "a_prev": a_prev, "f": f, "s1": flatten_state(S1), "r": r, "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms, "cut": done}
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r; self.ep_ret += r; self.f, self.ep_step, self.a_prev = f1, ep_step + 1, a.clone(); return out

    def step_tail(self, out: dict) -> dict:
        done, term, f = out["done"], out["term"], out["f"]; ids, ids_ex = done.nonzero(as_tuple=False).squeeze(-1), None
        if self.exam is not None and len(ids) > 0: ex = self.exam[ids]; ids_ex, ids = ids[ex], ids[~ex]
        if len(ids) > 0:
            T = self.ep_step[ids].float().clamp(min=1.0); b = self.start_bin[ids]
            G = self.ep_disc_ret[ids] + torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            self.bin_G.copy_(_bin_ema(self.bin_G, b, G, 0.8)) if self.bin_fix else self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            if self.fail_reset > 0:
                fb = self.motion.frame_bin[f[ids].clamp(max=self.motion.num_frames - 1)]; self.bin_fail.mul_(0.999)
                self.bin_fail.copy_(_bin_ema(self.bin_fail, fb, term[ids].float(), 0.9)) if self.bin_fix else self.bin_fail.index_put_((fb,), 0.9 * self.bin_fail[fb] + 0.1 * term[ids].float())
            out["ep_len"], out["ep_ret_norm"] = T, self.ep_ret[ids] / (T * MAX_STEP_REWARD); self.reset(ids)
        if ids_ex is not None and len(ids_ex) > 0: self.reset(ids_ex, self.exam_frames(len(ids_ex)))
        return out
