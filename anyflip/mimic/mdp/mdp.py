"""Analytic MDP heads shared by the simulator and world model (state S = (p, R, v, w, q, qd))."""
from __future__ import annotations
from dataclasses import dataclass, replace
import torch
from .kinematics import Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import mat_to_6d, mat_to_quat, mm3, mv3, quat_to_mat, rot_angle_sq, yaw_mat
from .sensing import SensingCfg, obs_noise

CONTACT_Z, MAX_STEP_REWARD = 0.045, (4 * 1.0 + 2 * 0.5) * CONTROL_DT
state_dim = lambda J: 13 + 2 * J
obs_dim = lambda J: 3 * J + 12
inv_dim = lambda J: 13 + 2 * J

@dataclass
class RewardCfg:
    body_pos_std: float = 0.3; body_ori_std: float = 0.4; body_linvel_std: float = 1.0; body_angvel_std: float = 3.14
    root_pos_std: float = 0.3; root_ori_std: float = 0.4; w_action_rate: float = -0.1; w_joint_limit: float = -2.0
    w_joint_pos: float = 2.0; joint_pos_std: float = 0.20; w_root_ori_tight: float = 1.0; root_ori_tight_std: float = 0.14
    soft_q_limits: tuple[tuple[float, float], ...] = (); w_wheel_spin: float = -0.15; soft_limit_factor: float = 0.9
    term_height: float = 0.25; term_tilt: float = 0.8; term_ori: float = 0.0
    soft_tz: float = 0.02; soft_tt: float = 0.04; soft_to: float = 0.05; contact_width: float = 0.005
    LENGTHS = ("body_pos_std", "root_pos_std", "term_height", "soft_tz", "contact_width")

def reward_cfg(robot) -> RewardCfg:
    c, k = RewardCfg(), getattr(robot, "length_scale", 1.0)
    if k != 1.0: c = replace(c, **{n: getattr(c, n) * k for n in RewardCfg.LENGTHS})
    if getattr(robot, "term_ori", 0.0) > 0: c = replace(c, term_ori=robot.term_ori)
    return replace(c, term_height=max(0.025, min(c.term_height, 0.095)), soft_tz=max(0.0025, min(c.soft_tz, 0.010)),
                   root_pos_std=max(0.030, min(c.root_pos_std, 0.12)), body_pos_std=min(c.body_pos_std, 0.18),
                   root_ori_std=0.20, soft_q_limits=tuple(getattr(robot, "soft_q_limits", ())))

def flatten_state(S) -> torch.Tensor: p, R, v, w, q, qd = S; return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)
def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]

def invariant_features(S) -> torch.Tensor:
    p, R, v, w, q, qd = S; Rt = R.transpose(-1, -2)
    return torch.cat((p[..., 2:3], mat_to_6d(mm3(yaw_mat(R).transpose(-1, -2), R)), mv3(Rt, v), mv3(Rt, w), q, qd), -1)

class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg()):
        self.kin, self.motion, self.cfg, self.default_q = kin, motion, cfg, default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        if cfg.soft_q_limits and len(cfg.soft_q_limits) == default_q.shape[0]:
            ov = torch.tensor(cfg.soft_q_limits, dtype=self.soft_lo.dtype, device=self.soft_lo.device)
            self.soft_lo, self.soft_hi = torch.maximum(self.soft_lo, ov[:, 0]), torch.minimum(self.soft_hi, ov[:, 1])
            bad = self.soft_lo > self.soft_hi
            if bad.any(): m_fix = 0.5 * (self.soft_lo + self.soft_hi); self.soft_lo, self.soft_hi = torch.where(bad, m_fix, self.soft_lo), torch.where(bad, m_fix, self.soft_hi)
        dev, J = default_q.device, default_q.shape[0]
        self.num_j, self.obs_dim, self.xi_dim, self.critic_extra = J, obs_dim(J), xi_dim, J + len(kin.tracked_idx) * 3 + 9 + xi_dim
        self.obs_noise = obs_noise(sensing, J).to(dev)
        if kin.has_vel: self.obs_noise[:J] = self.obs_noise[:J] * kin.pos_mask
        self.feet: list[int] = []; self.contact_z = CONTACT_Z

    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        _, R, _, w, q, qd = S; Rt, dq0 = R.transpose(-1, -2), xi[..., 1 : 1 + q.shape[-1]]
        return torch.cat((q - self.default_q - dq0, qd, mv3(Rt, w), -R[..., 2, :], a_prev, mat_to_6d(mm3(Rt, self.motion.root_R[f]))), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor: return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0):
        c, m = self.cfg, self.motion; p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd * self.kin.pos_mask if self.kin.has_vel else qd)
        rbp, rbR, rbv, rbw = m.ref_bodies(f); rp, rR = m.root_p[f], m.root_R[f]
        dR, anchor = yaw_mat(mm3(R, rR.transpose(-1, -2))), torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp, ref_bR = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), rbp - rp.unsqueeze(-2)), mm3(dR.unsqueeze(-3), rbR)
        e_pos, e_ori = ((ref_bp - bp) ** 2).sum(-1).mean(-1), rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv, e_av = ((rbv - bv) ** 2).sum(-1).mean(-1), ((rbw - bw) ** 2).sum(-1).mean(-1)
        e_rp, e_ro = ((rp - p) ** 2).sum(-1), rot_angle_sq(rR, R)
        r_track = (torch.exp(-e_pos / c.body_pos_std**2) + torch.exp(-e_ori / c.body_ori_std**2) + torch.exp(-e_lv / c.body_linvel_std**2)
                   + torch.exp(-e_av / c.body_angvel_std**2) + 0.5 * torch.exp(-e_rp / c.root_pos_std**2) + 0.5 * torch.exp(-e_ro / c.root_ori_std**2))
        r_rate, r_lim = ((a - a_prev) ** 2).sum(-1), (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r_q = (c.w_joint_pos * ((torch.exp(-((m.q[f] - q) ** 2) / c.joint_pos_std**2) - 1.0) * self.kin.pos_mask).sum(-1) / self.kin.pos_mask.sum().clamp_min(1.0)) if c.w_joint_pos != 0.0 else 0.0
        r_ro = c.w_root_ori_tight * (torch.exp(-e_ro / c.root_ori_tight_std**2) - 1.0) if c.w_root_ori_tight != 0.0 else 0.0
        r = (r_track + r_q + r_ro + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if self.kin.has_vel and c.w_wheel_spin != 0.0:
            c_w = torch.sigmoid((self.kin.vel_contact_z - bp[..., self.kin.vel_body_idx, 2]) / c.contact_width)
            v_hub = (bv[..., self.kin.vel_body_idx, :2].pow(2).sum(-1) + 1e-6).sqrt()
            v_allow = (1.25 * c_w * v_hub + 0.03 * c_w + 1e-3).detach(); d = 0.25
            v_ex = torch.relu(((qd[..., self.kin.vel_idx] * self.kin.vel_radius).pow(2) + 1e-6).sqrt() - v_allow)
            u_ex = torch.relu((a[..., self.kin.vel_idx].pow(2) + 1e-6).sqrt() - v_allow)
            r = r + c.w_wheel_spin * ((v_ex.pow(2) + d * d).sqrt() - d + 0.5 * ((u_ex.pow(2) + d * d).sqrt() - d)).sum(-1) * CONTROL_DT
        if w_contact > 0:
            c_sim = torch.sigmoid((self.contact_z - bp[..., self.feet, 2]) / c.contact_width)
            rc = getattr(m, "ref_contact", None)
            c_ref = rc[f] if rc is not None else (rbp[..., self.feet, 2] < self.contact_z).float()
            r = r + w_contact * ((1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-(bv[..., self.feet, :2] ** 2).sum(-1) / 0.3**2)).mean(-1) * CONTROL_DT
        if terms: return r, {"track": r_track * CONTROL_DT, "e_body_pos": e_pos, "e_body_ori": e_ori, "e_root_pos": e_rp, "action_rate": r_rate, "joint_limit": r_lim}
        return r

    def _err_root(self, S, f):
        p, R = S[0], S[1]; rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        return (rp[..., 2] - p[..., 2]).abs(), (rR[..., 2, 2] - R[..., 2, 2]).abs(), rR, R

    def termination(self, S, f) -> torch.Tensor:
        e_z, e_tilt, rR, R = self._err_root(S, f); term = (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)
        return term | (rot_angle_sq(rR, R) > self.cfg.term_ori**2) if self.cfg.term_ori > 0 else term

    def danger(self, S, f) -> torch.Tensor:
        e_z, e_tilt, rR, R = self._err_root(S, f); d = torch.maximum(e_z / self.cfg.term_height, e_tilt / self.cfg.term_tilt)
        return torch.maximum(d, rot_angle_sq(rR, R).sqrt() / self.cfg.term_ori) if self.cfg.term_ori > 0 else d

    def soft_termination(self, S, f, tz: float | None = None, tt: float | None = None, scale: float = 1.0) -> torch.Tensor:
        e_z, e_tilt, rR, R = self._err_root(S, f); tz, tt = self.cfg.soft_tz if tz is None else tz, self.cfg.soft_tt if tt is None else tt
        alive = (1 - torch.sigmoid((e_z - scale * self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - scale * self.cfg.term_tilt) / tt))
        if self.cfg.term_ori > 0: alive = alive * (1 - torch.sigmoid((rot_angle_sq(rR, R).sqrt() - scale * self.cfg.term_ori) / self.cfg.soft_to))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        m = self.motion; p, R, v, w, q, qd = S; Ht, rp, rR = yaw_mat(R).transpose(-1, -2), m.root_p[f], m.root_R[f]
        bp, dR = self.kin.forward(p, R, v, w, q, qd)[0], yaw_mat(mm3(R, rR.transpose(-1, -2)))
        ref_bp = torch.cat((p[..., :2], rp[..., 2:3]), -1).unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.ref_bodies(f)[0] - rp.unsqueeze(-2))
        return torch.cat((invariant_features(S), m.q[f] - q, mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2), mv3(Ht, rp - p), mat_to_6d(mm3(R.transpose(-1, -2), rR)), xi), -1)
