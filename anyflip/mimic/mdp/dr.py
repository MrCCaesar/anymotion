"""Simulator domain randomization and sim-context (xi) layout."""
from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
import torch
if TYPE_CHECKING: from anyflip.mimic.task import RobotSpec

@dataclass(frozen=True)
class DomainRandCfg:
    friction_range: tuple[float, float] = (0.3, 1.2); friction_geoms: str | None = None
    joint_offset: dict[str, float] = field(default_factory=lambda: {".*": 0.01})
    action_delay_substeps: tuple[int, int] = (0, 4)
    mass_scale_range: tuple[float, float] = (0.90, 1.10)
    pd_gain_scale_range: tuple[float, float] = (0.85, 1.15)
    reset_pos: tuple[float, float, float] = (0.05, 0.05, 0.01); reset_rot: tuple[float, float, float] = (0.1, 0.1, 0.2)
    reset_lin_vel: tuple[float, float, float] = (0.5, 0.5, 0.2); reset_ang_vel: tuple[float, float, float] = (0.52, 0.52, 0.78)
    reset_joint_pos: float = 0.1; reset_joint_vel: float = 0.0

def _match(patterns: dict[str, float], names, default: float = 0.0) -> list[float]:
    out = []
    for n in names:
        val = default
        for pat, v in patterns.items():
            if re.fullmatch(pat, n): val = v
        out.append(val)
    return out

class XiLayout:
    """Slices of xi (friction, joint_offset, com, delay, mass_scale, pd_scale) and normalization."""
    def __init__(self, robot: RobotSpec, device: str):
        c, J = robot.dr, robot.num_joints
        lo, hi = c.friction_range
        d_lo, d_hi = c.action_delay_substeps
        m_lo, m_hi = c.mass_scale_range
        p_lo, p_hi = c.pd_gain_scale_range
        self.slices = {
            "friction": slice(0, 1),
            "joint_offset": slice(1, 1 + J),
            "com": slice(1 + J, 4 + J),
            "delay": slice(4 + J, 5 + J),
            "mass_scale": slice(5 + J, 6 + J),
            "pd_scale": slice(6 + J, 7 + J),
        }
        centers = [(lo + hi) / 2] + [0.0] * (J + 3) + [(d_lo + d_hi) / 2, (m_lo + m_hi) / 2, (p_lo + p_hi) / 2]
        scales = ([(hi - lo) / 2] + [max(h, 1e-6) for h in _match(c.joint_offset, robot.joint_names)] + [0.05] * 3
                  + [max((d_hi - d_lo) / 2, 1.0), max((m_hi - m_lo) / 2, 1e-6), max((p_hi - p_lo) / 2, 1e-6)])
        self.dim, self.center, self.scale = len(centers), torch.tensor(centers, device=device), torch.tensor(scales, device=device)

    def normalize(self, xi: torch.Tensor) -> torch.Tensor: return (xi - self.center) / self.scale
    def get(self, xi: torch.Tensor, name: str) -> torch.Tensor: return xi[..., self.slices[name]]

class DomainRandomizer:
    """Samples and applies per-env friction, CoM, mass, PD-gain, and per-episode joint offsets & action delay into xi."""
    def __init__(self, robot: RobotSpec, layout: XiLayout, env, eval_mode: bool):
        self.cfg, self.spec, self.layout, self.env, self.eval_mode = robot.dr, robot, layout, env, eval_mode
        c, sim, ent, dev = self.cfg, env.sim, env.robot, env.device; self.J = robot.num_joints
        self.com_body_id = ent.indexing.body_ids[ent.find_bodies(robot.com_body)[0][0]]
        self.robot_body_ids = ent.indexing.body_ids
        self.ctrl_ids = ent.indexing.ctrl_ids
        self.joint_offset_half = torch.tensor(_match(c.joint_offset, robot.joint_names), device=dev)
        self.friction_geoms = (ent.indexing.geom_ids if c.friction_geoms is None else
                               ent.indexing.geom_ids[[i for i, n in enumerate(ent.geom_names) if re.fullmatch(c.friction_geoms, n)]])
        self.ground_geoms = torch.nonzero(torch.as_tensor(sim.mj_model.geom_bodyid == 0, device=dev)).flatten()
        self.delay_substeps = torch.zeros(env.num_envs, dtype=torch.long, device=dev)
        sim.expand_model_fields(("geom_friction",) if eval_mode else
                                ("body_ipos", "geom_friction", "body_mass", "body_inertia", "actuator_gainprm", "actuator_biasprm"))

    def _sample_delay(self, n: int, dev) -> torch.Tensor:
        d_lo, d_hi = self.cfg.action_delay_substeps
        span = max(int(d_hi) - int(d_lo) + 1, 1)
        return (torch.rand(n, device=dev) * span).long().clamp(max=span - 1) + int(d_lo)

    def startup(self, xi: torch.Tensor):
        c, sim, N, dev, sl = self.cfg, self.env.sim, self.env.num_envs, self.env.device, self.layout.slices
        xi[:, sl["friction"]] = 1.0 if self.eval_mode else torch.empty(N, 1, device=dev).uniform_(*c.friction_range)
        sim.model.geom_friction[:, self.ground_geoms, 0] = 1.0 if self.eval_mode else c.friction_range[0]
        sim.model.geom_friction[:, self.friction_geoms, 0] = xi[:, sl["friction"]]
        if self.eval_mode:
            self.delay_substeps.zero_()
            xi[:, sl["delay"]] = 0.0
            xi[:, sl["mass_scale"]] = 1.0
            xi[:, sl["pd_scale"]] = 1.0
        else:
            com = torch.stack([torch.empty(N, device=dev).uniform_(lo, hi) for lo, hi in self.spec.com_range], -1)
            xi[:, sl["com"]] = com
            sim.model.body_ipos[:, self.com_body_id] = sim.get_default_field("body_ipos")[self.com_body_id] + com
            ms = torch.empty(N, 1, device=dev).uniform_(*c.mass_scale_range)
            xi[:, sl["mass_scale"]] = ms
            sim.model.body_mass[:, self.robot_body_ids] = sim.get_default_field("body_mass")[self.robot_body_ids] * ms
            sim.model.body_inertia[:, self.robot_body_ids] = sim.get_default_field("body_inertia")[self.robot_body_ids] * ms.unsqueeze(-1)
            ps = torch.empty(N, 1, device=dev).uniform_(*c.pd_gain_scale_range)
            xi[:, sl["pd_scale"]] = ps
            def_gain = sim.get_default_field("actuator_gainprm")[self.ctrl_ids]
            def_bias = sim.get_default_field("actuator_biasprm")[self.ctrl_ids]
            sim.model.actuator_gainprm[:, self.ctrl_ids, 0] = def_gain[:, 0] * ps
            sim.model.actuator_biasprm[:, self.ctrl_ids, 1:3] = def_bias[:, 1:3] * ps.unsqueeze(-1)
            self.delay_substeps.copy_(self._sample_delay(N, dev))
            xi[:, sl["delay"]] = self.delay_substeps.float().unsqueeze(-1)

    def reset_masked(self, xi: torch.Tensor, mask: torch.Tensor):
        if self.eval_mode: return
        sl, sld = self.layout.slices["joint_offset"], self.layout.slices["delay"]
        xi[:, sl] = torch.where(mask.unsqueeze(-1), (2 * torch.rand(xi.shape[0], self.J, device=xi.device) - 1) * self.joint_offset_half, xi[:, sl])
        d_new = self._sample_delay(xi.shape[0], xi.device)
        self.delay_substeps.copy_(torch.where(mask, d_new, self.delay_substeps))
        xi[:, sld] = self.delay_substeps.float().unsqueeze(-1)

    def reset(self, xi: torch.Tensor, env_ids: torch.Tensor):
        if self.eval_mode: return
        xi[env_ids, self.layout.slices["joint_offset"]] = (2 * torch.rand(len(env_ids), self.J, device=self.env.device) - 1) * self.joint_offset_half
        d_new = self._sample_delay(len(env_ids), self.env.device)
        self.delay_substeps[env_ids] = d_new
        xi[env_ids, self.layout.slices["delay"]] = d_new.float().unsqueeze(-1)
