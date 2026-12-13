"""Sagittal-plane (left-right) mirror of states, actions, and sim context xi."""
from __future__ import annotations
import torch
from anyflip.mimic.task import RobotSpec

class Mirror:
    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str):
        names = list(robot.joint_names)
        if robot.mirror is not None:
            perm, sign = list(robot.mirror[0]), [float(x) for x in robot.mirror[1]]
            assert sorted(perm) == list(range(len(names))) and len(sign) == len(names), "RobotSpec.mirror"
        else:
            perm = [names.index(n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")) for n in names]
            sign = [-1.0 if ("_roll_" in n or "_yaw_" in n) else 1.0 for n in names]
        self.perm, self.sign = torch.tensor(perm, device=device), torch.tensor(sign, device=device)
        self.M, self.xi_slices = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device)), xi_slices
        assert not (set(xi_slices) - {"friction", "joint_offset", "com", "delay", "mass_scale", "pd_scale"}), f"unsupported xi_slices {set(xi_slices)}"

    def joints(self, x: torch.Tensor) -> torch.Tensor: return x[..., self.perm] * self.sign
    def state(self, S): p, R, v, w, q, qd = S; M = self.M; return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))
    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out, sl, c = xi.clone(), self.xi_slices["joint_offset"], self.xi_slices["com"]
        out[..., sl], out[..., c.start + 1] = self.joints(xi[..., sl]), -xi[..., c.start + 1]; return out
