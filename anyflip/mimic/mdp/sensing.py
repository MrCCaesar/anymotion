"""Policy observation noise configuration (Table A.1 uniform half-widths)."""
from __future__ import annotations
from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class SensingCfg:
    noise_joint_pos: float = 0.01; noise_joint_vel: float = 0.5; noise_ang_vel: float = 0.2
    noise_gravity: float = 0.05; noise_ref_ori: float = 0.05

def obs_noise(cfg: SensingCfg, J: int) -> torch.Tensor:
    return torch.cat((torch.full((J,), cfg.noise_joint_pos), torch.full((J,), cfg.noise_joint_vel), torch.full((3,), cfg.noise_ang_vel),
                      torch.full((3,), cfg.noise_gravity), torch.zeros(J), torch.full((6,), cfg.noise_ref_ori)))
