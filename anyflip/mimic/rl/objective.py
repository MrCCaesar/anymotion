"""Actor objective over an imagined horizon: discounted rewards with survival weights and critic bootstrap."""
from __future__ import annotations
import torch

def actor_objective(r: torch.Tensor, d: torch.Tensor, v_boot: torch.Tensor | None, gamma: float, boot_coef: float = 1.0, loop_cumprod: bool = False):
    H, B = r.shape
    if loop_cumprod:
        acc, cs = torch.ones_like(d[0]), []
        for t in range(H): acc = acc * (1 - d[t]); cs.append(acc)
        alive = torch.stack(cs)
    else: alive = torch.cumprod(1 - d, 0)
    c_t = torch.cat((torch.ones(1, B, device=r.device), alive[:-1]), 0)
    J = ((gamma ** torch.arange(H, device=r.device, dtype=torch.float32).unsqueeze(-1)) * c_t * r).sum(0); c = alive[-1]
    if v_boot is not None: boot = (gamma**H) * c * v_boot; J = J + (boot if boot_coef == 1.0 else boot_coef * boot)
    return J, c_t, c
