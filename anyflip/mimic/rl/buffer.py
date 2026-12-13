"""Fixed-size GPU replay buffer of simulator transitions laid out as (time, env)."""
from __future__ import annotations
import torch
from anyflip.mimic.mdp.mdp import state_dim

def fields(num_j: int, xi_dim: int) -> dict:
    return {"s": (state_dim(num_j), torch.float32), "s1": (state_dim(num_j), torch.float32), "a": (num_j, torch.float32),
            "a_prev": (num_j, torch.float32), "xi": (xi_dim, torch.float32), "r": ((), torch.float32), "f": ((), torch.long),
            "ep_step": ((), torch.int32), "done": ((), torch.bool), "cut": ((), torch.bool)}

class ReplayBuffer:
    start_split = None
    def __init__(self, T: int, N: int, device: str, num_j: int, xi_dim: int):
        self.T, self.N, self.device, self.fields = T, N, device, fields(num_j, xi_dim)
        self.data = {k: torch.zeros((T, N) + ((shp,) if isinstance(shp, int) else shp), dtype=dt, device=device) for k, (shp, dt) in self.fields.items()}
        self.ptr, self.size, self.ptr_t, self.size_t = 0, 0, None, None

    def use_device_ptr(self, device_size: bool = False):
        self.ptr_t = torch.full((), self.ptr, dtype=torch.long, device=self.device)
        if device_size: self.size_t = torch.full((), self.size, dtype=torch.long, device=self.device)

    def _randint(self, n, B: int) -> torch.Tensor:
        return torch.randint(0, n, (B,), device=self.device) if self.size_t is None else torch.minimum((torch.rand(B, device=self.device) * n).long(), n - 1)

    def add_device(self, tr: dict):
        row = self.ptr_t.view(1)
        for k in self.fields: self.data[k].index_copy_(0, row, tr[k].unsqueeze(0).to(self.data[k].dtype))
        self.ptr_t.copy_((self.ptr_t + 1) % self.T); self.size_t.copy_(torch.clamp(self.size_t + 1, max=self.T))

    def advance_host(self): self.ptr, self.size = (self.ptr + 1) % self.T, min(self.size + 1, self.T)
    def _row(self, age: torch.Tensor) -> torch.Tensor:
        return ((self.ptr_t if self.ptr_t is not None else self.ptr) - (self.size_t if self.size_t is not None else self.size) + age) % self.T

    def sample_windows(self, B: int, k: int):
        t0 = self._randint((self.size_t if self.size_t is not None else self.size) - k + 1, B)
        rows = self._row(t0.unsqueeze(-1) + torch.arange(k, device=self.device))
        e = torch.randint(0, self.N, (B,), device=self.device).unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, e] for key in ("s", "s1", "a", "a_prev", "xi", "cut", "f")}
        out["mask"] = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - out["cut"].float()[:, :-1]), -1), -1); return out

    def sample_starts(self, B: int, hist: int):
        age = self._randint(self.size_t if self.size_t is not None else self.size, B)
        if self.start_split is None: env = torch.randint(0, self.N, (B,), device=self.device)
        else:
            n0, p = self.start_split
            e0 = (torch.rand(B, device=self.device) * n0).long().clamp(max=n0 - 1)
            e1 = n0 + (torch.rand(B, device=self.device) * (self.N - n0)).long().clamp(max=self.N - n0 - 1)
            env = torch.where(torch.rand(B, device=self.device) < p, e0, e1)
        return self.starts_at(age, env, hist)

    def starts_at(self, age: torch.Tensor, env: torch.Tensor, hist: int):
        row = self._row(age); ep_step = self.data["ep_step"][row, env].long()
        back = torch.minimum(torch.minimum(torch.arange(hist - 1, -1, -1, device=self.device).unsqueeze(0), ep_step.unsqueeze(-1)), age.unsqueeze(-1))
        hrows = self._row(age.unsqueeze(-1) - back); henv = env.unsqueeze(-1).expand_as(hrows); keys = ("s", "a_prev", "xi", "f")
        return {k: self.data[k][row, env] for k in keys}, {k: self.data[k][hrows, henv] for k in keys}
