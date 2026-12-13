"""MuonAdam optimizer: Muon on hidden MLP matrices (matched to Adam RMS), Adam elsewhere."""
from __future__ import annotations
import torch, torch.nn as nn

class MuonAdam:
    def __init__(self, model: nn.Module, mlps: list[nn.Module], lr: float, betas=(0.9, 0.95), fused: bool = True, capturable: bool = False):
        hidden = {id(l.weight) for m in mlps for l in [x for x in m.modules() if isinstance(x, nn.Linear)][1:-1]}
        muon = [p for p in model.parameters() if id(p) in hidden]
        adam = [p for p in model.parameters() if id(p) not in hidden and p.requires_grad]
        self.capturable = capturable
        if capturable:
            dev = muon[0].device
            self.muon = torch.optim.Muon(muon, lr=torch.tensor(float(lr), device=dev), weight_decay=0.0, adjust_lr_fn="match_rms_adamw")
            self.adam = torch.optim.Adam(adam, lr=torch.tensor(float(lr), device=dev), betas=betas, fused=True, capturable=True)
        else:
            self.muon = torch.optim.Muon(muon, lr=lr, weight_decay=0.0, adjust_lr_fn="match_rms_adamw")
            self.adam = torch.optim.Adam(adam, lr=lr, betas=betas, fused=fused)

    @property
    def param_groups(self): return self.muon.param_groups + self.adam.param_groups
    def zero_grad(self, set_to_none: bool = True): self.muon.zero_grad(set_to_none=set_to_none); self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _muon_step_tensor_lr(self, ok: torch.Tensor | None = None):
        from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz
        for g in self.muon.param_groups:
            assert g["weight_decay"] == 0.0
            for p in g["params"]:
                if p.grad is None: continue
                buf = self.muon.state[p].setdefault("momentum_buffer", torch.zeros_like(p.grad, memory_format=torch.preserve_format))
                if ok is None: buf.lerp_(p.grad, 1 - g["momentum"])
                else: buf.copy_(torch.where(ok, buf.lerp(p.grad, 1 - g["momentum"]), buf))
                upd = _zeropower_via_newtonschulz(p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf, g["ns_coefficients"], g["ns_steps"], g["eps"])
                d = upd.to(p.dtype) * (g["lr"] * -_adjust_lr(1.0, g["adjust_lr_fn"], p.shape))
                p.add_(d if ok is None else torch.where(ok, d, 0.0))

    @torch.no_grad()
    def step(self, ok: torch.Tensor | None = None):
        if ok is not None:
            if self.capturable: self._muon_step_tensor_lr(ok)
            else:
                ps = [p for g in self.muon.param_groups for p in g["params"] if p.grad is not None]
                for p in ps: self.muon.state[p].setdefault("momentum_buffer", torch.zeros_like(p.grad, memory_format=torch.preserve_format))
                ts = ps + [self.muon.state[p]["momentum_buffer"] for p in ps]; keep = [t.clone() for t in ts]; self.muon.step()
                for t, k in zip(ts, keep): t.copy_(torch.where(ok, t, k))
            assert self.adam.defaults["fused"], "a gated step needs fused Adam"
            self.adam.found_inf = (~ok).float()
            try: self.adam.step()
            finally: self.adam.found_inf = None
            return
        self._muon_step_tensor_lr() if self.capturable else self.muon.step(); self.adam.step()

    def state_dict(self): return {"muon": self.muon.state_dict(), "adam": self.adam.state_dict()}
    def load_state_dict(self, sd: dict):
        lrs = [g["lr"] for g in self.param_groups]
        self.muon.load_state_dict(sd["muon"]); self.adam.load_state_dict(sd["adam"])
        if self.capturable:
            for g, lr in zip(self.param_groups, lrs): lr.fill_(float(g["lr"])); g["lr"] = lr
