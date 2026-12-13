"""World model, policy (motion encoder + shared decoder), and critic."""
from __future__ import annotations
import torch, torch.nn as nn
from anyflip.mimic.mdp.mdp import inv_dim, invariant_features
from anyflip.mimic.mdp.rotations import mm3, mv3, so3_exp, so3_log, yaw_mat

AMP_DTYPE: torch.dtype | None = None

def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm: layers.append(nn.LayerNorm(h))
        layers.append(act()); d = h
    return nn.Sequential(*layers, nn.Linear(d, out))

def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None: return net(x)
    with torch.autocast("cuda", dtype=AMP_DTYPE): return net(x).float()

class RunningNorm(nn.Module):
    no_sync: bool = False
    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim)); self.register_buffer("var", torch.ones(dim)); self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        if not RunningNorm.no_sync and self.count >= self.max_count: return
        n = x.shape[0]; m, v, tot = x.mean(0), x.var(0, unbiased=False), self.count + n; delta = m - self.mean
        mean, var = self.mean + delta * n / tot, (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        if RunningNorm.no_sync:
            live = self.count < self.max_count
            self.mean.copy_(torch.where(live, mean, self.mean)); self.var.copy_(torch.where(live, var, self.var)); self.count.copy_(torch.where(live, tot, self.count))
        else: self.mean.copy_(mean); self.var, self.count = var, tot

    def forward(self, x): return (x - self.mean) / torch.sqrt(self.var + self.eps**2)
    def std(self): return torch.sqrt(self.var + self.eps**2)

class WorldModel(nn.Module):
    """Deterministic semi-implicit delay-Markovian dynamics s_{t+1} = f(s_t, a_t, a_{t-1}, xi)."""
    DRIFT_W = 0.625
    def __init__(self, num_j: int, xi_dim: int, hidden=(2048, 2048, 2048), dt: float = 0.02, pos_mask: torch.Tensor | None = None):
        super().__init__()
        self.num_j, self.dt, self.in_dim, self.out_dim = num_j, dt, inv_dim(num_j) + 2 * num_j + xi_dim, 12 + 2 * num_j
        self.net = mlp(self.in_dim, list(hidden), self.out_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
        self.in_norm, self.out_norm, self.inc_norm = RunningNorm(self.in_dim), RunningNorm(self.out_dim, eps=1e-4), RunningNorm(self.out_dim, eps=1e-4)
        if pos_mask is not None and not bool(pos_mask.all()): self.register_buffer("pos_mask", pos_mask.float().clone(), persistent=False)
        else: self.pos_mask = None

    def inputs(self, S, a, a_prev, xi_n): return torch.cat((invariant_features(S), a, a_prev, xi_n), -1)
    def _drift(self, S, v1, w1, qd1):
        _, R, v, w, _, qd = S; a, b = self.dt * (1 - self.DRIFT_W), self.dt * self.DRIFT_W
        return mv3(yaw_mat(R).transpose(-1, -2), a * v + b * v1), mv3(R.transpose(-1, -2), a * w + b * w1), a * qd + b * qd1

    def targets(self, S, S1):
        dp, dth, dv, dw, dq, dqd = self.increments(S, S1).split((3, 3, 3, 3, self.num_j, self.num_j), -1)
        gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
        if self.pos_mask is not None: gq = gq * self.pos_mask
        return torch.cat((dp - gp, dth - gth, dv, dw, dq - gq, dqd), -1)

    @staticmethod
    def increments(S, S1):
        p, R, v, w, q, qd = S; p1, R1, v1, w1, q1, qd1 = S1; Rt = R.transpose(-1, -2)
        return torch.cat((mv3(yaw_mat(R).transpose(-1, -2), p1 - p), so3_log(mm3(Rt, R1)), mv3(Rt, v1 - v), mv3(Rt, w1 - w), q1 - q, qd1 - qd), -1)

    @staticmethod
    def state_error(S_hat, S): return WorldModel.increments(S, S_hat)
    def step(self, S, a, a_prev, xi_n): return self.integrate(S, run_mlp(self.net, self.in_norm(self.inputs(S, a, a_prev, xi_n))) * self.out_norm.std() + self.out_norm.mean)
    def integrate(self, S, d):
        p, R, v, w, q, qd = S; dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, self.num_j, self.num_j), -1)
        v1, w1, qd1 = v + mv3(R, dv), w + mv3(R, dw), qd + dqd; gp, gth, gq = self._drift(S, v1, w1, qd1)
        dp, dth, dq = dp + gp, dth + gth, dq + gq
        if self.pos_mask is not None: dq = dq * self.pos_mask
        return p + mv3(yaw_mat(R), dp), mm3(R, so3_exp(dth)), v1, w1, q + dq, qd1

class Policy(nn.Module):
    def __init__(self, obs_dim: int, goal_dim: int, act_dim: int, hist: int = 10, z_dim: int = 32,
                 enc_hidden=(2048, 1024, 512, 256), dec_hidden=(2048, 1024, 512, 256), ref_skip=None):
        super().__init__()
        self.hist, self.ref_off = hist, None
        if ref_skip is not None:
            self.ref_off = ref_skip[0]
            self.register_buffer("ref_q0", torch.tensor(ref_skip[1], dtype=torch.float32))
            self.register_buffer("ref_alpha", torch.tensor(ref_skip[2], dtype=torch.float32))
        self.enc, self.dec = mlp(goal_dim, list(enc_hidden), z_dim), mlp(z_dim + obs_dim * hist, list(dec_hidden), act_dim)
        with torch.no_grad(): self.dec[-1].weight.mul_(0.01); self.dec[-1].bias.zero_()
        self.obs_norm, self.goal_norm = RunningNorm(obs_dim), RunningNorm(goal_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        a = run_mlp(self.dec, torch.cat((self.encode(goal) if z is None else z, self.obs_norm(obs_hist).flatten(-2)), -1))
        return a + (goal[..., self.ref_off : self.ref_off + a.shape[-1]] - self.ref_q0) / self.ref_alpha if self.ref_off is not None else a

    def encode(self, goal: torch.Tensor) -> torch.Tensor: return torch.tanh(run_mlp(self.enc, self.goal_norm(goal)))

def policy_ref_skip(a_: dict, robot):
    if not a_.get("pi_ref_skip", False): return None
    from anyflip.mimic.mdp.motion import GOAL_Q_OFFSET
    return (GOAL_Q_OFFSET, robot.default_joint_pos_list(), robot.action_scale_list())

def policy_kwargs(a_: dict, robot) -> dict: return {"ref_skip": policy_ref_skip(a_, robot)}

class Critic(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__(); self.net, self.norm = mlp(in_dim, [256, 128], 1), RunningNorm(in_dim)
    def forward(self, x): return run_mlp(self.net, self.norm(x)).squeeze(-1)
