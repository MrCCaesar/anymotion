"""BlinkMimic 2 Differentiable World-Model BPTT components generalized to 3D terrain, apparatus & multi-body scenes.

* ``DiffFK``: exact differentiable PyTorch forward kinematics matching MuJoCo ``d.xpos[body_ids]`` for arbitrary
  single- or multi-robot + apparatus MJCF trees.
* ``WorldModel``: semi-implicit residual dynamics ``s_{t+1} = f_psi(s_t, u_t, u_{t-1}, g_t, xi)`` on full scene state
  ``s = (qpos, qvel)`` with 6D free-joint rotations, full 3D root coordinates, ``SiLU`` + ``LayerNorm``
  MLP, and Welford ``RunningNorm`` statistics.
* ``Policy`` & ``Critic``: goal-conditioned residual policy + value critic trained via analytic BPTT gradients
  through the frozen ``WorldModel`` + ``DiffFK`` + differentiable ``SceneMDP``.
* ``ReplayBuffer`` & ``MuonAdam``: GPU ring buffer for windowed world-model rollouts and BPTT starts, plus Muon+Adam.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .sim import TrackingEnv


# ------------------------------------------------------------------ SO(3) / quaternion math
def mm3(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)


def mv3(A: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (A * v.unsqueeze(-2)).sum(-1)


def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ), dim=-1).reshape(*q.shape[:-1], 3, 3)


def mat_to_quat(m: torch.Tensor) -> torch.Tensor:
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = torch.sqrt(torch.clamp(1 + m00 + m11 + m22, min=1e-10)) / 2
    qx = torch.sqrt(torch.clamp(1 + m00 - m11 - m22, min=1e-10)) / 2
    qy = torch.sqrt(torch.clamp(1 - m00 + m11 - m22, min=1e-10)) / 2
    qz = torch.sqrt(torch.clamp(1 - m00 - m11 + m22, min=1e-10)) / 2
    cands = torch.stack((
        torch.stack((qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)), -1),
        torch.stack(((m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)), -1),
        torch.stack(((m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)), -1),
        torch.stack(((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz), -1),
    ), dim=-2)
    idx = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
    q = F.normalize(torch.gather(cands, -2, idx[..., None, None].expand(*idx.shape, 1, 4)).squeeze(-2), dim=-1)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*v.shape[:-1], 3, 3)


def so3_exp(v: torch.Tensor) -> torch.Tensor:
    t2 = (v * v).sum(-1, keepdim=True)
    th = torch.sqrt(t2 + 1e-12)
    sm = t2 < 1e-8
    a = torch.where(sm, 1.0 - t2 / 6.0, torch.sin(th) / th)
    b = torch.where(sm, 0.5 - t2 / 24.0, (1.0 - torch.cos(th)) / (t2 + 1e-12))
    K = skew(v)
    return torch.eye(3, device=v.device, dtype=v.dtype).expand(K.shape) + a[..., None] * K + b[..., None] * mm3(K, K)


def so3_log(R: torch.Tensor) -> torch.Tensor:
    q = mat_to_quat(R)
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    sh = torch.linalg.norm(v, dim=-1, keepdim=True)
    return v * torch.where(sh < 1e-6, 2.0 / torch.clamp(q[..., :1], min=1e-6),
                           2.0 * torch.atan2(sh, q[..., :1]) / (sh + 1e-12))


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    x, y, z = axis.unbind(-1)
    c, s = torch.cos(angle), torch.sin(angle)
    C = 1.0 - c
    return torch.stack((
        c + x * x * C, x * y * C - z * s, x * z * C + y * s,
        y * x * C + z * s, c + y * y * C, y * z * C - x * s,
        z * x * C - y * s, z * y * C + x * s, c + z * z * C,
    ), -1).reshape(*angle.shape, 3, 3)


def rot_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    tr = (Ra * Rb).sum((-1, -2))
    return torch.arccos(torch.clamp(0.5 * (tr - 1.0), -1.0 + 1e-6, 1.0 - 1e-6))


# ------------------------------------------------------------------ Differentiable FK
class DiffFK(nn.Module):
    """Exact differentiable PyTorch forward kinematics for MuJoCo free+hinge kinematic chains."""

    def __init__(self, mj_model, body_ids: np.ndarray, device: torch.device, extra_bodies=()):
        super().__init__()
        need: set[int] = set()
        for b in [int(x) for x in body_ids] + [int(x) for x in extra_bodies]:
            c = b
            while c > 0:
                need.add(c)
                c = int(mj_model.body_parentid[c])
        order = sorted(need)
        b2i = {0: -1, **{b: i for i, b in enumerate(order)}}
        self.order = order
        self.out_idx = [b2i[int(b)] for b in body_ids]
        self.parent_i = [b2i[int(mj_model.body_parentid[b])] for b in order]
        # Map any MuJoCo body_id -> index in [order..., world]; unvisited ids map to world slot
        world_slot = len(order)
        body_to_idx = np.full(int(mj_model.nbody), world_slot, dtype=np.int64)
        for b, i in b2i.items():
            if b > 0:
                body_to_idx[b] = i
        self.register_buffer('body_to_idx', torch.from_numpy(body_to_idx).to(device))
        self.register_buffer('_world_p', torch.zeros(1, 3, device=device))
        self.register_buffer('_world_R', torch.eye(3, device=device).unsqueeze(0))
        bpos = np.stack([mj_model.body_pos[b] for b in order]).astype(np.float32)
        bquat = np.stack([mj_model.body_quat[b] for b in order]).astype(np.float32)
        self.register_buffer('b_pos', torch.from_numpy(bpos).to(device))
        self.register_buffer('b_mat', quat_to_mat(torch.from_numpy(bquat).to(device)))
        jtype, qadr, jpos, jaxis, qref = [], [], [], [], []
        for b in order:
            jn = int(mj_model.body_jntnum[b])
            if jn == 0:
                jtype.append(-1); qadr.append(0); jpos.append(np.zeros(3)); jaxis.append(np.array([0., 0., 1.])); qref.append(0.0)
            else:
                j = int(mj_model.body_jntadr[b])
                jt = int(mj_model.jnt_type[j])
                qa = int(mj_model.jnt_qposadr[j])
                jtype.append(jt); qadr.append(qa)
                jpos.append(mj_model.jnt_pos[j])
                jaxis.append(mj_model.jnt_axis[j])
                qref.append(float(mj_model.qpos0[qa]) if jt == 3 else 0.0)
        self.jtype, self.qadr = jtype, qadr
        self.register_buffer('j_pos', torch.tensor(np.asarray(jpos, np.float32), device=device))
        self.register_buffer('j_axis', torch.tensor(np.asarray(jaxis, np.float32), device=device))
        self.register_buffer('q_ref', torch.tensor(np.asarray(qref, np.float32), device=device))

    def forward_all(self, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lead = qpos.shape[:-1]
        ps: list[torch.Tensor] = []
        Rs: list[torch.Tensor] = []
        for i in range(len(self.order)):
            jt, qa = self.jtype[i], self.qadr[i]
            if jt == 0:  # mjJNT_FREE
                p = qpos[..., qa:qa + 3]
                R = quat_to_mat(qpos[..., qa + 3:qa + 7])
            else:
                pi = self.parent_i[i]
                if pi < 0:
                    p0 = self.b_pos[i].expand(*lead, 3)
                    R0 = self.b_mat[i].expand(*lead, 3, 3)
                else:
                    Rp, pp = Rs[pi], ps[pi]
                    p0 = pp + mv3(Rp, self.b_pos[i])
                    R0 = mm3(Rp, self.b_mat[i])
                if jt == 3:  # mjJNT_HINGE
                    ang = qpos[..., qa] - self.q_ref[i]
                    Rj = axis_angle_to_mat(self.j_axis[i].expand(*lead, 3), ang)
                    R = mm3(R0, Rj)
                    jp = self.j_pos[i]
                    p = p0 + mv3(R0, jp) - mv3(R, jp)
                else:
                    p, R = p0, R0
            ps.append(p)
            Rs.append(R)
        xb = torch.stack([ps[k] for k in self.out_idx], dim=-2)
        all_p = torch.cat((torch.stack(ps, dim=-2), self._world_p.expand(*lead, 1, 3)), dim=-2)
        all_R = torch.cat((torch.stack(Rs, dim=-3), self._world_R.expand(*lead, 1, 3, 3)), dim=-3)
        return xb, all_p, all_R

    def forward(self, qpos: torch.Tensor) -> torch.Tensor:
        return self.forward_all(qpos)[0]


# ------------------------------------------------------------------ Networks & Normalization
AMP_DTYPE: torch.dtype | None = None


def run_mlp(net: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if AMP_DTYPE is None or x.device.type != 'cuda':
        return net(x)
    with torch.autocast('cuda', dtype=AMP_DTYPE):
        return net(x).float()


def mlp(inp: int, hidden: tuple[int, ...] | list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    return nn.Sequential(*layers, nn.Linear(d, out))


class RunningNorm(nn.Module):
    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        if x.shape[0] == 0:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        new_mean = self.mean + delta * (n / tot)
        new_var = (self.var * self.count + v * n + (delta ** 2) * (self.count * n / tot)) / tot
        live = self.count < self.max_count
        self.mean.copy_(torch.where(live, new_mean, self.mean))
        self.var.copy_(torch.where(live, new_var, self.var))
        self.count.copy_(torch.where(live, tot, self.count))

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps ** 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std()


class WorldModel(nn.Module):
    """Autonomous semi-implicit differentiable world model s_{t+1} = f_psi(s_t, u_t, u_{t-1}, g_t, xi).

    Receives exact physical actuator commands ``u_cur = u_base(f) + act_scale * a`` and
    ``u_prev = u_base(max(f - 1, 0)) + act_scale * a_prev`` plus active grip stretch vectors ``g_on * (anc - p)``,
    eliminating time/phase memorization on long multi-phase arenas while preserving exact BPTT gradients wrt ``a``.
    """

    DRIFT_W = 0.625

    def __init__(self, mj_model, nu: int, xi_dim: int, Tn: int, hidden=(1024, 1024, 1024), dt: float = 0.02, *,
                 r_base_ctrl: torch.Tensor | None = None, act_scale: torch.Tensor | None = None,
                 grip_fk: DiffFK | None = None, g_body: torch.Tensor | None = None,
                 g_local: torch.Tensor | None = None, g_kind_tether: torch.Tensor | None = None,
                 g_anchor_world: torch.Tensor | None = None, g_len: torch.Tensor | None = None):
        super().__init__()
        self.nq, self.nv, self.nu, self.xi_dim, self.Tn, self.dt = int(mj_model.nq), int(mj_model.nv), int(nu), int(xi_dim), int(Tn), float(dt)
        self.state_dim = self.nq + self.nv
        self.free_q, self.free_v, self.hinge_q, self.hinge_v = [], [], [], []
        spans: list[tuple] = []
        for j in range(mj_model.njnt):
            jt = int(mj_model.jnt_type[j])
            qa, va = int(mj_model.jnt_qposadr[j]), int(mj_model.jnt_dofadr[j])
            if jt == 0:
                self.free_q.append(qa); self.free_v.append(va)
                spans.append(('free', qa, va))
            elif jt in (2, 3):  # slide or hinge (1 qpos, 1 qvel)
                self.hinge_q.append(qa); self.hinge_v.append(va)
                if spans and spans[-1][0] == 'scalar' and spans[-1][2] == qa and spans[-1][4] == va:
                    _, qs, _, vs, _ = spans[-1]
                    spans[-1] = ('scalar', qs, qa + 1, vs, va + 1)
                else:
                    spans.append(('scalar', qa, qa + 1, va, va + 1))
        self._spans = tuple(spans)
        self.register_buffer('r_base_ctrl', torch.zeros(self.Tn, self.nu) if r_base_ctrl is None else r_base_ctrl.detach().clone().float())
        self.register_buffer('act_scale', torch.ones(self.nu) if act_scale is None else act_scale.detach().clone().float())
        self.ng = int(g_body.shape[0]) if g_body is not None else 0
        self.grip_fk = grip_fk
        if self.ng > 0:
            assert grip_fk is not None and g_local is not None and g_kind_tether is not None and g_anchor_world is not None and g_len is not None
            self.register_buffer('_g_body_idx', grip_fk.body_to_idx[g_body].clone())
            self.register_buffer('g_local', g_local.detach().clone().float())
            self.register_buffer('g_kind_tether', g_kind_tether.detach().clone().bool())
            self.register_buffer('g_anchor_world', g_anchor_world.detach().clone().float())
            self.register_buffer('g_len', g_len.detach().clone().float())
        self.feat_dim = 15 * len(self.free_q) + len(self.hinge_q) + self.nv
        self.in_dim = self.feat_dim + 2 * self.nu + 5 * self.ng + self.xi_dim
        self.out_dim = 2 * self.nv
        self.net = mlp(self.in_dim, list(hidden), self.out_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4)

    def state_features(self, s: torch.Tensor) -> torch.Tensor:
        qpos, qvel = s[..., :self.nq], s[..., self.nq:]
        lead = s.shape[:-1]
        parts = []
        for sp in self._spans:
            if sp[0] == 'free':
                qa, va = sp[1], sp[2]
                R = quat_to_mat(qpos[..., qa + 3:qa + 7])
                v_b = mv3(R.transpose(-1, -2), qvel[..., va:va + 3])
                parts.extend((qpos[..., qa:qa + 3], R[..., :, :2].reshape(*lead, 6), R[..., 2, :], v_b))
            else:
                parts.append(qpos[..., sp[1]:sp[2]])
        parts.append(qvel)
        return torch.cat(parts, -1)

    def _grip_features(self, s: torch.Tensor, ff: torch.Tensor, g_on: torch.Tensor,
                       g_anc_body: torch.Tensor, g_anc_local: torch.Tensor,
                       fk_poses: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        lead = s.shape[:-1]
        if fk_poses is None:
            _, all_p, all_R = self.grip_fk.forward_all(s[..., :self.nq])
        else:
            all_p, all_R = fk_poses
        pb = all_p.index_select(-2, self._g_body_idx)
        Rb = all_R.index_select(-3, self._g_body_idx)
        p_grip = pb + mv3(Rb, self.g_local)
        ab_idx = self.grip_fk.body_to_idx[g_anc_body]
        flat_p = all_p.reshape(-1, all_p.shape[-2], 3)
        flat_R = all_R.reshape(-1, all_R.shape[-3], 3, 3)
        flat_ab = ab_idx.reshape(-1, self.ng)
        ar = torch.arange(flat_p.shape[0], device=s.device).unsqueeze(-1)
        pa = flat_p[ar, flat_ab].reshape(*lead, self.ng, 3)
        Ra = flat_R[ar, flat_ab].reshape(*lead, self.ng, 3, 3)
        anc_dyn = pa + mv3(Ra, g_anc_local)
        t_mask = self.g_kind_tether.view(*([1] * len(lead)), self.ng)
        anc_w = torch.where(t_mask.unsqueeze(-1), self.g_anchor_world.view(*([1] * len(lead)), self.ng, 3), anc_dyn)
        dvec = anc_w - p_grip
        gon_f = g_on.float()
        dist = (dvec * dvec).sum(-1).add(1e-8).sqrt()
        stretch = torch.where(t_mask, dist - self.g_len[ff], dist)
        return torch.cat((gon_f, (gon_f.unsqueeze(-1) * dvec).reshape(*lead, 3 * self.ng), gon_f * stretch), -1)

    def inputs(self, s: torch.Tensor, a: torch.Tensor, a_prev: torch.Tensor, f: torch.Tensor, xi_n: torch.Tensor,
               g_on: torch.Tensor | None = None, g_anc_body: torch.Tensor | None = None,
               g_anc_local: torch.Tensor | None = None,
               fk_poses: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        ff = f.clamp(max=self.Tn - 1)
        ff_prev = (ff - 1).clamp(min=0)
        u_cur = self.r_base_ctrl[ff] + self.act_scale * a
        u_prev = self.r_base_ctrl[ff_prev] + self.act_scale * a_prev
        if self.ng > 0:
            gf = self._grip_features(s, ff, g_on, g_anc_body, g_anc_local, fk_poses=fk_poses)
            return torch.cat((self.state_features(s), u_cur, u_prev, gf, xi_n), -1)
        return torch.cat((self.state_features(s), u_cur, u_prev, xi_n), -1)

    def increments(self, s: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        q0, v0 = s[..., :self.nq], s[..., self.nq:]
        q1, v1 = s1[..., :self.nq], s1[..., self.nq:]
        parts = []
        for sp in self._spans:
            if sp[0] == 'free':
                qa = sp[1]
                R0, R1 = quat_to_mat(q0[..., qa + 3:qa + 7]), quat_to_mat(q1[..., qa + 3:qa + 7])
                parts.append(q1[..., qa:qa + 3] - q0[..., qa:qa + 3])
                parts.append(so3_log(mm3(R0.transpose(-1, -2), R1)))
            else:
                parts.append(q1[..., sp[1]:sp[2]] - q0[..., sp[1]:sp[2]])
        parts.append(v1 - v0)
        return torch.cat(parts, -1)

    def targets(self, s: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        inc = self.increments(s, s1)
        v0, v1 = s[..., self.nq:], s1[..., self.nq:]
        drift = self.dt * ((1.0 - self.DRIFT_W) * v0 + self.DRIFT_W * v1)
        return torch.cat((inc[..., :self.nv] - drift, inc[..., self.nv:]), -1)

    def integrate(self, s: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        q0, v0 = s[..., :self.nq], s[..., self.nq:]
        dp_c, dv = d[..., :self.nv], d[..., self.nv:]
        v1 = v0 + dv
        dq_tot = self.dt * ((1.0 - self.DRIFT_W) * v0 + self.DRIFT_W * v1) + dp_c
        q_parts = []
        for sp in self._spans:
            if sp[0] == 'free':
                qa, va = sp[1], sp[2]
                R0 = quat_to_mat(q0[..., qa + 3:qa + 7])
                q_parts.append(q0[..., qa:qa + 3] + dq_tot[..., va:va + 3])
                q_parts.append(mat_to_quat(mm3(R0, so3_exp(dq_tot[..., va + 3:va + 6]))))
            else:
                q_parts.append(q0[..., sp[1]:sp[2]] + dq_tot[..., sp[3]:sp[4]])
        q_parts.append(v1)
        return torch.cat(q_parts, -1)

    def step(self, s: torch.Tensor, a: torch.Tensor, a_prev: torch.Tensor, f: torch.Tensor, xi_n: torch.Tensor,
             g_on: torch.Tensor | None = None, g_anc_body: torch.Tensor | None = None,
             g_anc_local: torch.Tensor | None = None,
             fk_poses: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        raw = run_mlp(self.net, self.in_norm(self.inputs(s, a, a_prev, f, xi_n, g_on=g_on,
                                                         g_anc_body=g_anc_body, g_anc_local=g_anc_local,
                                                         fk_poses=fk_poses)))
        return self.integrate(s, raw * self.out_norm.std() + self.out_norm.mean)


class Policy(nn.Module):
    """BlinkMimic 2 goal-conditioned residual policy (single-tensor ``obs`` interface matching web/src/live.js)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (512, 512, 256), hist: int = 1):
        super().__init__()
        self.obs_dim, self.act_dim, self.hidden, self.hist = int(obs_dim), int(act_dim), tuple(hidden), int(hist)
        self.in_dim = self.obs_dim * self.hist
        self.obs_norm = RunningNorm(self.in_dim)
        self.net = mlp(self.in_dim, list(hidden), act_dim, act=nn.ELU, layer_norm=True)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.01)
            self.net[-1].bias.zero_()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, torch.clamp(self.obs_norm(obs), -10.0, 10.0))

    def act(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.clamp(self.forward(obs), -4.0, 4.0)


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (512, 256)):
        super().__init__()
        self.norm = RunningNorm(in_dim)
        self.net = mlp(in_dim, list(hidden), 1, act=nn.ELU, layer_norm=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, torch.clamp(self.norm(x), -10.0, 10.0)).squeeze(-1)


# ------------------------------------------------------------------ Differentiable Scene MDP
class SceneMDP:
    """Differentiable PyTorch obs, tracking reward, and soft termination matching ``TrackingEnv`` exactly."""

    def __init__(self, env: TrackingEnv):
        self.env = env
        extra: list[int] = []
        if env.ng:
            extra.extend(int(b) for b in env.g_body.tolist())
            extra.extend(int(b) for b in env.g_anchor_body_ref.unique().tolist() if int(b) > 0)
        self.fk = DiffFK(env.m, env.ref.body_ids, env.dev, extra_bodies=extra)
        self.nq, self.Tn, self.ng = int(env.m.nq), env.Tn, env.ng
        self.w_mask = (~env.wheel).float()
        if self.ng:
            self._g_body_idx = self.fk.body_to_idx[env.g_body].clone()

    def _grip_pts_and_targets(self, all_p: torch.Tensor, all_R: torch.Tensor, ff: torch.Tensor):
        e = self.env
        pb = all_p.index_select(-2, self._g_body_idx)
        Rb = all_R.index_select(-3, self._g_body_idx)
        p = pb + mv3(Rb, e.g_local)
        ab = e.g_anchor_body_ref[ff]
        ab_idx = self.fk.body_to_idx[ab]
        ar = torch.arange(all_p.shape[0], device=all_p.device).unsqueeze(-1)
        xb, Rb_anc = all_p[ar, ab_idx], all_R[ar, ab_idx]
        dyn_pt = xb + mv3(Rb_anc, e.g_ref_anc_local[ff])
        tgt = torch.where((ab > 0).unsqueeze(-1), dyn_pt, e.g_ref_pt[ff])
        return p, tgt, ab, xb, Rb_anc

    @torch.no_grad()
    def latch_grips(self, s: torch.Tensor, f: torch.Tensor, g_on: torch.Tensor,
                    g_anc_body: torch.Tensor, g_anc_local: torch.Tensor,
                    fk_poses: tuple[torch.Tensor, torch.Tensor] | None = None):
        """Control-rate grip latch matching TrackingEnv._grip_latch for imagination rollouts."""
        if not self.ng:
            return g_on, g_anc_body, g_anc_local
        e = self.env
        ff = f.clamp(max=self.Tn - 1)
        act = e.g_active_ref[ff]
        if fk_poses is None:
            _, all_p, all_R = self.fk.forward_all(s[..., :self.nq])
        else:
            all_p, all_R = fk_poses
        p, tgt, ab, xb, Rb_anc = self._grip_pts_and_targets(all_p, all_R, ff)
        near = (p - tgt).norm(dim=-1) < e.capture_m
        new = act & ~g_on & (near | e.g_kind_tether.unsqueeze(0))
        loc = mv3(Rb_anc.transpose(-1, -2), p - xb)
        g_ab_nxt = torch.where(new, ab, g_anc_body)
        g_al_nxt = torch.where(new.unsqueeze(-1), loc, g_anc_local)
        g_on_nxt = (g_on | new) & act
        return g_on_nxt, g_ab_nxt, g_al_nxt

    def obs(self, s: torch.Tensor, f: torch.Tensor, a_prev: torch.Tensor,
            g_on: torch.Tensor | None = None, xb: torch.Tensor | None = None) -> torch.Tensor:
        e = self.env
        qpos, qvel = s[..., :self.nq], s[..., self.nq:]
        lead = s.shape[:-1]
        ff0 = f.clamp(max=self.Tn - 1)
        f1 = (f + 1).clamp(max=self.Tn - 1)
        f4 = (f + 4).clamp(max=self.Tn - 1)
        parts, Rt0 = [], None
        for k, (rq, rv) in enumerate(zip(e.root_q, e.root_v)):
            p, R = qpos[..., rq:rq + 3], quat_to_mat(qpos[..., rq + 3:rq + 7])
            Rt = R.transpose(-1, -2)
            if k == 0:
                Rt0 = Rt
            v_w, w_b = qvel[..., rv:rv + 3], qvel[..., rv + 3:rv + 6]
            for ff in (f1, f4):
                pr, Rr = e.r_qpos[ff, rq:rq + 3], e.r_rootR[k][ff]
                parts += [mv3(Rt, pr - p), mm3(Rt, Rr)[..., :2].reshape(*lead, 6)]
            vr = e.r_qvel[f1, rv:rv + 3]
            parts += [p[..., 2:3], R[..., 2, :], mv3(Rt, v_w), w_b,
                      mv3(Rt, vr), e.r_qvel[f1, rv + 3:rv + 6]]
        q, qd = qpos[..., e.a_qadr], qvel[..., e.a_vadr]
        qr0, qr1, qr4 = e.r_qpos[ff0][..., e.a_qadr], e.r_qpos[f1][..., e.a_qadr], e.r_qpos[f4][..., e.a_qadr]
        w = self.w_mask
        parts += [w * (q - qr0), w * (qr1 - q), w * (qr4 - q), 0.1 * qd, 0.1 * e.r_qvel[f1][..., e.a_vadr], a_prev]
        if xb is None:
            xb = self.fk(qpos)
        parts.append(mv3(Rt0.unsqueeze(-3), e.r_body[f1] - xb).reshape(*lead, -1))
        ph = ff0.float() / max(self.Tn - 1, 1)
        parts += [ph.unsqueeze(-1), torch.sin(2.0 * math.pi * ph).unsqueeze(-1), torch.cos(2.0 * math.pi * ph).unsqueeze(-1)]
        if self.ng:
            gon = e.g_active_ref[ff0].float() if g_on is None else g_on.float()
            parts += [gon, e.g_active_ref[f1].float()]
        return torch.cat(parts, -1).clamp(-100.0, 100.0)

    def reward_and_soft_term(self, s: torch.Tensor, f: torch.Tensor, a: torch.Tensor,
                             a_prev: torch.Tensor, xb: torch.Tensor | None = None,
                             fk_poses: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.env
        qpos, qvel = s[..., :self.nq], s[..., self.nq:]
        ff = f.clamp(max=self.Tn - 1)
        pos_l, ori_l, lv_l, av_l = [], [], [], []
        for k, (rq, rv) in enumerate(zip(e.root_q, e.root_v)):
            p, R = qpos[..., rq:rq + 3], quat_to_mat(qpos[..., rq + 3:rq + 7])
            v_w, w_b = qvel[..., rv:rv + 3], qvel[..., rv + 3:rv + 6]
            pos_l.append(((p - e.r_qpos[ff, rq:rq + 3]) ** 2).sum(-1).add(1e-8).sqrt())
            ori_l.append(rot_angle(R, e.r_rootR[k][ff]))
            lv_l.append(((v_w - e.r_qvel[ff, rv:rv + 3]) ** 2).sum(-1).add(1e-8).sqrt())
            av_l.append(((w_b - e.r_qvel[ff, rv + 3:rv + 6]) ** 2).sum(-1).add(1e-8).sqrt())
        e_pos = torch.stack(pos_l, -1).max(-1).values
        e_ori = torch.stack(ori_l, -1).max(-1).values
        e_lv = torch.stack(lv_l, -1).mean(-1)
        e_av = torch.stack(av_l, -1).mean(-1)
        w = self.w_mask
        dq = (qpos[..., e.a_qadr] - e.r_qpos[ff][..., e.a_qadr]) * w
        dqd = qvel[..., e.a_vadr] - e.r_qvel[ff][..., e.a_vadr]
        e_q = ((dq ** 2).sum(-1) / w.sum().clamp(min=1.0)).add(1e-8).sqrt()
        e_qd = (dqd ** 2).mean(-1).add(1e-8).sqrt()
        all_p = all_R = None
        if fk_poses is not None:
            all_p, all_R = fk_poses
        if xb is None:
            if self.ng and all_p is None:
                xb, all_p, all_R = self.fk.forward_all(qpos)
            else:
                xb = self.fk(qpos)
        b_err = ((xb - e.r_body[ff]) ** 2).sum(-1).add(1e-8).sqrt()
        e_bm, e_bx = b_err.mean(-1), b_err.max(-1).values
        r = (0.20 * torch.exp(-(e_pos / 0.20) ** 2) + 0.20 * torch.exp(-(e_ori / 0.40) ** 2)
             + 0.15 * torch.exp(-(e_q / 0.20) ** 2) + 0.05 * torch.exp(-(e_qd / 2.0) ** 2)
             + 0.15 * torch.exp(-(e_lv / 0.50) ** 2) + 0.05 * torch.exp(-(e_av / 1.50) ** 2)
             + 0.25 * torch.exp(-(e_bm / 0.12) ** 2) - 0.02 * ((a - a_prev) ** 2).mean(-1))
        if self.ng:
            if all_p is None:
                _, all_p, all_R = self.fk.forward_all(qpos)
            p_g, tgt_g, _, _, _ = self._grip_pts_and_targets(all_p, all_R, ff)
            d_g = ((p_g - tgt_g) ** 2).sum(-1).add(1e-8).sqrt()
            ff2 = (ff + 2).clamp(max=self.Tn - 1)
            act_f = ((e.g_active_ref[ff] | e.g_active_ref[ff2]) & (~e.g_kind_tether.unsqueeze(0))).float()
            gb = 0.5 * torch.exp(-(d_g / 0.25) ** 2) + 0.5 * torch.exp(-(d_g / 0.08) ** 2)
            r = r + 0.30 * (gb * act_f).sum(-1) / act_f.sum(-1).clamp(min=1.0)
        alive = ((1.0 - torch.sigmoid((e_pos - e.term_pos) / 0.04))
                 * (1.0 - torch.sigmoid((e_ori - e.term_ori) / 0.06))
                 * (1.0 - torch.sigmoid((e_bx - e.term_body) / 0.04)))
        return r, 1.0 - alive


def actor_objective(r: torch.Tensor, d: torch.Tensor, v_boot: torch.Tensor, gamma: float):
    H, B = r.shape
    acc, cs = torch.ones_like(d[0]), []
    for t in range(H):
        acc = acc * (1.0 - d[t])
        cs.append(acc)
    alive = torch.stack(cs)
    c_t = torch.cat((torch.ones(1, B, device=r.device), alive[:-1]), 0)
    disc = (gamma ** torch.arange(H, device=r.device, dtype=torch.float32)).unsqueeze(-1)
    J = (disc * c_t * r).sum(0) + (gamma ** H) * alive[-1] * v_boot
    return J, c_t, alive[-1]


# ------------------------------------------------------------------ Replay Buffer & Optimizer
class ReplayBuffer:
    def __init__(self, T: int, N: int, state_dim: int, act_dim: int, xi_dim: int, device: torch.device, ng: int = 0):
        self.T, self.N, self.device, self.ng = int(T), int(N), device, int(ng)
        spec = dict(s=(state_dim, torch.float32), s1=(state_dim, torch.float32), a=(act_dim, torch.float32),
                    a_prev=(act_dim, torch.float32), xi=(xi_dim, torch.float32), f=((), torch.long),
                    ep_step=((), torch.long), cut=((), torch.bool), bad=((), torch.bool))
        if self.ng > 0:
            spec.update(g_on=((self.ng,), torch.bool), g_anc_body=((self.ng,), torch.long),
                        g_anc_local=((self.ng, 3), torch.float32))
        self.data = {k: torch.zeros((T, N) + ((shp,) if isinstance(shp, int) else shp), dtype=dt, device=device)
                     for k, (shp, dt) in spec.items()}
        self.ptr, self.size = 0, 0

    def add(self, tr: dict):
        for k, buf in self.data.items():
            buf[self.ptr].copy_(tr[k].to(buf.dtype))
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        return (self.ptr - self.size + age) % self.T

    def sample_windows(self, B: int, k: int) -> dict:
        t0 = torch.randint(0, max(self.size - k + 1, 1), (B,), device=self.device)
        rows = self._row(t0.unsqueeze(-1) + torch.arange(k, device=self.device))
        e = torch.randint(0, self.N, (B,), device=self.device).unsqueeze(-1).expand_as(rows)
        keys = ('s', 's1', 'a', 'a_prev', 'xi', 'f', 'cut', 'bad') + (('g_on', 'g_anc_body', 'g_anc_local') if self.ng > 0 else ())
        out = {key: self.data[key][rows, e] for key in keys}
        prev_ok = torch.cat((torch.ones(B, 1, device=self.device), 1.0 - out['cut'].float()[:, :-1]), -1)
        out['mask'] = torch.cumprod(prev_ok * (1.0 - out['bad'].float()), -1)
        return out

    def sample_starts(self, B: int, horizon: int, max_frame: int, hist: int = 1):
        age = torch.randint(0, self.size, (2 * B,), device=self.device)
        env = torch.randint(0, self.N, (2 * B,), device=self.device)
        rows = self._row(age)
        f = self.data['f'][rows, env]
        ok = (~self.data['bad'][rows, env]) & ((f + horizon) < max_frame)
        idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
        age_sel, r_sel, e_sel = age[idx], rows[idx], env[idx]
        keys = ('s', 'a_prev', 'xi', 'f') + (('g_on', 'g_anc_body', 'g_anc_local') if self.ng > 0 else ())
        st = {k: self.data[k][r_sel, e_sel] for k in keys}
        if hist <= 1:
            return st
        ep_s = self.data['ep_step'][r_sel, e_sel]
        back = torch.minimum(
            torch.minimum(torch.arange(hist - 1, -1, -1, device=self.device).unsqueeze(0), ep_s.unsqueeze(-1)),
            age_sel.unsqueeze(-1),
        )
        hrows = self._row(age_sel.unsqueeze(-1) - back)
        henv = e_sel.unsqueeze(-1).expand_as(hrows)
        hkeys = ('s', 'a_prev', 'f') + (('g_on',) if self.ng > 0 else ())
        return st, {k: self.data[k][hrows, henv] for k in hkeys}


class MuonAdam:
    """Muon on hidden MLP weight matrices, AdamW elsewhere (matching BlinkMimic 2)."""

    def __init__(self, model: nn.Module, mlps: list[nn.Module], lr: float, betas=(0.9, 0.95), fused: bool = False):
        hidden = {id(l.weight) for m in mlps for l in [x for x in m.modules() if isinstance(x, nn.Linear)][1:-1]}
        muon = [p for p in model.parameters() if id(p) in hidden and p.requires_grad]
        adam = [p for p in model.parameters() if id(p) not in hidden and p.requires_grad]
        self.muon = torch.optim.Muon(muon, lr=lr, weight_decay=0.0, adjust_lr_fn='match_rms_adamw') if muon else None
        self.adam = torch.optim.AdamW(adam, lr=lr, betas=betas, weight_decay=0.0, fused=fused)

    def zero_grad(self):
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=True)
        self.adam.zero_grad(set_to_none=True)

    def step(self):
        if self.muon is not None:
            self.muon.step()
        self.adam.step()

    def set_lr(self, lr: float):
        for opt in (self.muon, self.adam):
            if opt is not None:
                for g in opt.param_groups:
                    g['lr'] = lr
