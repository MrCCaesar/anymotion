"""Batched rotation utilities (wxyz quaternions, rotation matrices acting on column vectors)."""
from __future__ import annotations
import torch, torch.nn.functional as F

ELEMENTWISE = False

def mm3(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor: return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2) if ELEMENTWISE else A @ B
def mv3(A: torch.Tensor, v: torch.Tensor) -> torch.Tensor: return (A * v.unsqueeze(-2)).sum(-1) if ELEMENTWISE else (A @ v.unsqueeze(-1)).squeeze(-1)

def quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)), dim=-1).reshape(q.shape[:-1] + (3, 3))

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
        torch.stack(((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz), -1)), dim=-2)
    idx = torch.stack((qw, qx, qy, qz), -1).argmax(-1)
    q = F.normalize(torch.gather(cands, -2, idx[..., None, None].expand(idx.shape + (1, 4))).squeeze(-2), dim=-1)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)

def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    x, y, z = axis.unbind(-1); c, s = torch.cos(angle), torch.sin(angle); C = 1 - c
    return torch.stack((c + x * x * C, x * y * C - z * s, x * z * C + y * s, y * x * C + z * s, c + y * y * C, y * z * C - x * s,
                        z * x * C - y * s, z * y * C + x * s, c + z * z * C), dim=-1).reshape(angle.shape + (3, 3))

def skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1); o = torch.zeros_like(x)
    return torch.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(v.shape[:-1] + (3, 3))

def so3_exp(v: torch.Tensor) -> torch.Tensor:
    t2 = (v * v).sum(-1, keepdim=True); th, sm = torch.sqrt(t2 + 1e-12), t2 < 1e-8
    a, b, K = torch.where(sm, 1 - t2 / 6, torch.sin(th) / th), torch.where(sm, 0.5 - t2 / 24, (1 - torch.cos(th)) / (t2 + 1e-12)), skew(v)
    return torch.eye(3, device=v.device, dtype=v.dtype).expand(K.shape) + a[..., None] * K + b[..., None] * mm3(K, K)

def quat_to_rotvec(q: torch.Tensor) -> torch.Tensor:
    q = q * torch.where(q[..., :1] < 0, -1.0, 1.0); v = q[..., 1:]; sh = torch.linalg.norm(v, dim=-1, keepdim=True)
    return v * torch.where(sh < 1e-6, 2.0 / torch.clamp(q[..., :1], min=1e-6), 2 * torch.atan2(sh, q[..., :1]) / (sh + 1e-12))

def so3_log(R: torch.Tensor) -> torch.Tensor: return quat_to_rotvec(mat_to_quat(R))
def rot_angle_sq(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor: return torch.acos(torch.clamp(((Ra * Rb).sum((-1, -2)) - 1) / 2, -1 + 1e-6, 1 - 1e-6)) ** 2

def yaw_mat(R: torch.Tensor) -> torch.Tensor:
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    use_y = (fx * fx + fy * fy) < 1e-4
    cx, sy = torch.where(use_y, R[..., 1, 1], fx), torch.where(use_y, -R[..., 0, 1], fy)
    n = torch.sqrt((cx * cx + sy * sy).clamp(min=1e-12))
    c, s, o, one = cx / n, sy / n, torch.zeros_like(cx), torch.ones_like(cx)
    return torch.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(R.shape[:-2] + (3, 3))

def mat_to_6d(R: torch.Tensor) -> torch.Tensor: return R[..., :, :2].reshape(R.shape[:-2] + (6,))

def quat_slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    dot = (q0 * q1).sum(-1, keepdim=True); q1 = torch.where(dot < 0, -q1, q1)
    theta = torch.acos(dot.abs().clamp(max=1.0 - 1e-7)); s, t = torch.sin(theta), t[..., None]
    w0, w1 = torch.where(s < 1e-6, 1 - t, torch.sin((1 - t) * theta) / (s + 1e-12)), torch.where(s < 1e-6, t, torch.sin(t * theta) / (s + 1e-12))
    return F.normalize(w0 * q0 + w1 * q1, dim=-1)
