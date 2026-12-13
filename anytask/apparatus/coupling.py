"""Multi-body & live 6-DoF object coupling primitives."""
import casadi as ca
import numpy as np


def jac_wrench(jac, frames: dict[str, int], names, vec, scale: float = 1.0):
    return sum(jac(frames[nm])[:3, :].T @ (scale * vec[3 * i:3 * i + 3]) for i, nm in enumerate(names))


def kin_fn(name: str, q, v, oMf_p, jac, frames: dict[str, int], names) -> ca.Function:
    return ca.Function(name, [q, v], [ca.vertcat(*[oMf_p[frames[nm]] for nm in names]), ca.vertcat(*[jac(frames[nm])[:3, :] @ v for nm in names])])


def interp_cols(arr: np.ndarray, t_src: np.ndarray, t_dst: np.ndarray, norm_quat: bool = False, *, normalize_quat: bool = False) -> np.ndarray:
    out = np.array([np.interp(t_dst, t_src, arr[:, j]) for j in range(arr.shape[1])])
    if norm_quat or normalize_quat: out[3:7] /= np.linalg.norm(out[3:7], axis=0, keepdims=True)
    return out


def selfcol_ik_term(r, extra_margin: float = 0.012):
    fa, fb = [r.spheres[i][0] for i, _ in r.pairs], [r.spheres[j][0] for _, j in r.pairs]
    md = np.array([r.spheres[i][1] + r.spheres[j][1] + r.self_margin + extra_margin for i, j in r.pairs])
    return lambda oMf_p: np.maximum(0.0, -(np.linalg.norm(np.array([oMf_p[f] for f in fa]) - np.array([oMf_p[f] for f in fb]), axis=1) - md)) if fa else np.zeros(0)


def strip_idxs(t: np.ndarray, times) -> list[int]:
    return [int(np.argmin(np.abs(t - float(s)))) for s in times]
