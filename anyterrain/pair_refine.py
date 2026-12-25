"""Refine a full-body spline by sparse collocation defect correction."""

import casadi as ca
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from anyto import G

from .pair import PAD, model, spline


def double(phase):
    result = dict(phase)
    for k in ('U', 'P'):
        v = phase[k]
        a = np.empty((len(v), 2 * v.shape[1] - 3))
        a[:, ::2] = (v[:, :-1] + v[:, 1:]) / 2
        a[:, 1::2] = (v[:, :-2] + 6 * v[:, 1:-1] + v[:, 2:]) / 8
        result[k] = a
    for k in ('F', 'W'):
        v = phase[k]
        a = np.empty((len(v), 2 * v.shape[1] - 1))
        a[:, ::2] = v
        a[:, 1::2] = (v[:, :-1] + v[:, 1:]) / 2
        result[k] = a
    return result


def fit_supports(task, phase):
    """Load-weighted fit to the nearest tread, regularized by second differences.

    Update only the collocation targets. The fit contains no stance labels.
    All joints and continuous reactions are corrected together below.
    """
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d

    t = task.terrain
    stable = task.style.preset == 'stable'
    p = phase['P'][:, 1:-1]
    n = p.shape[1]
    weight = phase['W']
    level = np.clip(np.rint((p[2:] - PAD) / t.height), 0, t.steps)
    coupling = np.clip((weight - 0.008) / 0.006, 0, 1)
    coupling = maximum_filter1d(coupling, 3, axis=1)
    # Distribute small lip corrections over a neighborhood to limit acceleration.
    dx = np.where(level > 0, np.maximum(0, (level - 1) * t.depth + 0.003 - p[:2]), 0)
    p[:2] += gaussian_filter1d(maximum_filter1d(dx * coupling, 25, axis=1), 9, axis=1)
    D = sp.diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))
    smoothing = (8.5 if stable else 9.0) ** 4 * (D.T @ D)
    for j in range(2):
        w = 250 * coupling[j]
        distance = level[j] * t.height + PAD - p[j + 2]
        p[j + 2] += spsolve((sp.diags(1 + w) + smoothing).tocsc(), distance * w)
    # Leave a reserve for correcting the reactions in the full-body fit.
    f = phase['F']
    cap = (task.style.max_total_force_bw or 1.4) - (0.024 if stable else 0.021)
    f *= np.minimum(1, cap / np.maximum(f[2::3].sum(axis=0), 1e-8))
    if stable:
        # Move the hub closer when the second joint approaches full extension.
        extension = np.maximum(-0.65 - phase['U'][[7, 10]], 0)
        phase['P'][:2] += 0.052 * gaussian_filter1d(maximum_filter1d(extension, 21, axis=1), 18, axis=1)


def refine(r, phase, levels=2, iterations=3, support_task=None, terrain=None):
    for _ in range(levels):
        phase = double(phase)
    if support_task is not None and support_task.terrain.kind == 'stairs':
        fit_supports(support_task, phase)
    U, P, F = phase['U'].copy(), phase['P'], phase['F']
    count = F.shape[1]
    n = count - 1
    dt = float(phase['T']) / n
    nv = r.nv
    sf = r.name == 'tron2_sf'
    beni = r.name == 'beni'
    fn = model(r, terrain)
    x = ca.SX.sym('x', nv * 3)
    f = ca.SX.sym('f', len(F))
    p = ca.SX.sym('p', 4)
    u, v, a = spline(x[:nv], x[nv : 2 * nv], x[2 * nv :], dt)
    _, _, _, tau, pose, _, speed, _ = fn(u, v, a, f * r.mass * G)
    err = [tau[:6] / (r.mass * G)]
    for j, d in enumerate(ca.horzsplit(ca.reshape(pose, -1, 2))):
        side = (-1) ** j
        if sf and terrain is not None and terrain.kind != 'stairs':
            # The transverse foot position is a free coordinate on crossings.
            err.append(d[[0, 2, 3, 4]] - ca.vertcat(p[j], p[j + 2], 0.007 * side, 0))
        elif beni:
            err.append(d[[0, 2]] - p[[j, j + 2]])
        else:
            err.append(
                d
                - ca.vertcat(
                    p[j], side * (0.146 if sf else 0.18), p[j + 2], ca.DM([0.007 * side, 0]) if sf else 0
                )
            )
    if not sf:
        err.append(speed[::3] * 0.02)
    if support_task is not None:
        err.extend([tau[r.iv] / r.tau_max, speed[1::3], speed[2::3]])
    e = ca.vertcat(*err)
    J = ca.horzcat(ca.jacobian(e, x), ca.jacobian(e, f))
    fun = ca.Function('correction', [x, f, p], [e, ca.cse(ca.vertcat(*J.nz))])
    row, col = map(np.asarray, J.sparsity().get_triplet())
    rows = (row[None, :] + np.arange(count)[:, None] * e.numel()).ravel()
    nf = len(F)
    force = col >= 3 * nv
    cols = col[None, :] + np.arange(count)[:, None] * nv
    # Fold the two ghost controls into their reflected partners to enforce v=0.
    cols = np.where(cols < nv, cols + 2 * nv, np.where(cols >= (n + 2) * nv, cols - 2 * nv, cols)) - nv
    cols[:, force] = col[force] - 3 * nv + nv * count + np.arange(count)[:, None] * nf
    cols = cols.ravel()
    pos = (P[:, :-2] + 4 * P[:, 1:-1] + P[:, 2:]) / 6
    sf_stones = sf and terrain is not None and terrain.kind == 'step_stone'
    scales = np.ones(e.numel())
    scales[:6] = 0.0002 if beni else 0.0004
    scales[6:] = 1e-6
    if sf_stones:
        # Avoid amplifying interpolation errors into large joint accelerations.
        # The independent dense audit still applies the original physical limits.
        scales[:6] = 0.003
        scales[6:] = 1e-5
    if not sf:
        scales[-2:] = 0.00015
    scales = np.tile(scales, count)
    prior = U.copy()
    du = np.tile(np.r_[np.full(3, 0.002), np.full(nv - 3, 0.012)], count)
    F = F.copy()
    load = F[2::3].clip(min=0)
    prior_f = F.copy()
    step_f = np.repeat(load, 3, axis=0) * np.tile([0.001, 0.001, 0.002], nf // 3)[:, None]
    if not beni:
        step_f[:] = 0
    du = np.r_[du, step_f.T.ravel()]
    sc = scales.reshape(count, -1)
    if sf_stones:
        sc[[0, -1], 6:] = 1e-8
    if support_task is not None:
        sc[:, 10:12] = 0.00022
        sc[:, [6, 8]] = 3e-5
        sc[[0, -1], 6:10] = 1e-8
        sc[:, 18:20] = sc[:, 20:22] = np.where(load.T > 0.012, 0.025, 10)
    # Sparse Gauss-Newton step with a proximal term about the input spline.
    for iteration in range(iterations):
        E, jac = fun(np.vstack([U[:, :-2], U[:, 1:-1], U[:, 2:]]), F, pos)
        b = -np.array(E).T.ravel()
        if support_task is not None:
            # Penalize torque outside the reserve without targeting a fixed torque.
            effort = b.reshape(count, -1)[:, 12:18]
            sc[:, 12:18] = np.where(abs(effort) > 0.91, 0.007, 0.25)
            effort -= np.clip(effort, -0.91, 0.91)
        A = sp.csc_matrix((np.array(jac).T.ravel(), (rows, cols)), shape=(len(b), len(du)))
        A = A.multiply(du).tocsc()
        H = sp.bmat([[sp.eye(len(du)), A.T], [A, -sp.diags(scales**2)]], format='csc')
        rhs = np.r_[np.r_[(prior - U)[:, 1:-1].T.ravel(), (prior_f - F).T.ravel()] / np.maximum(du, 1e-12), b]
        delta = spsolve(H, rhs)[: len(du)] * du
        if support_task is not None and iteration >= 2:
            delta *= 0.55
        U[:, 1:-1] += delta[: count * nv].reshape(count, nv).T
        F += delta[count * nv :].reshape(count, nf).T
        U[:, 0] = U[:, 2]
        U[:, -1] = U[:, -3]
        print('refine', abs(b).max(), abs(delta).max(), flush=True)
    return dict(phase, U=U, F=F, W=F[2::3].reshape(2, -1, count).sum(axis=1))


def correct_wheel_loads(r, task, phase):
    """Alternate load limiting and full-body fitting before the independent audit."""
    limit = task.style.max_total_force_bw
    for reserve in (0, 0, 0.006):
        f = phase['F']
        f *= np.minimum(1, (limit - reserve) / np.maximum(f[2::3].sum(axis=0), 1e-8))
        phase = refine(r, phase, 0, iterations=5, support_task=task)
    forces = phase['F'].reshape(2, 3, -1)
    tangential = np.hypot(forces[:, 0], forces[:, 1])
    mu = min(task.terrain.friction, r.mu) - 1.0e-6
    forces[:, :2] *= np.minimum(1, mu * forces[:, 2] / np.maximum(1.0e-12, tangential))[:, None, :]
    return phase
