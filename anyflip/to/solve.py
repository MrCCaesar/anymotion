"""Initial guess (attitude interpolation + ballistic flight), unified NLP solve, and vectorized export. Robot-agnostic."""
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from anyto import G, eval_hermite_batch, eval_quad, jit_batch
from .problem import Problem, phase_weights
from .unified import solve_unified


def attitude_path(pb: Problem):
    """s in [0, 1] -> base orientation: steady world-axis spin through theta plus body twist reaching q_end at s = 1."""
    Rs, Re = Rot.from_quat(pb.q_start[3:7]), Rot.from_quat(pb.q_end[3:7])
    c = ((Rot.from_rotvec(pb.axis * pb.theta) * Rs).inv() * Re).as_rotvec()
    return lambda s: Rot.from_rotvec(pb.axis * pb.theta * s) * Rs * Rot.from_rotvec(c * s)


def initial_guess(pb: Problem):
    """Linear joint interpolation; with flight, keep stance static during contact and spin ballistically in flight;
    without flight, linearly interpolate base pose. Durations start at midpoints; v and a come from Lie diffs.
    Rotating in multi-contact would sweep laterally spaced contacts through ground, breaking initial contact constraints."""
    r = pb.robot
    qs, qe = pb.q_start, pb.q_end
    path = attitude_path(pb)
    fl_i = next((i for i, p in enumerate(pb.phases) if not p.contact), None)
    times = [0.5 * (p.T[0] + p.T[1]) for p in pb.phases]
    t_total, t_cursor, guess, prev_quat = sum(times), 0., [], qs[3:7]
    for i, (p, T) in enumerate(zip(pb.phases, times)):
        w = phase_weights(p, fl_i is not None, i, len(pb.phases))
        t = np.r_[0.0, np.cumsum(w)] * T
        s = (t_cursor + t) / t_total
        Q = np.array([qs + (qe - qs) * si for si in s]).T
        if fl_i is None:
            W = s
        elif p.contact:
            W = np.full(len(t), 0.0 if i < fl_i else 1.0)
            Q[:3] = (qs if i < fl_i else qe)[:3, None]
        else:
            W = t / T
            Q[:3] = qs[:3, None] + (qe[:3] - qs[:3])[:, None] * t / T
            Q[2] += G * T / 2 * t - G / 2 * t ** 2
        for k, w_ in enumerate(W):                                       # continuous quaternion sign branch
            quat = path(w_).as_quat()
            Q[3:7, k] = prev_quat = quat if quat @ prev_quat >= 0 else -quat
        D = np.array([r.tree.difference_num(Q[:, k], Q[:, k + 1]) for k in range(p.n)]).T / (w * T)
        V = np.hstack([D[:, :1], (D[:, :-1] + D[:, 1:]) / 2, D[:, -1:]])
        A = np.gradient(V, t, axis=1)
        pts = [j for e in p.contact for j in ([r.fslice[e].start] if e in p.pt_only else range(r.fslice[e].start, r.fslice[e].stop))]
        L = {j: np.vstack([np.zeros((2, p.n + 1)), np.full(p.n + 1, r.mass * G / len(pts))]) for j in pts}
        guess.append(dict(Q=Q, V=V, A=A, T=T, L=L, W=pb.theta * W, T_prev=times[i - 1] if i else 0.0))
        t_cursor += T
    return guess


def solve(pb: Problem, guess, max_iter=5000, tol=1e-6, verbose=True, ipopt=None, task_id='anyflip'):
    """Solve an AnyFlip Problem through the unified declarative anyto.unified compiler."""
    return solve_unified(pb, guess, task_id=task_id, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt)


def export(pb: Problem, res, fps=50):
    """Sample at fps with the 4th-order Hermite-Simpson + SO(3) Magnus interpolant (one vectorized batch) and
    recover feed-forward torques with a JIT-compiled batched RNEA."""
    r, ph = pb.robot, res['phases']
    has_fl = any(not p.contact for p in pb.phases)
    t0 = np.r_[0.0, np.cumsum([d['T'] for d in ph])]
    cols = {key: [] for key in ('t', 'q0', 'v0', 'a0', 'am', 'a1', 'h', 'f', 'L', 'con', 'pi')}
    t_last = -np.inf
    for pi, (p, d) in enumerate(zip(pb.phases, ph)):
        T, n = d['T'], p.n
        w = phase_weights(p, has_fl, pi, len(pb.phases))
        edges = np.r_[0.0, np.cumsum(w)] * T
        tg = np.arange(np.ceil((t0[pi] - 1e-9) * fps), np.floor((t0[pi] + T + 1e-9) * fps) + 1) / fps
        tg = tg[np.abs(tg - t_last) >= 1e-9]                               # phase boundaries are sampled once
        if not len(tg):
            continue
        t_last = tg[-1]
        tau = tg - t0[pi]
        k = np.clip(np.searchsorted(edges, tau, side='right') - 1, 0, n - 1)
        h = w[k] * T
        f = np.clip(tau - edges[k], 0.0, h) / h
        for key, arr in (('q0', d['Q'][:, k]), ('v0', d['V'][:, k]), ('a0', d['A'][:, k]), ('am', d['Am'][:, k]),
                         ('a1', d['A'][:, k + 1]), ('L', eval_quad(d['L'], d['Lm'], k, f))):
            cols[key].append(arr.T)
        cols['t'].append(tg); cols['h'].append(h); cols['f'].append(f); cols['pi'].append(np.full(len(tg), pi))
        cols['con'].append(np.tile([e in p.contact for e in range(len(r.ee))], (len(tg), 1)))
    c = {key: np.concatenate(v) for key, v in cols.items()}
    Q, V, A = eval_hermite_batch(c['q0'], c['v0'], c['a0'], c['am'], c['a1'], c['h'], c['f'])
    TAU = jit_batch(r.symbolic()['inv_dyn'])(Q, V, A, c['L'])[:, r.iv]
    quat = Q[:, [6, 3, 4, 5]]
    flip = np.cumprod(np.r_[1.0, np.where(np.sum(quat[1:] * quat[:-1], axis=1) < 0, -1.0, 1.0)])   # continuous sign branch
    quat = quat * flip[:, None]
    extra = {}
    fl = next((i for i, p in enumerate(pb.phases) if not p.contact), None)
    if fl is not None:
        extra = dict(takeoff_q=ph[fl]['Q'][:, 0], takeoff_v=ph[fl]['V'][:, 0], takeoff_t=t0[fl], touchdown_t=t0[fl + 1])
    return dict(joint_qidx=r.iq, joint_vidx=r.iv, **extra, time_s=c['t'], root_position=Q[:, :3],
                root_quaternion_wxyz=quat, joint_names=np.array(r.names),
                joint_position=Q[:, r.iq], joint_velocity=V[:, r.iv], joint_torque_ff=TAU,
                contact=c['con'], phase=c['pi'], root_lin_vel_world=V[:, :3],
                root_ang_vel_world=Rot.from_quat(Q[:, 3:7]).apply(V[:, 3:6]), contact_force=c['L'], gen_acc=A,
                kp=r.pd[0], kd=r.pd[1], tau_max=r.tau_max)
