"""Independent AS2W rolling and support checks on the finite-width wheel model."""

import casadi as ca
import numpy as np

from anytask.tasks.parkour import stairs_implicit as base

HALF_WIDTH = 0.0259075
SLIP = 0.05


def axes(r, Q):
    q = ca.SX.sym('q', r.nq)
    R = r.tree.sx_frames_fk(q)[0]
    axes = ca.horzcat(*[R[r.tree.frames[e.frame].parent_joint][:, 1] for e in r.ee])
    fn = ca.Function('wheel_axes', [q], [ca.vec(axes)])
    return np.asarray(fn.map(len(Q))(Q.T)).T.reshape(-1, 4, 3)


def rolling_distance(t, x, vx, patch, active):
    # Limit travel by both actual hub displacement and surface rotation.
    # Count only same-wheel loaded, low-slip intervals.
    dx = np.maximum(0, np.diff(x, axis=0))
    spin = np.maximum(0, vx - patch[:, :, 0])
    dr = np.diff(t)[:, None] * (spin[1:] + spin[:-1]) / 2
    low = active & (np.linalg.norm(patch, axis=2) <= SLIP)
    advance = np.where(low[1:] & low[:-1], np.minimum(dx, dr), 0)
    cum = np.vstack([np.zeros(4), np.cumsum(advance, axis=0)])
    return cum, float(advance.sum() / max(dx.sum(), 1e-12))


def cylinder_gap(r, Q, x, z):
    radius = r.ee[0].radius
    axis = axes(r, Q)
    az = axis[:, :, 2]
    zproj = np.sqrt(np.maximum(0, 1 - az**2))
    # Lowest point of the finite cylinder, including the side selected by camber.
    along = radius * az / np.maximum(zproj, 1e-9) - HALF_WIDTH * np.sign(az)
    X = x + along * axis[:, :, 0]
    tread = np.searchsorted(base.EDGES, X, side='right')
    gap = z + radius * (1 - zproj) - HALF_WIDTH * abs(az) - base.RISE * tread
    return gap, tread


def wheels(r, tr):
    Q, V, t = tr['Q'], tr['V'], tr['t']
    kin = r.symbolic()
    z, cv = kin['kin'].map(len(t))(Q.T, V.T)
    patch = np.asarray(cv).T.reshape(-1, 4, 3)
    vx = np.asarray(kin['hub'].map(len(t))(Q.T, V.T)).T[:, ::2]
    xyz = np.asarray(kin['ee_xy'].map(len(t))(Q.T)).T.reshape(-1, 4, 2)
    x = xyz[:, :, 0]
    gap, tread = cylinder_gap(r, Q, x, np.asarray(z).T)
    loaded = tr['F'][:, 2::3] > 5
    active = loaded & (gap >= 0) & (gap <= 0.001)
    speed = np.linalg.norm(patch, axis=2)
    cumulative, ratio = rolling_distance(t, x, vx, patch, active)
    return {
        'gap': gap,
        'speed': speed,
        'spin': V[:, r.iv[3::4]],
        'roll': cumulative,
        'ratio': ratio,
        'vx': vx,
        'contact': np.where(active, tread, -1),
        'peak_slip': float(speed[loaded].max(initial=0)),
        'gap_peak': float(np.max(np.abs(gap[loaded]), initial=0)),
    }
