"""Geometry and initialization for straight two-support crossings."""

import casadi as ca
import numpy as np


def ground(t, p):
    if t.kind == 'rough':
        return t.spline(p[:2])
    if t.kind == 'ramp':
        a = np.deg2rad(t.angle_deg)
        return p[0] * np.tan(a), ca.DM([-np.sin(a), 0, np.cos(a)])
    return 0, ca.DM([0, 0, 1])


def rim(t, hub, axis, e):
    # Project the terrain normal into the radial plane. Iterate the terrain
    # query because the lowest pressure point is displaced from the hub.
    p = hub
    for _ in range(2 if t.kind == 'rough' else 1):
        _, n = ground(t, p)
        d = ca.dot(axis, n)
        arm = e.radius * (d * axis - n) / ca.sqrt(1 - d**2 + 1e-12) - e.half_width * ca.tanh(d / 0.008) * axis
        p = hub + arm
    h, n = ground(t, p)
    pose = ca.vertcat(hub[:2], p[2] - h, axis[0] - axis[2] * n[0] / n[2])
    return arm, pose, ca.dot(axis, n)


def limits(t):
    if t.kind == 'step_stone':
        return t.depth / 2, t.length - t.depth / 2
    margin = min(0.22, 0.1 * t.length)
    return margin, t.length - margin


def guess(r, t, n, free, pad):
    from scipy.ndimage import gaussian_filter1d

    sf = r.name == 'tron2_sf'
    beni = r.name == 'beni'
    s = np.linspace(0, 1, n + 1)
    left, right = limits(t)
    if not sf and t.kind != 'step_stone':
        s = s * s * (3 - 2 * s)
    x = left + s * (right - left)
    xs = np.tile(x, (2, 1))
    z = np.full_like(xs, pad)
    if t.kind == 'step_stone':
        d = t.depth + t.gap
        a = (0.09 if not sf else 0.11) * d
        if not (beni and free):
            xs += np.array([[1], [-1]]) * a * (1 - np.cos(2 * np.pi * (x - left) / d))
        xs = np.maximum.accumulate(np.clip(xs, left, right), axis=1)
        xs -= (0.58 if sf else 0.28) * d * np.sin(2 * np.pi * (xs - left) / d) / (2 * np.pi)
        heights = np.array(t.heights)
        z += heights[np.rint((xs - left) / d).astype(int)]
        body = gaussian_filter1d(z.mean(axis=0), n / 49)
    else:
        if sf:
            xs += np.array([[1], [-1]]) * 0.091 * np.sin(12 * np.pi * s)
            xs = np.maximum.accumulate(np.clip(xs, left, right), axis=1)
        body = (
            np.asarray(t.spline(np.vstack([x, 0 * x]))[0]).ravel()
            if t.kind == 'rough'
            else x * np.tan(np.deg2rad(t.angle_deg))
        )
    U = np.zeros((r.nv, n + 1))
    U[0] = x + (0.016 if beni else -0.034 if sf else 0.045)
    U[2] = body + (0.11 if beni else 0.59)
    if sf:
        U[4] = 0.15
        U[2] -= 0.035
    if beni and t.kind != 'step_stone':
        U[2] += 0.038 * (1 / np.cos(np.deg2rad(t.angle_deg)) - 1) if t.kind == 'ramp' else 0
    U[6:] = r.stance_q('stand')[7:, None]
    if not beni:
        U[[6, 9, 11, 14]] = np.tile([-1.0, 1.35] if sf else [0.78, -1.35], 2)[:, None]
    if not sf:
        U[[8, 11] if beni else [10, 15]] = (-1 if beni else 1) * (xs - left) / r.ee[0].radius
    if not sf and t.kind == 'ramp':
        U[[8, 11] if beni else [10, 15]] /= np.cos(np.deg2rad(t.angle_deg))
    return U, np.vstack([xs, z])


def stones(t, sf, beni):
    """Distance to the union of real platform tops, plus a separate lip clearance."""
    p = ca.SX.sym('p', 4)
    x, z = p[:2], p[2:]
    margin = 0.101 if sf else 0.006 if beni else 0.012
    # SF toe/heel half span 92.5 mm, sphere radius 5 mm, plus sampling reserve.
    reach = 0.106 if sf else 0.027 if beni else 0.067
    lower = min(t.heights)
    distance = ca.inf
    for edge, h in zip(t.edges, t.heights):
        dx = ca.fabs(x - edge - t.depth / 2) - t.depth / 2
        distance = ca.fmin(distance, (z - h) ** 2 + ca.fmax(0, dx + margin) ** 2)
        lower = ca.fmax(lower, h - (620 if beni else 170) * ca.fmax(0, dx - reach) ** 2)
    return ca.Function('platforms', [p], [distance, lower])
