"""Enclosures for the same pressure points and normals as the crossing NLP."""

import numpy as np
from scipy.interpolate import RectBivariateSpline


def norm(x):
    return np.linalg.norm(x, axis=-1)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def envelope(t):
    if t.kind == 'ramp':
        slope = np.tan(np.deg2rad(t.angle_deg))

        def query(p):
            return p[..., 0] * slope, np.broadcast_to(np.array([-slope, 0, 1]) / np.hypot(1, slope), p.shape)

        return query, abs(slope), 0
    surf = RectBivariateSpline(*t.grid)

    # Tensor-product spline derivatives stay within their control hull.
    def limit(dx, dy):
        return abs(surf.partial_derivative(dx, dy).get_coeffs()).max()

    slope = np.hypot(limit(1, 0), limit(0, 1))
    curvature = norm([limit(2, 0), limit(0, 2), np.sqrt(2) * limit(1, 1)])

    def query(p):
        x, y = p[..., 0], p[..., 1]
        N = np.stack([-surf.ev(x, y, dx=1), -surf.ev(x, y, dy=1), np.ones_like(x)], axis=-1)
        return surf.ev(x, y), N / norm(N)[..., None]

    return query, slope, curvature


def sloped(task, hub, axis, radius, width, err, angular, f):
    """Enclose the displacement from the nearer endpoint of each time cell.

    Unit-axis projector variation is at most the axis displacement. Normal
    variation is bounded by the terrain Hessian times the horizontal travel.
    """
    t = task.terrain
    query, slope, curvature = envelope(t)
    dh = norm(np.diff(hub, axis=0)) / 2 + err
    p = hub
    advance = dh
    if axis is None:
        # Sphere support on SF.
        _, n = query(hub)
        p = hub - 0.005 * n
        advance = dh * (1 + 0.005 * curvature)
    else:
        da = norm(np.diff(axis, axis=0)) / 2 + angular
        for _ in range(2 if t.kind == 'rough' else 1):
            _, n = query(p)
            d = dot(axis, n)
            arm = radius * (axis * d[..., None] - n) / np.sqrt(1 - d[..., None] ** 2 + 1e-12)
            p = hub + arm - width * axis * np.tanh(d[..., None] / 0.008)
            dd = da + curvature * advance
            dmax = np.maximum(abs(d[:-1]), abs(d[1:])) + dd
            dmin = np.maximum(0, np.minimum(abs(d[:-1]), abs(d[1:])) - dd)
            axial = np.minimum(2, dd / 0.008 * (1 - np.tanh(dmin / 0.008) ** 2))
            radial = radius * dd / np.sqrt(np.maximum(1 - dmax**2, 1e-12))
            advance = dh + radial + width * (da + axial)
    h, N = query(p)
    g = p[..., 2] - h
    delta = advance * np.hypot(1, slope)
    if axis is not None:
        # The axial shift is almost horizontal when camber crosses zero.
        # Taylor bound along the endpoint normal plus height curvature.
        alignment = abs(dot(axis, N))
        proj = dh + radial + width * (da + axial * np.maximum(alignment[:-1], alignment[1:]))
        delta = np.minimum(delta, np.hypot(1, slope) * proj + 0.5 * curvature * advance**2)
    inside = (p[..., 0] >= 0) & (p[..., 0] <= t.length) & (abs(p[..., 1]) <= t.width / 2)
    margin = np.minimum(np.minimum(p[..., 0], t.length - p[..., 0]), t.width / 2 - abs(p[..., 1]))
    valid = inside[:-1] & inside[1:] & (np.minimum(margin[:-1], margin[1:]) >= advance)
    valid &= (np.minimum(g[:-1], g[1:]) >= delta) & (
        np.maximum(g[:-1], g[1:]) + delta <= task.style.contact_gap_tol_m
    )
    forces = f.reshape(p.shape)
    load = dot(forces, N)
    # Compare both endpoint reactions to the intervening normal. Each
    # endpoint is at most twice the nearest-endpoint enclosure away.
    df = 2 * curvature * advance * np.maximum(norm(forces[:-1]), norm(forces[1:]))
    return valid, np.minimum(load[:-1], load[1:]) - df, np.maximum(load[:-1], load[1:]) + df
