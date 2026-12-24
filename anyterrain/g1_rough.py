"""Support planes for G1's seven longitudinal sole capsules."""

from functools import lru_cache

import casadi as ca
import numpy as np
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull


def axes():
    strips = [(-0.054, 0.132, 0, 0)]
    for s in (-1, 1):
        strips.extend(
            [
                (-0.052, 0.13, s * 0.01, s * 0.01),
                (-0.044, 0.123, s * 0.018, s * 0.018),
                (0.05, 0.1, s * 0.027, s * 0.026),
            ]
        )
    return np.hstack(
        [np.stack([np.linspace(l - 0.039, h - 0.039, 28), np.linspace(a, b, 28)]) for l, h, a, b in strips]
    )


@lru_cache(maxsize=8)
def table(t, lane):
    surf = RectBivariateSpline(*t.grid)
    grid = np.linspace(0.12, t.length - 0.12, 553)
    s, b = np.zeros_like(grid), np.zeros_like(grid)
    dx, dy = axes()

    def envelope():
        c = np.sqrt(1 - s * s)
        x = grid[:, None] + dx * c[:, None] - dy * (s * b / c)[:, None]
        y = lane + dy * np.sqrt(1 - (b / c) ** 2)[:, None]
        a = surf.ev(x, y, dx=1)
        d = surf.ev(x, y, dy=1)
        return surf.ev(x, y) + 0.010 * np.sqrt(1 + a * a + d * d)

    for _ in range(2):
        for i, h in enumerate(envelope()):
            # Lowest supporting plane above the whole sole at its centre.
            planes = ConvexHull(np.stack([dx, dy, h], axis=1)).equations
            planes = planes[planes[:, 2] > 1.0e-6]
            A, B, C, _D = planes[np.argmin(-planes[:, 3] / planes[:, 2])]
            s[i], b[i] = -A / C, -B / C
        s, b = gaussian_filter1d([s, b], 1.6, axis=1)
    heights = envelope() - dx * s[:, None] - dy * b[:, None]
    z = heights.max(axis=1)
    points = []
    for sx, sy in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        score = sx * dx + sy * dy * 4
        ids = np.argmax(np.where(z[:, None] - heights < 0.00024, score, -100), axis=1)
        points.extend((dx[ids], dy[ids]))
    return grid, np.array([z, s, b, *points])


def track(t, lane):
    grid, data = table(t, lane)
    x = ca.SX.sym('x')
    z, p, b = [ca.interpolant('fit', 'bspline', [grid], v)(x) for v in data[:3]]
    return ca.Function('track', [x], [z, p, b, 0.0])
