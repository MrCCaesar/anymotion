"""AnyFlip problem description (robot-agnostic): phases, endpoints, accumulated rotation, and grid weights."""
from dataclasses import dataclass

import numpy as np

from anyto import Robot


@dataclass
class Phase:
    name: str
    contact: tuple
    n: int
    T: tuple
    pt_only: tuple = ()


@dataclass
class Problem:
    robot: Robot
    phases: list
    q_start: np.ndarray
    q_end: np.ndarray
    axis: np.ndarray
    theta: float
    xy_tol: float = 0.75
    push_tol: float = 0.75
    td_tol: float = 0.60
    mirror: list = None


def phase_weights(p: Phase, has_flight: bool, ip: int, n_phases: int) -> np.ndarray:
    """Normalized collocation grid: uniform in flight/grounded transitions, 6% geometric refinement toward take-off/touchdown."""
    if not has_flight or not p.contact:
        return np.full(p.n, 1.0 / p.n)
    w = 1.06 ** (np.arange(p.n, dtype=float) if ip == n_phases - 1 else np.arange(p.n - 1, -1, -1, dtype=float))
    return w / w.sum()
