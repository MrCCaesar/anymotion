"""Task parser (robot-agnostic): (start_stance, middle_action, end_stance) -> endpoints, accumulated angle, phases."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from anyto import G, Robot
from .problem import Phase, Problem

PUSH = (0.35, 0.6)          # push phase duration bounds (s)
PIVOT = (0.1, 0.4)          # pivot phase duration bounds (s)
LAND = (0.6, 1.4)           # landing phase duration bounds (s)
TRANSITION = (0.3, 1.5)     # stance-transition phase duration bounds (s)
FLIGHT_MIN = 0.3            # min flight duration (s); max = min + rot / OMEGA_AVG
OMEGA_AVG = 4 * np.pi       # min average angular speed in flight (rad/s) for max duration
SEG_ANGLE = np.pi / 7       # coarse flight mesh (<= 25.7 deg/seg, >= 16 segs)


@dataclass
class Task:
    id: str
    start: str
    end: str
    R_end: Rot                # terminal base orientation
    axis: np.ndarray          # world axis of accumulated rotation
    theta: float              # signed accumulated angle about axis (rad)
    rot: float                # total rotation magnitude (rad): sets flight duration bound & mesh count
    flight: bool              # whether the task includes a flight phase


def pitch_total(a_S, a_E, direction, winding=0):
    """Net pitch rotation along direction: smallest compatible angle >= 180 deg plus 360 * winding."""
    d = -1 if direction == 'back' else 1
    delta = np.degrees(a_E - a_S)
    th = (delta % 360.) if d > 0 else -((-delta) % 360.)
    while abs(th) < 180 - 1e-6:
        th += d * 360.
    return float(np.radians(th + d * 360. * winding))


def flip_angle(R_end, a_S, nominal):
    """Twisting flip: factor R_end = Ry(phi) * body_twist, pick phi continuous with nominal, return phi - a_S."""
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    best = None
    for order in ('YXZ', 'YZX'):
        y, b, _ = R_end.as_euler(order)
        for y_, b_ in ((y, b), (y + np.pi, np.pi - b)):
            y_ = y_ + 2 * np.pi * np.round((nominal - y_) / (2 * np.pi))
            cand = ((round(abs(wrap(b_)), 6), abs(y_ - nominal)), y_)
            best = min(best, cand) if best else cand
    return best[1] - a_S


def parse(row, robot: Robot):
    S, E, mid = row['start'], row['end'], row['middle']
    act, st = mid['action'], robot.stances
    a_S, a_E = st[S]['pitch'], st[E]['pitch']
    yaw = np.radians(mid.get('yaw', 0.0))
    R_end = Rot.from_euler('z', yaw) * Rot.from_euler('y', a_E)
    ex, ey, ez = np.eye(3)
    flight = True
    if act in ('pitch', 'twist'):
        axis = ey
        theta = flip_angle(R_end, a_S, a_S + pitch_total(a_S, a_E, mid['direction'], mid.get('winding', 0)))
        rot = abs(theta) + abs(yaw)
    elif act == 'roll':
        axis, theta = ex, (-1 if mid['direction'] == 'left' else 1) * 2 * np.pi * (1 + mid.get('winding', 0))
        rot = abs(theta)
    elif act == 'jump':
        axis, theta = (ey, a_E - a_S) if (abs(yaw) < 1e-6 and abs(a_E - a_S) > 1e-6) else (ez, yaw)
        rot = abs(theta)
    elif act == 'none':
        axis, theta, rot, flight = ey, a_E - a_S, abs(a_E - a_S), False
    else:
        raise ValueError(act)
    return Task(row['id'], S, E, R_end, axis, float(theta), float(rot), flight)


def load(path, robot: Robot):
    rows = robot.spec['targets'] if path is None else json.loads(Path(path).read_text())
    return [parse(r, robot) for r in rows]


def pivot_contacts(robot: Robot, q, contact, omega, end_contact=()):
    """Insert push + pivot sub-phases when rotating about omega presses a subset of contacts downward."""
    P, c = robot.ee_positions(q)
    pivot = tuple(e for e in contact if np.cross(omega, P[e] - c)[2] < -0.01)
    if not (pivot and len(pivot) < len(contact)):
        return ()
    if (len(contact) == 2 and len(pivot) == 1 and abs(omega[0]) > 0.5
            and set(contact) == set(end_contact) and all(robot.ee[e].rank < 3 for e in contact)):
        return pivot
    if not (len(pivot) >= 2 and np.ptp([P[e] @ omega for e in pivot]) > 0.05):
        return ()
    return pivot


def mirror_invariant(robot: Robot, q, w=np.zeros(3)):
    """Check whether config q and net rotation w (= theta * axis) are sagittally mirror-invariant."""
    if robot.mirror is None:
        return False
    R, j = Rot.from_quat(q[3:7]).as_matrix(), q[robot.iq]
    return (abs(q[1]) < 1e-3 and abs(R[1, 1] - 1) < 1e-6 and np.allclose(-np.diag([1., -1., 1.]) @ w, w, atol=1e-6)
            and all(abs(j[i] - s * j[k]) < 1e-6 for i, k, s in robot.mirror))


def make_problem(task: Task, robot: Robot):
    qs, qe = robot.stance_q(task.start), robot.stance_q(task.end, task.R_end)
    cs, ce = robot.stances[task.start]['contact'], robot.stances[task.end]['contact']
    common, both = tuple(sorted(set(cs) & set(ce))), tuple(sorted(set(cs) | set(ce)))
    ref = (common, common) if common else (cs, ce)
    qe[:2] = qs[:2] + robot.support_centroid(qs, ref[0]) - robot.support_centroid(qe, ref[1])
    if not task.flight:
        phases = ([Phase('lower', cs, 12, TRANSITION)] if set(cs) != set(both) else [])
        phases += [Phase('transition', both, 16, TRANSITION)]
        phases += ([Phase('rise', ce, 12, TRANSITION)] if set(ce) != set(both) else [])
    else:
        rot = max(task.rot, np.pi)
        h_s, h_e = float(qs[2]), float(qe[2])
        z_apex = max(h_s, h_e) * 1.25
        t_min = max(FLIGHT_MIN, float(np.sqrt(2 * (z_apex - h_s) / G) + np.sqrt(2 * (z_apex - h_e) / G)))
        flight = Phase('flight', (), max(16, int(np.ceil(rot / SEG_ANGLE))), (t_min, t_min + rot / OMEGA_AVG))
        omega_piv = np.sign(task.theta) * task.axis
        if abs(omega_piv[2]) > 0.5:
            # Combined yaw + stance-change (e.g. all4->stand or Q->F): pitch/roll stance transition determines launch pivot.
            qe_st = robot.stance_q(task.end)
            rv_se = (Rot.from_quat(qe_st[3:7]) * Rot.from_quat(qs[3:7]).inv()).as_rotvec()
            rv_h = np.array([rv_se[0], rv_se[1], 0.0])
            if np.linalg.norm(rv_h) > 0.35:
                omega_piv = rv_h / np.linalg.norm(rv_h)
        pivot = pivot_contacts(robot, qs, cs, omega_piv, ce)
        t_c = float(np.sqrt(max(h_s, h_e) / G))
        if pivot:
            t_piv = (min(0.04, 0.35 * t_c), min(0.15, 1.1 * t_c)) if len(pivot) == 1 else (0.08, min(0.36, 2.3 * t_c))
            lift = [Phase('push', cs, 10, (min(0.20, 1.2 * t_c), min(0.52, 3.5 * t_c))), Phase('pivot', pivot, 10, t_piv)]
        elif abs(task.theta) >= 4 * np.pi - 1e-3 and abs(task.axis[2]) < 0.5:
            n720, t_hi = (16, min(0.60, 4.4 * t_c)) if robot.spec.get('continuous') else (20, min(1.05, 5.0 * t_c))
            lift = [Phase('push', cs, n720, (min(0.20, 1.2 * t_c), t_hi))]
        elif abs(task.theta) >= np.pi - 1e-3 and abs(task.axis[2]) < 0.5:
            n_fl, t_hi = (18, min(0.88, 5.0 * t_c)) if len(cs) >= 3 else (14, min(0.62, 4.0 * t_c))
            lift = [Phase('push', cs, n_fl, (min(0.18, 1.1 * t_c), t_hi))]
        else:
            lift = [Phase('push', cs, 12, (min(0.20, 1.2 * t_c), min(0.55, 3.6 * t_c)))]
        phases = lift + [flight, Phase('land', ce, 16, (min(0.45, 3.0 * t_c), min(1.05, 6.5 * t_c)))]
    sym = mirror_invariant(robot, qs) and mirror_invariant(robot, qe, task.theta * task.axis)
    if sym:
        qs = qs.copy()
        qs[1] = qe[1] = 0.0
    return Problem(robot, phases, qs, qe, task.axis, task.theta, mirror=robot.mirror if sym else None)
