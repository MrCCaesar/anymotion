"""Public task description. SI units except explicitly marked angles."""

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from anyto import G, Robot

from .terrain import Terrain, from_config

ASSETS = Path(__file__).resolve().parents[1] / 'assets'
PAIR = ('tron2_sf', 'tron2_wf', 'beni')
ROBOTS = ('as2', 'l2', 'as2w', 'l2w', 'tron2_sf', 'tron2_wf', 'beni', 'g1')


@dataclass(frozen=True)
class SupportSpec:
    name: str
    geometry: str
    frames: tuple[int, ...]
    radius: float
    rolling_joint: str | None
    joint_indices: tuple[int, ...]
    axis: tuple[float, ...]
    hub_offset: tuple[float, ...]
    half_width: float
    chain_reach: float


@dataclass(frozen=True)
class RobotProfile:
    name: str
    stance: str
    height: float
    supports: tuple[SupportSpec, ...]
    wheel_indices: tuple[int, ...]
    default_load_n: float

    @property
    def leg_indices(self):
        return np.array([s.joint_indices[:-1] if s.rolling_joint else s.joint_indices for s in self.supports])

    @property
    def styles(self):
        moving = 'hybrid' if self.wheel_indices else 'walk'
        presets = ('free', moving, 'stable' if len(self.supports) == 2 else 'crawl')
        return {p: MotionStyle(p).support_count(len(self.supports)) for p in presets}


def profile(r):
    stance = 'Q' if 'Q' in r.stances else 'stand'
    feet = supports(r)
    wheels = tuple(s.joint_indices[-1] for s in feet if s.rolling_joint)
    threshold = 5.0 if r.name in ('as2', 'as2w', 'g1') else 0.015 * r.mass * G
    return RobotProfile(r.name, stance, float(r.stance_q(stance)[2]), feet, wheels, threshold)


def load_robot(name):
    if name not in ROBOTS:
        raise ValueError(f'Unknown robot: {name}')
    r = Robot(ASSETS / name / 'robot.json', asset_root=ASSETS.parent)
    if r.spec['continuous']:
        from .wheel import setup

        setup(r, r.mjcf_path)
    return r


def supports(r):
    result = []
    stance = r.stances.get('Q') or r.stances['stand']
    for index in stance['contact']:
        e = r.ee[index]
        parent = r.tree.frames[e.frame].parent_joint
        joint = r.tree.joints[parent].name
        indices = tuple(r.names.index(r.tree.joints[j].name) for j in r.tree.supports[parent] if j)
        rolling = joint if joint in r.spec['continuous'] else None
        kind = {'foot': 'sole', 'line': 'line', 'wheel': 'wheel' if rolling else 'sphere'}[e.kind]
        reach = sum(np.linalg.norm(r.tree.joints[j].p) for j in r.tree.supports[parent])
        reach += max(np.linalg.norm(r.tree.frames[f].p) for f in e.points) + getattr(e, 'half_width', 0.0)
        result.append(
            SupportSpec(
                e.name,
                kind,
                tuple(e.points),
                getattr(e, 'radius', 0.0),
                rolling,
                indices,
                tuple(r.tree.joints[parent].axis) if rolling else (),
                getattr(e, 'hub_offset', ()),
                getattr(e, 'half_width', 0.0),
                float(reach),
            )
        )
    return tuple(result)


@dataclass(frozen=True)
class MotionStyle:
    preset: str = 'free'
    min_support: int | None = None
    min_normal_force_n: float | None = None
    contact_gap_tol_m: float = 0.001
    max_pitch_deg: float | None = None
    max_total_force_bw: float | None = None
    min_normal_force_bw: float | None = None

    def load_threshold(self, weight_n=None, default_n=5.0):
        if self.min_normal_force_bw is not None:
            if weight_n is None:
                raise ValueError('Bind a body-weight threshold to a TerrainTask before auditing')
            return self.min_normal_force_bw * weight_n
        return default_n if self.min_normal_force_n is None else self.min_normal_force_n

    def support_count(self, limbs):
        if self.min_support is not None:
            return self.min_support
        return {'free': 0, 'crawl': 3, 'stable': 1}.get(self.preset, 1 if limbs == 2 else 2)

    def __post_init__(self):
        if self.preset not in ('free', 'walk', 'hybrid', 'crawl', 'stable'):
            raise ValueError('Unknown style')
        if self.min_support is not None and (type(self.min_support) is not int or self.min_support < 0):
            raise ValueError('min_support must be a nonnegative integer')
        if self.preset != 'free':
            if self.max_pitch_deg is None:
                object.__setattr__(self, 'max_pitch_deg', 35.0)
            if self.max_total_force_bw is None:
                object.__setattr__(self, 'max_total_force_bw', 1.4)
        if self.max_pitch_deg is not None and not 0 < self.max_pitch_deg < 90:
            raise ValueError('Expected pitch in (0,90) degrees')
        if self.max_total_force_bw is not None and not self.max_total_force_bw > 0:
            raise ValueError('Expected positive force limit')
        if self.min_normal_force_n is not None and self.min_normal_force_bw is not None:
            raise ValueError('Specify one load threshold, N or body weight')
        if self.contact_gap_tol_m is None or any(
            not np.isfinite(x) or x <= 0
            for x in (self.min_normal_force_n, self.min_normal_force_bw, self.contact_gap_tol_m)
            if x is not None
        ):
            raise ValueError('Invalid support tolerances')


@dataclass(frozen=True)
class SolverConfig:
    intervals: int = 96
    warm_start: str | None = None
    max_iter: int = 200
    redistribute_s: float | None = None

    def __post_init__(self):
        if (
            type(self.intervals) is not int
            or type(self.max_iter) is not int
            or self.intervals < 4
            or self.max_iter < 1
        ):
            raise ValueError('Invalid mesh or iteration budget')


@dataclass(frozen=True)
class TerrainTask:
    robot: str
    terrain: Terrain
    style: MotionStyle = field(default_factory=MotionStyle)
    duration: tuple[float, float] | None = None
    solver: SolverConfig = field(default_factory=SolverConfig)

    def __post_init__(self):
        if self.robot == 'g1' and self.terrain.kind == 'poles' and self.style.preset != 'free':
            raise ValueError('G1 poles only supports Free')
        r = load_robot(self.robot)
        model = profile(r)
        count = self.style.support_count(len(model.supports))
        load = self.style.load_threshold(r.mass * G, model.default_load_n)
        object.__setattr__(
            self,
            'style',
            replace(self.style, min_support=count, min_normal_force_n=load, min_normal_force_bw=None),
        )
        if self.robot in PAIR and self.style.preset != 'free' and count < 1:
            raise ValueError('Only Free allows flight')
        if self.robot in ('l2', 'l2w', *PAIR) and (
            self.terrain.kind not in ('stairs', 'rough', 'ramp', 'step_stone')
            or self.style.preset not in model.styles
        ):
            raise ValueError(
                f'{self.robot.upper()} supports stairs, ramp, rough and step_stone with styles {tuple(model.styles)}'
            )
        if self.duration is None:
            cap = 21.0 if self.style.min_support >= 3 else 12.0
            if self.robot in ('as2w', 'l2w'):
                cap = {'free': 12.0, 'crawl': 25.0}.get(self.style.preset, 15.0)
            if self.robot in PAIR:
                cap = {
                    'tron2_sf': 6.3,
                    'tron2_wf': 8.0,
                    'beni': 2.4 if getattr(self.terrain, 'height', 0.1) < 0.1 else 4.0,
                }[self.robot]
            object.__setattr__(self, 'duration', (1.5, cap))
        else:
            object.__setattr__(self, 'duration', tuple(self.duration))
        if (
            len(self.duration) != 2
            or not 0 < self.duration[0] < self.duration[1]
            or not np.isfinite(self.duration).all()
        ):
            raise ValueError('Invalid duration')
        if (
            self.solver.redistribute_s is not None
            and not self.duration[0] <= self.solver.redistribute_s <= self.duration[1]
        ):
            raise ValueError('Seed duration out of range')
        if self.robot not in ('as2', 'as2w', 'g1') and self.style.contact_gap_tol_m > 0.001:
            raise ValueError('Support clearance cannot exceed 1 mm')
        if self.style.min_support > len(model.supports):
            raise ValueError('More supports than available limbs')

    @property
    def course_id(self):
        if self.robot == 'beni':
            from .terrain import Stairs
            from .traverse import course

            kind = self.terrain.kind
            scaled = Stairs(depth=0.09, height=0.045, width=0.6) if kind == 'stairs' else course(kind, 0.3)
            if self.terrain == scaled:
                return kind + '_03'
        return self.terrain.kind

    def config(self):
        return {**asdict(self), 'terrain': self.terrain.config()}

    @classmethod
    def read(cls, path):
        data = json.loads(Path(path).read_text())
        # A bundled sibling seed travels with an exported crossing.
        if data.get('solver', {}).get('warm_start') == './seed.npz':
            data['solver']['warm_start'] = str(Path(path).resolve().with_name('seed.npz'))
        return cls(
            terrain=from_config(data.pop('terrain')),
            style=MotionStyle(**data.pop('style', {})),
            solver=SolverConfig(**data.pop('solver', {})),
            **data,
        )


def support_loads(w, gap, inside, style):
    """Sum only reactions on a finite surface, then count each sole once."""
    valid = inside & (gap >= 0) & (gap <= style.contact_gap_tol_m)
    active = np.where(valid, w, 0).sum(axis=2) > style.load_threshold()
    off = float(np.where(valid, 0, np.maximum(0, w)).sum(axis=(1, 2)).max())
    return active, off
