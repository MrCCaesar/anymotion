"""Finite support surfaces and matching MuJoCo scenes, in metres."""

import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from functools import cached_property

import casadi as ca
import numpy as np

from anyto.viz import finalize_studio_scene, init_studio_scene, xml_geom, xml_lights


@dataclass(frozen=True)
class SurfaceQuery:
    surface_id: int
    gap: object
    normal: object
    boundary_margin: object
    friction: float

    @property
    def tangent(self):
        return ca.DM.eye(3) - self.normal @ self.normal.T


def positive(*values):
    if not all(np.isfinite(x) and x > 0 for x in values):
        raise ValueError('Expected finite positive dimensions and friction')


class Terrain:
    def config(self):
        return dict(type=self.kind, **asdict(self))

    def segments(self):
        yield 0.0, 0.0, self

    def query(self, position):
        """Return every candidate. A negative boundary margin excludes support."""
        x, y, z = ca.vertsplit(
            ca.vertcat(*position) if isinstance(position, (list, tuple, np.ndarray)) else position
        )
        result = []
        for ox, oz, segment in self.segments():
            for h, normal, margin in segment.surfaces(x - ox, y):
                result.append(
                    SurfaceQuery(len(result), (z - oz - h) * normal[2], normal, margin, segment.friction)
                )
        return result

    def build_mjcf(self, robot, path, origin=0.0):
        root, asset, world = init_studio_scene(
            robot.mjcf_path, path, add_floor=False, resolve_asset_files=True
        )
        xml_lights(world, [((1, -1, 4), (-0.2, 0.3, -1), (0.38, 0.38, 0.38))])
        for i, (ox, oz, s) in enumerate(self.segments()):
            s.emit(world, asset, f'segment{i}', ox + origin, oz)
        return finalize_studio_scene(root, path, ensure_actuators=False)

    def margin(self, x, y):
        return ca.fmin(ca.fmin(x, self.length - x), self.width / 2 - ca.fabs(y))


UP = ca.DM([0, 0, 1])


def block(world, name, x, z, length, width, mu, angle=0.0, shade=0):
    thickness = 0.08
    # Top surface begins at (x,z) and has horizontal projection length.
    centre = (
        x + length / 2 + thickness * np.sin(angle),
        0,
        z + length * np.tan(angle) / 2 - thickness * np.cos(angle),
    )
    xml_geom(
        world,
        name,
        'box',
        pos=centre,
        size=(length / (2 * np.cos(angle)), width / 2, thickness),
        quat=(np.cos(angle / 2), 0, -np.sin(angle / 2), 0),
        collide=True,
        friction=mu,
        rgba='0.28 0.44 0.57 1' if shade % 2 == 0 else '0.20 0.32 0.46 1',
    )


@dataclass(frozen=True)
class Flat(Terrain):
    kind = 'flat'
    length: float = 1.0
    width: float = 2.0
    friction: float = 0.6
    rise = 0.0

    def __post_init__(self):
        positive(self.length, self.width, self.friction)

    def surfaces(self, x, y):
        yield 0.0, UP, self.margin(x, y)

    def emit(self, world, asset, name, x, z):
        block(world, name, x, z, self.length, self.width, self.friction)


@dataclass(frozen=True)
class Ramp(Flat):
    kind = 'ramp'
    angle_deg: float = 15.0

    def __post_init__(self):
        super().__post_init__()
        if not -90 < self.angle_deg < 90:
            raise ValueError('Ramp angle outside (-90,90)')

    @property
    def rise(self):
        return self.length * np.tan(np.deg2rad(self.angle_deg))

    def surfaces(self, x, y):
        a = np.deg2rad(self.angle_deg)
        yield x * np.tan(a), ca.DM([-np.sin(a), 0, np.cos(a)]), self.margin(x, y)

    def emit(self, world, asset, name, x, z):
        block(world, name, x, z, self.length, self.width, self.friction, np.deg2rad(self.angle_deg))


@dataclass(frozen=True)
class Stairs(Terrain):
    kind = 'stairs'
    steps: int = 6
    depth: float = 0.3
    height: float = 0.15
    width: float = 2.0
    friction: float = 0.6

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError('Expected at least one step')
        positive(self.depth, self.height, self.width, self.friction)

    @property
    def edges(self):
        return np.arange(self.steps) * self.depth

    @property
    def length(self):
        return self.steps * self.depth

    @property
    def rise(self):
        return self.steps * self.height

    def surfaces(self, x, y):
        for i, edge in enumerate(self.edges):
            yield (
                (i + 1) * self.height,
                UP,
                ca.fmin(self.depth / 2 - ca.fabs(x - edge - self.depth / 2), self.width / 2 - ca.fabs(y)),
            )

    def emit(self, world, asset, name, x, z):
        for i, edge in enumerate(self.edges):
            h = self.height * (i + 1)
            xml_geom(
                world,
                f'{name}_{i}',
                'box',
                pos=(x + edge + self.depth / 2, 0, z + h / 2 - 0.04),
                size=(self.depth / 2, self.width / 2, h / 2 + 0.04),
                collide=True,
                friction=self.friction,
                rgba='0.20 0.32 0.46 1' if i % 2 else '0.28 0.44 0.57 1',
            )


@dataclass(frozen=True)
class RoughTerrain(Flat):
    kind = 'rough'
    amplitude: float = 0.05
    correlation_length: float = 0.2
    resolution: float = 0.025
    seed: int = 42

    def __post_init__(self):
        super().__post_init__()
        positive(self.amplitude, self.correlation_length, self.resolution)

    @cached_property
    def grid(self):
        from scipy.ndimage import gaussian_filter

        x = np.linspace(0, self.length, max(5, int(np.ceil(self.length / self.resolution)) + 1))
        y = np.linspace(
            -self.width / 2, self.width / 2, max(5, int(np.ceil(self.width / self.resolution)) + 1)
        )
        noise = np.random.default_rng(self.seed).standard_normal((len(x), len(y)))
        h = gaussian_filter(noise, self.correlation_length / np.array([x[1] - x[0], y[1] - y[0]]))
        h -= h.mean()
        h *= np.sin(np.pi * x[:, None] / self.length) ** 2
        return x, y, h * self.amplitude / max(np.max(abs(h)), 1.0e-12)

    @cached_property
    def spline(self):
        x, y, h = self.grid
        xy = ca.SX.sym('xy', 2)
        v = ca.interpolant('height', 'bspline', [x, y], h.ravel(order='F'))(xy)
        n = ca.vertcat(-ca.gradient(v, xy), 1)
        return ca.Function('rough', [xy], [v, n / ca.norm_2(n)])

    def surfaces(self, x, y):
        h, n = self.spline(ca.vertcat(x, y))
        yield h, n, self.margin(x, y)

    def emit(self, world, asset, name, x, z):
        gx, gy, h = self.grid
        span = np.ptp(h)
        if span < 1e-12:
            return super().emit(world, asset, name, x, z)
        # XML elevation rows run from +y to -y.
        values = (h.T[::-1] - h.min()) / span
        ET.SubElement(
            asset,
            'hfield',
            name=name,
            nrow=str(len(gy)),
            ncol=str(len(gx)),
            size=f'{self.length / 2} {self.width / 2} {span} 0.08',
            elevation=' '.join(map(str, values.ravel())),
        )
        xml_geom(
            world,
            name,
            'hfield',
            pos=(x + self.length / 2, 0, z + h.min()),
            hfield=name,
            collide=True,
            friction=self.friction,
        )


@dataclass(frozen=True)
class SteppingStones(Terrain):
    kind = 'stepping_stones'
    count: int = 4
    radius: float = 0.2
    spacing: float = 0.5
    height_range: tuple[float, float] = (0.10, 0.35)
    lateral_range: tuple[float, float] = (-0.1, 0.1)
    seed: int = 42
    friction: float = 0.6
    stones: tuple = ()

    def __post_init__(self):
        positive(self.radius, self.spacing, self.friction)
        if (
            type(self.count) is not int
            or self.count < 1
            or (not self.stones and self.spacing < 2 * self.radius)
        ):
            raise ValueError('Invalid stone count or spacing')
        for x, y, z, r in self.caps:
            positive(r, z)
            if not np.isfinite([x, y]).all():
                raise ValueError('Invalid location')
        if any(
            np.hypot(x - u, y - v) < r + s - 1.0e-10
            for i, (x, y, _, r) in enumerate(self.caps)
            for u, v, _, s in self.caps[:i]
        ):
            raise ValueError('Overlapping stones')

    @cached_property
    def caps(self):
        if self.stones:
            return tuple(tuple(p) for p in self.stones)
        rng = np.random.default_rng(self.seed)
        return tuple(
            (
                i * self.spacing + self.radius,
                rng.uniform(*self.lateral_range),
                rng.uniform(*self.height_range),
                self.radius,
            )
            for i in range(self.count)
        )

    @property
    def length(self):
        return max(x + r for x, _, _, r in self.caps)

    @property
    def rise(self):
        return self.caps[-1][2]

    def surfaces(self, x, y):
        for a, b, z, r in self.caps:
            yield z, UP, r - ca.sqrt((x - a) ** 2 + (y - b) ** 2 + 1e-20)

    def emit(self, world, asset, name, x, z):
        for i, (a, b, h, r) in enumerate(self.caps):
            xml_geom(
                world,
                f'{name}_{i}',
                'cylinder',
                pos=(x + a, b, z + h / 2),
                size=(r, h / 2),
                collide=True,
                friction=self.friction,
            )


@dataclass(frozen=True)
class TerrainSequence(Terrain):
    kind = 'sequence'
    parts: tuple

    def __post_init__(self):
        if not self.parts:
            raise ValueError('Empty course')
        object.__setattr__(self, 'parts', tuple(self.parts))

    def segments(self):
        x = z = 0.0
        for segment in self.parts:
            for dx, dz, part in segment.segments():
                yield x + dx, z + dz, part
            x += segment.length
            z += segment.rise

    @property
    def length(self):
        return sum(p.length for p in self.parts)

    @property
    def rise(self):
        return sum(p.rise for p in self.parts)

    def config(self):
        return {'type': self.kind, 'parts': [p.config() for p in self.parts]}


def from_config(config):
    data = dict(config)
    kind = data.pop('type')
    if kind == 'sequence':
        return TerrainSequence([from_config(p) for p in data['parts']])
    types = {t.kind: t for t in (Flat, Ramp, Stairs, RoughTerrain, SteppingStones, StepStone, Poles)}
    return types[kind](**data)


@dataclass(frozen=True)
class StepStone(Terrain):
    """Rectangular platforms, with no supporting floor between them."""

    kind = 'step_stone'
    depth: float = 0.45
    width: float = 1.0
    gap: float = 0.15
    heights: tuple = (0.0, 0.055, 0.08, 0.01, -0.08, -0.045, 0.0)
    friction: float = 0.6

    def __post_init__(self):
        positive(self.depth, self.width, self.gap, self.friction)
        object.__setattr__(self, 'heights', tuple(self.heights))
        if len(self.heights) < 2 or not np.isfinite(self.heights).all():
            raise ValueError('Invalid platform heights')

    @property
    def edges(self):
        return np.arange(len(self.heights)) * (self.depth + self.gap)

    @property
    def length(self):
        return self.edges[-1] + self.depth

    @property
    def rise(self):
        return self.heights[-1] - self.heights[0]

    def surfaces(self, x, y):
        for edge, h in zip(self.edges, self.heights):
            yield (
                h,
                UP,
                ca.fmin(self.depth / 2 - ca.fabs(x - edge - self.depth / 2), self.width / 2 - ca.fabs(y)),
            )

    def emit(self, world, asset, name, x, z):
        for i, (edge, h) in enumerate(zip(self.edges, self.heights)):
            block(world, f'{name}_{i}', x + edge, z + h, self.depth, self.width, self.friction, shade=i)


@dataclass(frozen=True)
class Poles(Terrain):
    """Original AnyTask circular platforms; ordered selects the jump task."""

    kind = 'poles'
    ordered: bool = False
    friction = 0.85
    length = 3.45
    rise = 1.0

    def surfaces(self, x, y):
        from .g1_jump import legacy

        for pole in legacy.PolesArena().poles:
            yield pole.z_top, UP, pole.radius - ca.sqrt((x - pole.x) ** 2 + (y - pole.y) ** 2)

    def build_mjcf(self, robot, path, origin=0.0):
        from .g1_jump import legacy

        if origin:
            raise ValueError('Use the original pole coordinates')
        return legacy.PolesArena().build_mujoco_scene(robot.mjcf_path, path)
