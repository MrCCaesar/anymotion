"""Single-source-of-truth 3D apparatus primitives: co-located conservative CasADi/NumPy SDF and MuJoCo XML."""
from dataclasses import dataclass
import xml.etree.ElementTree as ET
import casadi as ca
import numpy as np
from anyto import (
    KS_BETA, np_box_dist, np_capsule_dist, np_cylinder_dist,
    sx_box_dist, sx_capsule_dist, sx_cylinder_dist, sx_ks_min,
)
from anyto.viz import xml_geom


@dataclass(frozen=True)
class Box:
    name: str; center: tuple[float, float, float]; half_size: tuple[float, float, float]
    material: str | None = None; rgba: str | None = None; friction: float = 0.85; collide: bool = True; group: int | None = None
    def sx_dist(self, p: ca.SX, eps: float = 1e-10) -> ca.SX: return sx_box_dist(p, np.asarray(self.center, float), np.asarray(self.half_size, float), eps=eps)
    def np_dist(self, p: np.ndarray) -> float: return np_box_dist(np.asarray(p, float), np.asarray(self.center, float), np.asarray(self.half_size, float))
    def to_xml(self, parent: ET.Element, **extra) -> ET.Element:
        return xml_geom(parent, self.name, 'box', pos=self.center, size=self.half_size, material=self.material, rgba=self.rgba, group=self.group, friction=self.friction, collide=self.collide, **extra)


@dataclass(frozen=True)
class Cylinder:
    name: str; center_xy: tuple[float, float]; z_lo: float; z_hi: float; radius: float
    material: str | None = None; rgba: str | None = None; friction: float = 0.85; collide: bool = True; group: int | None = None
    def sx_dist(self, p: ca.SX, eps: float = 1e-8) -> ca.SX: return sx_cylinder_dist(p, np.asarray(self.center_xy, float), self.z_lo, self.z_hi, self.radius, eps=eps)
    def np_dist(self, p: np.ndarray) -> float: return np_cylinder_dist(np.asarray(p, float), np.asarray(self.center_xy, float), self.z_lo, self.z_hi, self.radius)
    def to_xml(self, parent: ET.Element, **extra) -> ET.Element:
        return xml_geom(parent, self.name, 'cylinder', pos=(self.center_xy[0], self.center_xy[1], 0.5 * (self.z_lo + self.z_hi)),
                        size=(self.radius, 0.5 * (self.z_hi - self.z_lo)), material=self.material, rgba=self.rgba, group=self.group, friction=self.friction, collide=self.collide, **extra)


@dataclass(frozen=True)
class Capsule:
    name: str; a: tuple[float, float, float]; b: tuple[float, float, float]; radius: float
    material: str | None = None; rgba: str | None = None; friction: float = 0.85; collide: bool = True; group: int | None = None
    def sx_dist(self, p: ca.SX, eps: float = 1e-10) -> ca.SX: return sx_capsule_dist(p, np.asarray(self.a, float), np.asarray(self.b, float), self.radius, eps=eps)
    def np_dist(self, p: np.ndarray) -> float: return np_capsule_dist(np.asarray(p, float), np.asarray(self.a, float), np.asarray(self.b, float), self.radius)
    def to_xml(self, parent: ET.Element, **extra) -> ET.Element:
        return xml_geom(parent, self.name, 'capsule', fromto=(self.a, self.b), size=self.radius, material=self.material, rgba=self.rgba, group=self.group, friction=self.friction, collide=self.collide, **extra)


@dataclass(frozen=True)
class Plane:
    name: str = 'floor'; z: float = 0.0
    def sx_dist(self, p: ca.SX, eps: float = 1e-10) -> ca.SX: return p[2] - float(self.z)
    def np_dist(self, p: np.ndarray) -> float: return float(p[2] - self.z)


class Scene:
    """Co-located 3D apparatus scene providing both smooth CasADi/NumPy clearances and matching MuJoCo XML."""
    def __init__(self, primitives: list | tuple = ()): self.primitives = list(primitives)
    def add(self, prim): self.primitives.append(prim); return prim
    def sx_min_clearance(self, p: ca.SX, sphere_radius: float = 0.0, *, exclude: set[str] | tuple[str, ...] = (), beta: float = KS_BETA) -> ca.SX:
        excl = set(exclude)
        return sx_ks_min([pr.sx_dist(p) - float(sphere_radius) for pr in self.primitives if pr.name not in excl], beta=beta)
    def np_min_clearance(self, p: np.ndarray, sphere_radius: float = 0.0, *, exclude: set[str] | tuple[str, ...] = ()) -> float:
        excl = set(exclude)
        return min(pr.np_dist(p) - float(sphere_radius) for pr in self.primitives if pr.name not in excl)
    def emit_xml(self, parent: ET.Element) -> None:
        for pr in self.primitives:
            if hasattr(pr, 'to_xml'): pr.to_xml(parent)
