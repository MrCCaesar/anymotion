"""AnyFlip robot descriptions, MuJoCo task specs, actuator builders, and motion loaders."""
from __future__ import annotations
import json, os, re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import mujoco, numpy as np
from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from anyflip.mimic.mdp.dr import DomainRandCfg
from anyflip.mimic.mdp.sensing import SensingCfg

from anyflip import ROOT, config_path, load_spec
NATURAL_FREQ, DAMPING_RATIO, CONTACT_MARGIN, G1_INIT_HEIGHT, TERM_ORI = 10.0 * 2.0 * np.pi, 2.0, 0.025, 0.76, 0.60
MotionArrays = tuple[np.ndarray, np.ndarray, np.ndarray, float]

@dataclass
class RobotDescription:
    name: str; mjcf: str; base: str; joints: tuple[str, ...]; continuous: tuple[str, ...]
    default_q: dict[str, float]; armature: dict[str, float]; kp: dict[str, float]; kd: dict[str, float]
    effort: dict[str, float]; velocity_limit: dict[str, float]; action_scale: dict[str, float]
    tracked_bodies: tuple[str, ...]; feet: tuple[str, ...]; contact_z: tuple[float, ...]
    mirror_perm: list[int]; mirror_sign: list[float]; init_height: float
    soft_q_limits: tuple[tuple[float, float], ...] = ()

def _match(table, name, default=None):
    out = default
    for pat, v in table.items():
        if re.fullmatch(pat, name): out = v
    if out is None: raise KeyError(f'no entry for {name}')
    return out

def _mirror(m, joints):
    d = mujoco.MjData(m); mujoco.mj_kinematics(m, d); ids = [m.joint(n).id for n in joints]
    P, A, perm, sign = d.xanchor[ids], d.xaxis[ids], [], []
    for i in range(len(ids)):
        mp, ma = P[i] * [1, -1, 1], A[i] * [-1, 1, -1]
        dp, da = np.linalg.norm(P - mp, axis=1), np.minimum(np.linalg.norm(A - ma, axis=1), np.linalg.norm(A + ma, axis=1))
        ok = np.where((dp < 2e-3) & (da < 1e-3))[0]
        if not len(ok): raise ValueError(f'{joints[i]}: no mirror joint')
        j = int(ok[0]); perm.append(j); sign.append(1.0 if np.linalg.norm(A[j] - ma) < 1e-3 else -1.0)
    return tuple(perm), tuple(sign)

def _foot_height(m, d, body):
    low, b = np.inf, m.body(body).id
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != b or not (m.geom_contype[g] or m.geom_conaffinity[g]): continue
        c, Rm, sz = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE: low = min(low, c[2] - abs(Rm[2, 2]) * sz[1] - sz[0])
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE: low = min(low, c[2] - sz[0])
        else: raise NotImplementedError(f'foot geom type {m.geom_type[g]}')
    return float(d.xpos[b][2] - low)

def describe(name: str) -> RobotDescription:
    spec = load_spec(name); mjcf = str(ROOT / spec['mjcf'])
    m = mujoco.MjModel.from_xml_path(mjcf)
    for e in spec['end_effectors']: m.body(e['frame'])
    joints, cont = tuple(spec['joints']), () if os.environ.get('ANYFLIP_NAIVE_WHEELS') == '1' else tuple(spec.get('continuous', ()))
    ov, eff_tbl, vel_tbl = spec.get('limit_overrides', {}), spec.get('effort_limits', {}), spec.get('velocity_limits', {})
    effort = {m.joint(j).name: float(max(abs(m.jnt_actfrcrange[j, 0]), abs(m.jnt_actfrcrange[j, 1])))
              for j in range(m.njnt) if m.jnt_actfrclimited[j]}
    for a in range(m.nu):
        jn = m.joint(m.actuator_trnid[a, 0]).name
        if jn not in effort and m.actuator_forcelimited[a]:
            effort[jn] = float(max(abs(m.actuator_forcerange[a, 0]), abs(m.actuator_forcerange[a, 1])))
    for j in joints:
        if (v := ov.get(j, {}).get('effort')) is not None: effort[j] = float(v)
        elif j not in effort and (v := _match(eff_tbl, j, False)) is not False: effort[j] = float(v)
    ctrl_v = {m.joint(m.actuator_trnid[a, 0]).name: float(m.actuator_ctrlrange[a, 1]) for a in range(m.nu) if m.actuator_ctrllimited[a]}
    vlim = {}
    for j in joints:
        v = ov.get(j, {}).get('velocity')
        if v is None: v = _match(vel_tbl, j, False)
        if v is False: v = ctrl_v.get(j)
        vlim[j] = float(v) if v is not None else float('inf')
    arm = {j: float(_match(spec['armature'], j)) for j in joints}
    kp, kd = {j: arm[j] * NATURAL_FREQ**2 for j in joints}, {j: 2 * DAMPING_RATIO * arm[j] * NATURAL_FREQ for j in joints}
    radius, scale = {e['frame']: e.get('radius', 0.0) for e in spec['end_effectors']}, {}
    for j in joints:
        if j in cont: scale[j], kp[j], kd[j] = 1.0 / radius[m.body(m.jnt_bodyid[m.joint(j).id]).name], 0.0, float(spec['pd'][j]['kd'])
        else: scale[j] = 0.25 * effort[j] / kp[j]
    stance = next(iter(spec['stances'].values()))
    default_q = {j: (0.0 if j in cont else float(stance['joints'][j])) for j in joints}
    tracked, feet = (spec['base_link'],) + tuple(m.body(m.jnt_bodyid[m.joint(j).id]).name for j in joints), tuple(e['frame'] for e in spec['end_effectors'])
    tracked += tuple(f for f in feet if f not in tracked); perm, sign = _mirror(m, list(joints))
    d, pitch = mujoco.MjData(m), float(stance.get('pitch', 0.0))
    if abs(pitch) > 1e-12: d.qpos[3:7] = [float(np.cos(0.5 * pitch)), 0.0, float(np.sin(0.5 * pitch)), 0.0]
    for j in joints: d.qpos[m.jnt_qposadr[m.joint(j).id]] = default_q[j]
    mujoco.mj_kinematics(m, d); base_z = d.xpos[m.body(spec['base_link']).id][2]
    rest = [radius[e['frame']] if e['kind'] == 'wheel' else _foot_height(m, d, e['frame']) for e in spec['end_effectors']]
    low = min(d.xpos[m.body(f).id][2] - r for f, r in zip(feet, rest))
    soft_lim = tuple((float(ov[j]['lower']) - 0.05 if (j not in cont and 'lower' in ov.get(j, {})) else -float('inf'),
                      float(ov[j]['upper']) + 0.05 if (j not in cont and 'upper' in ov.get(j, {})) else float('inf')) for j in joints)
    return RobotDescription(name=name, mjcf=mjcf, base=spec['base_link'], joints=joints, continuous=cont, default_q=default_q,
                            armature=arm, kp=kp, kd=kd, effort=effort, velocity_limit=vlim, action_scale=scale, tracked_bodies=tracked,
                            feet=feet, contact_z=tuple(r + CONTACT_MARGIN for r in rest), mirror_perm=perm, mirror_sign=sign,
                            init_height=float(base_z - low), soft_q_limits=soft_lim)

@dataclass(frozen=True)
class RobotSpec:
    name: str; mjcf_path: str; joint_names: tuple[str, ...]; tracked_bodies: tuple[str, ...]
    default_joint_pos: dict[str, float]; action_scale: dict[str, float]; com_body: str
    com_range: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    robot_cfg: Callable[[], EntityCfg]; motion_dir: str; motion_glob: str; load_motion: Callable[[str], MotionArrays]
    dr: DomainRandCfg = field(default_factory=DomainRandCfg); sensing: SensingCfg = field(default_factory=SensingCfg)
    njmax: int = 500; nconmax: int = 128; solver: tuple[int, int, float, int] = (100, 50, 1e-6, 35)
    velocity_joints: tuple[str, ...] = (); mirror: tuple[tuple[int, ...], tuple[float, ...]] | None = None
    feet: tuple[str, ...] = (); contact_z: float | tuple = 0.045; velocity_limit: tuple[float, ...] = ()
    joint_velocity_limit: tuple[float, ...] = ()
    term_ori: float = 0.0; length_scale: float = 1.0; soft_q_limits: tuple[tuple[float, float], ...] = ()
    action_limit: dict[str, float] = field(default_factory=dict)

    @property
    def num_joints(self) -> int: return len(self.joint_names)
    def default_joint_pos_list(self) -> list[float]: return [_match(self.default_joint_pos, n, 0.0) for n in self.joint_names]
    def action_scale_list(self) -> list[float]: return [self.action_scale[n] for n in self.joint_names]
    def action_limit_list(self) -> list[float]: return [float(self.action_limit.get(n, 20.0)) for n in self.joint_names]
    def velocity_mask(self) -> list[bool]: return [n in self.velocity_joints for n in self.joint_names]

def self_col_exclude_pairs(mjcf_path: str, min_hops: int = 3) -> tuple[tuple[str, str], ...]:
    """Return intra-robot body pairs with 2 <= tree hops < min_hops or permanent rest overlap (excluded from self-collision)."""
    from anyto.audit import _body_tree_hops, tree_collision_pairs
    m = mujoco.MjModel.from_xml_path(mjcf_path)
    kept, _ = tree_collision_pairs(m, min_hops=min_hops, same_tree_only=True)
    kept_set = set(kept)
    col_geoms = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) > 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]
    excl: set[tuple[str, str]] = set()
    for i, g1 in enumerate(col_geoms):
        b1 = int(m.geom_bodyid[g1])
        for g2 in col_geoms[i + 1:]:
            b2 = int(m.geom_bodyid[g2])
            if b1 == b2:
                continue
            hops = _body_tree_hops(m.body_parentid, b1, b2)
            if hops < 2:
                continue
            if hops < min_hops or (g1, g2) not in kept_set:
                excl.add(tuple(sorted((m.body(b1).name, m.body(b2).name))))
    return tuple(sorted(excl))

def make_spec(name: str, com_range=None, init_clearance: float = 0.02) -> RobotSpec:
    rd = describe(name); joints, wheels, scale = rd.joints, tuple(rd.continuous), rd.init_height / G1_INIT_HEIGHT
    if com_range is None: com_range = tuple((lo * scale, hi * scale) for lo, hi in ((-0.03, 0.03), (-0.02, 0.02), (-0.02, 0.02)))
    excl_pairs = self_col_exclude_pairs(rd.mjcf)
    # Physics-derived action limits: wheel velocity joints are bounded by motor speed limit; position-PD
    # joints have enough action headroom to command full torque +/-tau_max up to +/-w_max anywhere in [q_lo, q_hi]
    # (exact 4-quadrant PMSM voltage-speed clipping in step_core enforces physical torque bounds).
    _m_lim = mujoco.MjModel.from_xml_path(rd.mjcf)
    action_limit: dict[str, float] = {}
    for j in joints:
        sc = float(rd.action_scale[j])
        if j in wheels:
            vl = float(rd.velocity_limit[j])
            action_limit[j] = min(20.0, vl / sc) if (np.isfinite(vl) and sc > 0) else 20.0
        else:
            jid = _m_lim.joint(j).id
            qlo, qhi = float(_m_lim.jnt_range[jid, 0]), float(_m_lim.jnt_range[jid, 1])
            dq_reach = max(abs(qhi - rd.default_q[j]), abs(qlo - rd.default_q[j])) if _m_lim.jnt_limited[jid] else 0.0
            wmax = float(rd.velocity_limit[j]) if np.isfinite(rd.velocity_limit[j]) else 20.0
            dq_pd = (float(rd.effort[j]) + float(rd.kd[j]) * wmax) / max(float(rd.kp[j]), 1e-6)
            action_limit[j] = max(20.0, (dq_reach + dq_pd) / max(sc, 1e-6))
    def spec_fn() -> mujoco.MjSpec:
        spec = mujoco.MjSpec.from_file(rd.mjcf)
        for item in (*spec.actuators, *spec.keys): spec.delete(item)
        for j in spec.joints:
            if j.name in rd.armature: j.armature = rd.armature[j.name]
        for g in spec.geoms:
            if g.contype or g.conaffinity: g.contype, g.conaffinity = 1, 1
        for b1, b2 in excl_pairs:
            spec.add_exclude(bodyname1=b1, bodyname2=b2)
        return spec
    default_q = {re.escape(j): float(v) for j, v in rd.default_q.items()}
    actuators = lambda: tuple(
        BuiltinVelocityActuatorCfg(target_names_expr=(re.escape(j),), damping=rd.kd[j], effort_limit=rd.effort[j], armature=rd.armature[j]) if j in wheels else
        BuiltinPositionActuatorCfg(target_names_expr=(re.escape(j),), stiffness=rd.kp[j], damping=rd.kd[j], effort_limit=rd.effort[j], armature=rd.armature[j])
        for j in joints)
    robot_cfg = lambda: EntityCfg(init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, rd.init_height + init_clearance * scale), joint_pos=default_q, joint_vel={".*": 0.0}),
                                  spec_fn=spec_fn, articulation=EntityArticulationInfoCfg(actuators=actuators(), soft_joint_pos_limit_factor=0.9))
    def load_motion(path: str) -> MotionArrays:
        d = np.load(path); assert [str(n) for n in d["joint_names"]] == list(joints), path
        j = np.array(d["joint_pos"], dtype=np.float64); j[:, [joints.index(w) for w in wheels]] = 0.0
        return np.asarray(d["root_pos"], np.float64), np.asarray(d["root_quat_wxyz"], np.float64), j, float(d["fps"])
    return RobotSpec(
        name=name, mjcf_path=rd.mjcf, joint_names=joints, tracked_bodies=rd.tracked_bodies, default_joint_pos=default_q,
        action_scale=dict(rd.action_scale), com_body=rd.base, com_range=com_range, robot_cfg=robot_cfg,
        motion_dir=str(ROOT / "outputs" / "motions" / name), motion_glob="*.npz", load_motion=load_motion,
        dr=DomainRandCfg(joint_offset={".*": 0.01, **{re.escape(w): 0.0 for w in wheels}}, reset_pos=(0.05 * scale, 0.05 * scale, 0.01 * scale),
                         reset_lin_vel=(0.5 * scale**0.5, 0.5 * scale**0.5, 0.2 * scale**0.5)),
        solver=(10, 20, 1e-8, 50), velocity_joints=wheels, mirror=(tuple(rd.mirror_perm), tuple(rd.mirror_sign)), feet=tuple(rd.feet),
        contact_z=tuple(rd.contact_z), velocity_limit=tuple(rd.velocity_limit[w] for w in wheels),
        joint_velocity_limit=tuple(rd.velocity_limit[j] for j in joints), term_ori=TERM_ORI, length_scale=scale,
        soft_q_limits=rd.soft_q_limits, action_limit=action_limit)

def get_robot(name: str) -> RobotSpec:
    cfg = config_path(name)
    if not cfg.exists(): raise FileNotFoundError(f"Unknown robot {name!r}: expected {cfg}")
    return make_spec(name)
