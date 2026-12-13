"""Unitree G1 High-Altitude Plum-Blossom Poles Parkour (`python -m anytask poles`)."""
import json, time
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import casadi as ca
import numpy as np
from anytask import (
    ApparatusRobot, Cylinder, FOOT_PTS, G, INF, Plane, Scene, align_quat_hemi, ballistic_flight_guess,
    default_out_dir, finalize_studio_scene, init_studio_scene, jac_wrench, pyramid_cone_viol, ry_rz_quat,
    sample_multiphase_250hz, set_joints, stance_guess, xml_camera, xml_geom, xml_lights, xml_materials,
)
from anytask.apparatus import audit_single_body_250hz, clr, compile_build, run_single_body_task, solve_unified
from anyto.unified import (
    BodySpec, BoxGoal, ContactSpec, DimensionlessCostCfg, JointBox, MotionSpec, PhaseSpec, PostureHint,
    QuatCone, RotEntry, StateFix,
)

HEEL_CORNERS = ('LF_ll', 'RF_lr')
DEFAULT_OUT_DIR = default_out_dir('poles')
SWEEP_DIR = Path('outputs/anytask/sweeps/poles')
_FORCE = ({'F_foot': 18}, lambda o, gi, m, v: o['F_foot'].__setitem__(gi, v))


@dataclass(frozen=True)
class Pole:
    x: float; y: float; z_top: float; radius: float = 0.16


@dataclass(frozen=True)
class PolesArena:
    poles: tuple[Pole, ...] = (Pole(0.00, 0.00, 1.10), Pole(1.10, +0.22, 1.45), Pole(2.25, -0.20, 1.80), Pole(3.45, 0.00, 2.10))
    friction: float = 0.85; mat_x_min: float = 4.20; mat_x_max: float = 6.20; mat_half_y: float = 1.05

    @property
    def n_poles(self) -> int: return len(self.poles)
    def pole_top(self, idx: int) -> np.ndarray: p = self.poles[idx]; return np.array([p.x, p.y, p.z_top], dtype=float)

    def scene(self) -> Scene:
        return Scene([Plane('floor')] + [Cylinder(f'pole_{i}_col', (p.x, p.y), 0.0, p.z_top, p.radius, rgba='0 0 0 0', group=3, friction=self.friction)
                                         for i, p in enumerate(self.poles)])

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction, add_floor=True)
        xml_materials(asset, [('pole_shaft', '0.24 0.22 0.23 1.0', 0.45, 0.55), ('pole_collar', '0.16 0.17 0.20 1.0', 0.50, 0.60),
                              ('pole_cap_crimson', '0.78 0.16 0.18 1.0', 0.35, 0.40), ('pole_cap_gold', '0.88 0.64 0.14 1.0', 0.55, 0.65),
                              ('target_ring_white', '0.97 0.97 0.98 1.0', 0.15, 0.20), ('target_bull_dark', '0.22 0.18 0.20 1.0', 0.20, 0.25),
                              ('landing_mat', '0.16 0.38 0.72 1.0', 0.10, 0.10), ('landing_mat_border', '0.12 0.24 0.46 1.0', 0.10, 0.10), ('mat_stripe', '0.96 0.97 0.99 1.0', 0.10, 0.10)])
        xml_lights(wb, [('2.2 -5.2 6.8', '0.08 0.55 -1.0', '0.80 0.80 0.78', True), ('5.8 4.2 5.8', '-0.35 -0.45 -1.0', '0.46 0.48 0.52', False), ('-2.5 3.0 4.5', '0.45 -0.25 -0.85', '0.32 0.34 0.38', False)])
        mx, mhx = 0.5 * (self.mat_x_min + self.mat_x_max), 0.5 * (self.mat_x_max - self.mat_x_min)
        xml_geom(wb, 'landing_mat_outer', 'box', pos=[mx, 0, -0.0098], size=[mhx + 0.06, self.mat_half_y + 0.06, 0.010], material='landing_mat_border')
        xml_geom(wb, 'landing_mat_top', 'box', pos=[mx, 0, -0.0090], size=[mhx, self.mat_half_y, 0.010], material='landing_mat')
        xml_geom(wb, 'landing_mat_centerline', 'box', pos=[mx, 0, 0.0014], size=[mhx - 0.14, 0.024, 0.0006], material='mat_stripe')
        for sgn in (-1.0, 1.0): xml_geom(wb, f'landing_mat_sideline_{"pos" if sgn > 0 else "neg"}', 'box', pos=[mx, sgn * (self.mat_half_y - 0.14), 0.0014], size=[mhx - 0.14, 0.018, 0.0006], material='mat_stripe')
        pb = ET.SubElement(wb, 'body', {'name': 'poles_apparatus', 'pos': '0 0 0'})
        self.scene().emit_xml(pb)
        for idx, pole in enumerate(self.poles):
            cap_h, shaft_h, cap_mat = 0.050, pole.z_top - 0.050, ('pole_cap_gold' if idx == self.n_poles - 1 else 'pole_cap_crimson')
            xml_geom(pb, f'pole_{idx}_shaft', 'cylinder', pos=[pole.x, pole.y, 0.5 * shaft_h], size=[pole.radius - 0.018, 0.5 * shaft_h], material='pole_shaft')
            xml_geom(pb, f'pole_{idx}_base_collar', 'cylinder', pos=[pole.x, pole.y, 0.0325], size=[pole.radius + 0.045, 0.0325], material='pole_collar')
            xml_geom(pb, f'pole_{idx}_neck', 'cylinder', pos=[pole.x, pole.y, shaft_h - 0.020], size=[pole.radius - 0.006, 0.022], material='pole_collar')
            xml_geom(pb, f'pole_{idx}_cap', 'cylinder', pos=[pole.x, pole.y, pole.z_top - 0.5 * cap_h], size=[pole.radius, 0.5 * cap_h], material=cap_mat)
            for rn, rr, rm, dz in (('ring_outer', 0.86, 'target_ring_white', 0.0003), ('ring_mid_bg', 0.74, cap_mat, 0.0006), ('ring_inner', 0.44, 'target_ring_white', 0.0009), ('ring_bull', 0.24, 'target_bull_dark', 0.0012)):
                xml_geom(pb, f'pole_{idx}_{rn}', 'cylinder', pos=[pole.x, pole.y, pole.z_top - 0.002 + dz], size=[pole.radius * rr, 0.0020], material=rm)
        xml_camera(wb, 'cam_profile', '2.65 -7.50 1.80', '1 0 0 0 0 1', 42); xml_camera(wb, 'cam_iso', '-1.35 -5.85 3.10', '0.80 -0.60 0.00 0.14 0.19 0.972', 44)
        return finalize_studio_scene(root, out_xml)


class PolesRobot(ApparatusRobot):
    def __init__(self, config_path: str | Path | None = None):
        super().__init__(config_path or 'g1', extra_limit_overrides={'left_hip_roll_joint': {'lower': -0.25, 'upper': 0.35}, 'right_hip_roll_joint': {'lower': -0.35, 'upper': 0.25},
                                                                    'left_knee_joint': {'lower': 0.00, 'upper': 2.75}, 'right_knee_joint': {'lower': 0.00, 'upper': 2.75}}, gym_limits=True, add_spec_frames=True)
        t = self.tree; lf_id, rf_id = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
        self.add_sole_frames('pole')
        self.heel_corner_frames = {'LF_ll': self.add_contact_frame('pole_LF_ll', lf_id, [-0.050, +0.022, -0.035]), 'RF_lr': self.add_contact_frame('pole_RF_lr', rf_id, [-0.050, -0.022, -0.035])}
        self.include_hands_in_body(); self.add_standard_foot_spheres()
        # Ensure extreme aerial backflip-tuck foot-to-upper-arm pairs are included in self-collision.
        extra_pairs = {
            (i, j)
            for i, li in enumerate(self.sphere_links)
            for j, lj in enumerate(self.sphere_links)
            if i < j and (('ankle_roll' in li and 'shoulder_yaw' in lj) or ('shoulder_yaw' in li and 'ankle_roll' in lj))
        }
        self.pairs = sorted(set(self.pairs) | extra_pairs)

    def _place_soles_on(self, q: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
        q = q.copy(); oMf_p = self.tree.frame_placements(q)[3]
        pts = np.array([oMf_p[fid] for fid in (*self.foot_frames.values(), *self.heel_corner_frames.values())])
        q[0] += target_xyz[0] - 0.5 * (pts[:, 0].min() + pts[:, 0].max()); q[1] += target_xyz[1] - 0.5 * (pts[:, 1].min() + pts[:, 1].max()); q[2] += target_xyz[2] - pts[:, 2].min(); return q

    def _pose(self, target_xyz, dz, yaw, pitch, specs, waist_p=0.0):
        extra = [('waist_pitch_joint', waist_p)] if waist_p else ()
        return self._place_soles_on(self.make_pose(target_xyz, dz, yaw, pitch, specs, extra_specs=extra), target_xyz)

    def pole_stand_pose(self, target_xyz, yaw=0.0):
        return self._pose(target_xyz, 0.78, yaw, 0.0, [('hip_pitch_joint', -0.22, False), ('hip_roll_joint', -0.075, True), ('knee_joint', 0.44, False), ('ankle_pitch_joint', -0.22, False), ('ankle_roll_joint', 0.075, True), ('shoulder_pitch_joint', 0.18, False), ('shoulder_roll_joint', 0.28, True), ('elbow_joint', 1.05, False)])
    def pole_crouch_pose(self, target_xyz, yaw=0.0, pitch_lean=0.18):
        return self._pose(target_xyz, 0.58, yaw, pitch_lean, [('hip_pitch_joint', -1.05, False), ('hip_roll_joint', -0.085, True), ('knee_joint', 1.55, False), ('ankle_pitch_joint', -0.50 - pitch_lean, False), ('ankle_roll_joint', 0.075, True), ('shoulder_pitch_joint', 0.45, False), ('shoulder_roll_joint', 0.30, True), ('elbow_joint', 0.90, False)], waist_p=0.12)
    def ground_crouch_pose(self, x_land=5.00, yaw=np.pi):
        return self._pose(np.array([x_land, 0.0, 0.0]), 0.55, yaw, 0.22, [('hip_pitch_joint', -1.12, False), ('knee_joint', 1.65, False), ('ankle_pitch_joint', -0.75, False), ('shoulder_pitch_joint', -0.75, False), ('shoulder_roll_joint', 0.35, True), ('elbow_joint', 0.85, False)], waist_p=0.14)
    def ground_salute_pose(self, x_land=5.00, yaw=np.pi):
        return self._pose(np.array([x_land, 0.0, 0.0]), 0.78, yaw, 0.0, [('hip_pitch_joint', -0.18, False), ('knee_joint', 0.36, False), ('ankle_pitch_joint', -0.18, False), ('shoulder_pitch_joint', -2.20, False), ('shoulder_roll_joint', 0.45, True), ('elbow_joint', 1.38, False)])

    def symbolic(self, arena: PolesArena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        t = self.tree; f_foot = ca.SX.sym('f_foot', 18)
        lf_id, rf_id = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
        excl = lambda pole, floor: ([] if floor else ['floor']) + ([f'pole_{pole}_col'] if pole is not None else [])
        cl = lambda nm, spheres, pole, floor: self.clear_fn(nm, q, oMf_p, spheres, lambda p, rad: arena.scene().sx_min_clearance(p, rad, exclude=excl(pole, floor), beta=350.0))
        out = {**base,
               'inv_dyn_foot': ca.Function('inv_dyn_foot', [q, v, a, f_foot], [rnea - jac_wrench(jac, self.foot_frames, FOOT_PTS, f_foot)]),
               'foot_kin': ca.Function('foot_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in FOOT_PTS]), ca.vertcat(*[oMf_p[self.heel_corner_frames[nm]] for nm in HEEL_CORNERS]), ca.vertcat(jac(lf_id) @ v, jac(rf_id) @ v)]),
               'body_clear': cl('body_clear', self.body_spheres, None, True), 'foot_clear_all': cl('foot_clear_all', self.foot_spheres, None, True),
               'foot_clear_nofloor': cl('foot_clear_nofloor', self.foot_spheres, None, False),
               'foot_clear_excl': {i: cl(f'fc_e{i}', self.foot_spheres, i, True) for i in range(arena.n_poles)}}
        self._sym_cache[arena] = out; return out


@dataclass
class Phase: name: str; mode: str; n: int; T: tuple[float, float]; from_pole: int | None = None; to_pole: int | None = None
@dataclass
class PolesProblem: robot: PolesRobot; arena: PolesArena; phases: list[Phase]; q_pole_stand: list[np.ndarray]; q_pole_crouch: list[np.ndarray]; q_ground_crouch: np.ndarray; q_ground_salute: np.ndarray


def mode_pole_idx(mode: str) -> int | None: return int(mode[4:]) if mode.startswith('pole') else None


def make_problem(x_land_nom: float = 5.05, friction: float = 0.85) -> PolesProblem:
    r, a = PolesRobot('g1'), PolesArena(friction=friction)
    q_ps, q_pc = [r.pole_stand_pose(a.pole_top(i), 0.0) for i in range(a.n_poles)], [r.pole_crouch_pose(a.pole_top(i), 0.0) for i in range(a.n_poles)]
    q_ps[3][3:7], q_pc[3][3:7] = -q_ps[3][3:7], -q_pc[3][3:7]
    q_gc, q_gs, q_ref = r.ground_crouch_pose(x_land_nom, np.pi), r.ground_salute_pose(x_land_nom, np.pi), ry_rz_quat(-4.0 * np.pi, np.pi)
    q_gc[3:7], q_gs[3:7] = align_quat_hemi(q_gc[3:7], q_ref), align_quat_hemi(q_gs[3:7], q_ref)
    phases = [Phase('pole0_launch', 'pole0', 7, (0.35, 1.30)), Phase('hop_0_to_1', 'flight', 6, (0.30, 0.85), 0, 1), Phase('pole1_rebound', 'pole1', 7, (0.30, 1.15)),
              Phase('hop_1_to_2', 'flight', 6, (0.30, 0.85), 1, 2), Phase('pole2_rebound', 'pole2', 8, (0.35, 1.30)), Phase('flip_2_to_3', 'flight', 11, (0.48, 1.10), 2, 3),
              Phase('pole3_rebound', 'pole3', 7, (0.35, 1.15)), Phase('dismount_flip_twist', 'flight', 12, (0.65, 1.45), 3, None), Phase('ground_crouch_salute', 'mat', 8, (0.55, 1.35))]
    return PolesProblem(r, a, phases, q_ps, q_pc, q_gc, q_gs)


def _phase_goals(pb: PolesProblem, ip: int, n: int) -> list:
    r, arena, z_gs = pb.robot, pb.arena, float(pb.q_ground_salute[2])
    q_up0, q_bf_q1, q_bf_inv, q_bf_q3, q_up2 = (ry_rz_quat(th, 0.0) for th in (0.0, -0.75 * np.pi, -1.05 * np.pi, -1.55 * np.pi, -2.0 * np.pi))
    q_tw_q1, q_tw_inv, q_tw_spin, q_tw_end = (ry_rz_quat(th * np.pi, ps * np.pi) for th, ps in ((-2.60, 0.12), (-3.05, 0.45), (-3.55, 0.82), (-4.0, 1.0)))
    at = lambda f: int(round(f * n))
    hop = [QuatCone('g1', q_up0, 0.78, at='mid'), QuatCone('g1', q_up0, 0.85, at='end')]
    takeoff = lambda vx, vz, extra: [BoxGoal('g1', 0, *vx, at='end', is_vel=True), BoxGoal('g1', 2, *vz, at='end', is_vel=True), extra]
    return {
        0: [StateFix('g1', q=pb.q_pole_stand[0], v=np.zeros(r.nv), at='start'), *takeoff((0.80, 3.80), (2.00, 6.20), QuatCone('g1', q_up0, 0.80, at='end'))],
        1: hop, 3: list(hop),
        2: [QuatCone('g1', q_up0, 0.82, at='mid'), *takeoff((0.80, 3.80), (2.00, 6.20), QuatCone('g1', q_up0, 0.80, at='end'))],
        4: [QuatCone('g1', q_up0, 0.82, at='mid'), *takeoff((0.80, 3.80), (2.50, 6.80), BoxGoal('g1', 4, -10.0, -1.20, at='end', is_vel=True))],
        5: [QuatCone('g1', q_bf_q1, 0.45, at=at(0.35)), RotEntry('g1', 2, 2, -INF, -0.50, at=at(0.55)), QuatCone('g1', q_bf_inv, 0.50, at=at(0.55)),
            BoxGoal('g1', 2, arena.poles[3].z_top + 0.35, INF, at=at(0.55)), QuatCone('g1', q_bf_q3, 0.45, at=at(0.75)),
            QuatCone('g1', q_up2, 0.88, at='end'), RotEntry('g1', 2, 2, 0.80, INF, at='end')],
        6: [QuatCone('g1', q_up2, 0.82, at='mid'), *takeoff((0.70, 3.50), (1.20, 6.00), BoxGoal('g1', 4, -10.0, -1.20, at='end', is_vel=True))],
        7: [QuatCone('g1', q_tw_q1, 0.40, at=at(0.32)), RotEntry('g1', 2, 2, -INF, -0.45, at=at(0.50)), QuatCone('g1', q_tw_inv, 0.40, at=at(0.50)),
            BoxGoal('g1', 2, arena.poles[3].z_top + 0.15, INF, at=at(0.50)), RotEntry('g1', 1, 1, -INF, -0.35, at=at(0.75)),
            QuatCone('g1', q_tw_spin, 0.40, at=at(0.75)), QuatCone('g1', q_tw_end, 0.86, at='end'),
            RotEntry('g1', 0, 0, -INF, -0.78, at='end'), RotEntry('g1', 1, 1, -INF, -0.78, at='end'), RotEntry('g1', 2, 2, 0.78, INF, at='end')],
        8: [BoxGoal('g1', 2, 0.38, z_gs - 0.12, at=slice(2, 5)), StateFix('g1', v=np.zeros(r.nv), at='end'),
            BoxGoal('g1', 0, arena.mat_x_min + 0.35, arena.mat_x_max - 0.35, at='end'), BoxGoal('g1', 1, -0.35, 0.35, at='end'),
            BoxGoal('g1', 2, z_gs - 0.05, z_gs + 0.05, at='end'), QuatCone('g1', q_tw_end, 0.992, at='end'), JointBox('g1', pb.q_ground_salute[r.iq], tol=0.18, at='end')],
    }[ip]


def build_motion_spec(pb: PolesProblem) -> MotionSpec:
    r, arena = pb.robot, pb.arena
    fn, t = r.symbolic(arena), r.tree
    feet = dict(frame_ids=tuple(r.foot_frames[nm] for nm in FOOT_PTS), friction=arena.friction, pos_tol=2e-3,
                vel_frame_ids=(t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')))
    heel_fids = tuple(r.heel_corner_frames[nm] for nm in HEEL_CORNERS)
    phases = []
    for ip, p in enumerate(pb.phases):
        n, p_idx = p.n, mode_pole_idx(p.mode)
        sc_at = 'all'
        clears = [clr(fn['body_clear'], 0.015), clr(fn['selfcol'], 0.0, sc_at)]
        goals = _phase_goals(pb, ip, n)
        if p_idx is not None:
            pole = arena.poles[p_idx]
            contacts = (ContactSpec('foot', 'g1', 'surface', z_plane=pole.z_top, disk=(pole.x, pole.y, pole.radius - 0.004),
                                    extra_disk_frame_ids=heel_fids, skip_end_fixed_v=False, **feet),)
            goals.append(PostureHint('g1', pb.q_pole_crouch[0][r.iq], slice(3, 6) if n >= 8 else slice(2, 5)))
        elif p.mode == 'mat':
            contacts = (ContactSpec('foot', 'g1', 'surface', z_plane=0.0, skip_start_fixed=False, **feet,
                                    box_xy=((arena.mat_x_min, arena.mat_x_max), (-arena.mat_half_y + 0.15, arena.mat_half_y - 0.15))),)
            goals += [PostureHint('g1', pb.q_ground_crouch[r.iq], slice(2, 5)), PostureHint('g1', pb.q_ground_salute[r.iq], slice(6, n + 1))]
        else:
            contacts = ()
            fc_from, fc_all = fn['foot_clear_excl'][p.from_pole], fn['foot_clear_all']
            fc_to = fn['foot_clear_excl'][p.to_pole] if p.to_pole is not None else fn['foot_clear_nofloor']
            clears += [clr(fc_from, 0.015, 'nodes', slice(0, 1), False), clr(fc_all, 0.006, 'nodes', slice(1, 2), False),
                       clr(fc_all, 0.006, 'nodes', slice(n - 1, n), False), clr(fc_to, 0.015, 'nodes', slice(n, n + 1), False),
                       clr(fc_from, 0.015, 'mid', slice(0, 1)), clr(fc_all, 0.008, 'mid', slice(1, n - 1)), clr(fc_to, 0.015, 'mid', slice(n - 1, n))]
            if n > 3:
                clears.append(clr(fc_all, 0.012, 'nodes', slice(2, n - 1), False))
        phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clears), tuple(goals),
                                q_nom_override={'g1': pb.q_ground_salute if p.mode == 'mat' else pb.q_pole_stand[0]},
                                tuck_bodies={'g1': 1.0} if ip in (5, 7) else {},
                                sym_scale={'g1': 0.35 if ip == 7 else 1.0},
                                np_scale={'g1': 0.25 if ip == 7 else 1.0},
                                posture_scale={'g1': 0.0 if p.mode == 'mat' else 1.0}, metadata={'mode': p.mode}))
    body = BodySpec('g1', r, q_nom=pb.q_ground_salute.copy(), h_ref=float(pb.q_ground_salute[2]))
    return MotionSpec('poles', (body,), tuple(phases), DimensionlessCostCfg())


def build(pb: PolesProblem): return compile_build(pb, build_motion_spec)


def initial_guess(pb: PolesProblem) -> list[dict]:
    r, arena = pb.robot, pb.arena; fn, q_tuck, ph = r.symbolic(arena), pb.q_pole_stand[0].copy(), pb.phases
    set_joints(r, q_tuck, [('hip_pitch_joint', -1.55, False), ('hip_roll_joint', -0.05, True), ('knee_joint', 2.05, False), ('ankle_pitch_joint', 0.10, False),
                           ('shoulder_pitch_joint', -0.55, False), ('shoulder_roll_joint', 0.35, True), ('elbow_joint', 0.85, False)], sym=True, clip_margin=0.02)
    set_joints(r, q_tuck, [('waist_pitch_joint', 0.14)], clip_margin=0.02); q_tuck_j = q_tuck[r.iq]; T_nom = [0.60, 0.50, 0.35, 0.50, 0.38, 0.65, 0.55, 0.78, 0.62]
    st = lambda ip, q0, qc, qe, tgt, z0=False, z1=False, sb=0.45: stance_guess(r, q0, qc, qe, tgt, ph[ip].n, T_nom[ip], len(FOOT_PTS), z0=z0, z1=z1, sb=sb, place_fn=r._place_soles_on)
    fly = lambda ip, q0, q1, *ang, **kw: ballistic_flight_guess(r, fn['com'], q0, q1, ph[ip].n, T_nom[ip], *ang, q_tuck=q_tuck_j, **kw)
    q_ptd = []
    for k in range(arena.n_poles):
        qk = pb.q_pole_crouch[k].copy(); qk[r.iq] = 0.45 * pb.q_pole_stand[k][r.iq] + 0.55 * pb.q_pole_crouch[k][r.iq]
        q_ptd.append(r._place_soles_on(qk, arena.pole_top(k)))
    q_td = pb.q_ground_crouch.copy(); q_td[r.iq], q_td[3:7] = 0.55 * pb.q_ground_salute[r.iq] + 0.45 * pb.q_ground_crouch[r.iq], ry_rz_quat(-4 * np.pi, np.pi)
    q_td = r._place_soles_on(q_td, np.array([pb.q_ground_salute[0], 0.0, 0.0]))
    flights = {1: (q_ptd[1], (0, 0), dict(amp=0.50)), 3: (q_ptd[2], (0, 0), dict(amp=0.50)), 5: (q_ptd[3], (0, -2 * np.pi), dict(amp=0.85)),
               7: (q_td, (-2 * np.pi, -4 * np.pi, 0, np.pi), dict(amp=0.75, twist_win=(0.18, 0.94)))}
    imp = lambda vp, vn: np.repeat([0.0, 0.0, 0.35 * r.mass * max(0.0, float(vn[2] - vp[2])) / len(FOOT_PTS)], len(FOOT_PTS)).reshape(3, -1).T.ravel()
    Q, V, A, F = st(0, pb.q_pole_stand[0], pb.q_pole_crouch[0], pb.q_pole_stand[0], arena.pole_top(0), True, False, 0.52)
    out = [dict(Q=Q, V=V, A=A, T=T_nom[0], F=F, P_imp=None)]
    for ip in range(1, len(ph)):
        prev = out[-1]
        if ip in flights:
            q1, ang, kw = flights[ip]
            Q, V, A = fly(ip, prev['Q'][:, -1], q1, *ang, **kw); prev['V'][:, -1] = V[:, 0]
            out.append(dict(Q=Q, V=V, A=A, T=T_nom[ip], F=None, P_imp=None))
        else:
            k = mode_pole_idx(ph[ip].mode)
            tgt = (pb.q_pole_crouch[k], pb.q_pole_stand[k], arena.pole_top(k)) if k is not None else (pb.q_ground_crouch, pb.q_ground_salute, np.array([pb.q_ground_salute[0], 0.0, 0.0]), False, True, 0.35)
            Q, V, A, F = st(ip, prev['Q'][:, -1], *tgt)
            out.append(dict(Q=Q, V=V, A=A, T=T_nom[ip], F=F, P_imp=imp(prev['V'][:, -1], V[:, 0])))
    return out


def solve(pb: PolesProblem, guess=None, max_iter: int = 1800, tol: float = 1e-6, verbose: bool = True, ipopt=None):
    return solve_unified(pb, build_motion_spec, initial_guess, 'g1', 'foot', guess=guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt)


def audit_trajectory(pb: PolesProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena); mg = r.mass * G
    pole_names = {'floor'} | {f'pole_{pi}_col' for pi in range(arena.n_poles)}
    def _extra(tr, _ser, s):
        Q, V, F_foot, modes, pidx = (tr[k] for k in ('Q', 'V', 'F_foot', 'modes', 'phase_idx')); N = len(tr['t'])
        fp_all, hc_all, _ = fn['foot_kin'].map(N)(Q.T, V.T)
        fp_all, hc_all = np.array(fp_all).T.reshape(N, 6, 3), np.array(hc_all).T.reshape(N, 2, 3)
        r22 = np.array([float(np.array(fn['base_rot'](Q[i]))[2, 2]) for i in range(N)])
        cop_r, sole_r, stance_xy = [], [], {}
        for i in range(N):
            m = str(modes[i]); pi_ = mode_pole_idx(m)
            if pi_ is None and m != 'mat':
                continue
            stance_xy.setdefault(int(pidx[i]), []).append(fp_all[i, :, :2])
            if pi_ is not None:
                pole = arena.poles[pi_]; pts = np.vstack([fp_all[i], hc_all[i]])
                sole_r.append(float(np.max(np.hypot(pts[:, 0] - pole.x, pts[:, 1] - pole.y))))
                w = np.maximum(F_foot[i, 2::3], 0.0)
                if float(np.sum(w)) > 10.0:
                    cop = np.sum(fp_all[i, :, :2] * w[:, None], axis=0) / float(np.sum(w))
                    cop_r.append(float(np.hypot(cop[0] - pole.x, cop[1] - pole.y)))
        max_drift = max((float(np.max(np.linalg.norm(np.asarray(v) - np.asarray(v)[0:1], axis=2))) for v in stance_xy.values() if len(v) >= 2), default=0.0)
        return dict(max_pelvis_z_m=float(np.max(Q[:, 2])), landing_x_m=float(Q[-1, 0]), pole_cap_radius_m=float(arena.poles[0].radius),
                    max_pole_cop_radius_m=max(cop_r, default=0.0), max_pole_sole_radius_m=max(sole_r, default=0.0),
                    max_contact_drift_mm=float(max_drift * 1000.0), min_body_clear_mm=s['min_env_clear_mm'],
                    max_mujoco_pen_mm=s['max_mujoco_env_pen_mm'],
                    max_env_pen_mm=s['max_mujoco_env_pen_mm'], max_self_pen_mm=s['max_mujoco_self_pen_mm'],
                    min_flip23_r22=float(np.min(r22[pidx == 5])) if np.any(pidx == 5) else 1.0,
                    min_dismount_r22=float(np.min(r22[pidx == 7])) if np.any(pidx == 7) else 1.0)
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: fn['inv_dyn_flight'] if m == 'flight' else fn['inv_dyn_foot'],
        force_for_mode=lambda m, tr, idx: None if m == 'flight' else tr['F_foot'][idx],
        env_geom_filter=lambda mm, gi: (mm.geom(gi).name or '') in pole_names,
        cone_viol_fn=lambda i, m, tr: 0.0 if m == 'flight' else pyramid_cone_viol(tr['F_foot'][i], arena.friction, len(FOOT_PTS)) / mg,
        env_clear_fn={'*': fn['body_clear']}, selfcol_fn=fn['selfcol'], extra_summary_fn=_extra,
    )


def run_friction_sweep(out_dir: Path | None = None, mus: tuple[float, ...] = (0.75, 0.85, 0.95), max_iter: int = 1800, verbose: bool = False) -> dict:
    """Full solve + 250 Hz audit of the poles course at every pole friction coefficient mu; writes `sweep.json` receipt."""
    out = Path(out_dir) if out_dir is not None else SWEEP_DIR
    out.mkdir(parents=True, exist_ok=True)
    summary = dict(task='poles', param='friction', values=list(mus), results=[])
    for mu in mus:
        pb, tag = make_problem(friction=mu), f'mu{mu:.2f}'
        t0 = time.perf_counter()
        sol, meta = solve(pb, max_iter=max_iter, verbose=verbose, ipopt={'ipopt.output_file': str(out / f'ipopt_{tag}.log'), 'ipopt.file_print_level': 5})
        traj = sample_multiphase_250hz(pb.robot, sol, force_channels=_FORCE[0], assign_force_fn=_FORCE[1])
        audit, _ = audit_trajectory(pb, traj, pb.arena.build_mujoco_scene(pb.robot.mjcf_path, out / f'arena_{tag}.xml'))
        np.savez_compressed(out / f'traj_{tag}.npz', **{k: traj[k] for k in ('t', 'Q', 'V', 'A', 'F_foot', 'phase_idx')})
        summary['results'].append(dict(task='poles', param='friction', value=mu, mode='solve', nx=int(meta['telemetry']['nx']), n_phases=len(pb.phases),
                                       ok=bool(meta['ok']), status=str(meta['status']), iters=int(meta['iters']), wall_s=round(time.perf_counter() - t0, 3),
                                       objective=float(meta['objective']), audit_250hz=audit))
        (out / 'sweep.json').write_text(json.dumps(summary, indent=2, default=float) + '\n')
    return summary


def run_extension(out_dir: Path | None = None, max_iter: int | None = None, fps: int = 30, render_only: bool = False, verbose: bool = True):
    return run_single_body_task(
        'poles', make_problem(), solve, audit_trajectory, *_FORCE, out_dir=out_dir or DEFAULT_OUT_DIR, max_iter=max_iter, default_max_iter=1800,
        cams={'iso': 'cam_iso', 'profile': 'cam_profile'}, poster_t_fn=(7, 0.5),
        strip_t_fn=[(0, 0.0), (1, 0.5), (2, 0.45), (3, 0.5), (4, 0.45), (5, 0.5), (6, 0.45), (7, 0.25), (7, 0.52), (7, 0.78), (8, 0.30), 'end'],
        save_keys=('t', 'Q', 'V', 'A', 'F_foot', 'modes', 'phase_idx', 'phase_edges'), fps=fps, render_only=render_only, verbose=verbose,
    )


if __name__ == '__main__':
    run_extension()
