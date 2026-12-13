"""Unitree G1 Parkour 2-Step Run-Up Wall-Kick Backflip (`python -m anytask wallflip`)."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import casadi as ca
import numpy as np
from anytask import (
    ApparatusRobot, Box, FOOT_PTS, G, HAND_NAMES, INF, Plane, Scene, align_quat_hemi, audit_single_body_250hz, ballistic_flight_guess,
    default_out_dir, fd_vel_acc, finalize_studio_scene, init_studio_scene, interp_q, jac_wrench, multi_cone_3d, pyramid_cone_viol,
    ry_quat, selfcol_ik_term, set_joints, solve_pose_ik, xml_camera, xml_geom, xml_lights, xml_materials,
)
from anytask.tasks._g1 import G1TaskRobot
from anytask.apparatus import clr, compile_build, run_single_body_task, solve_unified
from anyto.unified import (
    BodySpec, BoxGoal, ContactSpec, DimensionlessCostCfg, JointBox, MotionSpec, PhaseSpec, PostureHint, QuatCone, RotEntry, StateFix,
)

LF_PTS, RF_PTS = ('LF_ul', 'LF_ur', 'LF_hl'), ('RF_ul', 'RF_ur', 'RF_hl')
WALL_N, WALL_T1, WALL_T2 = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
DEFAULT_OUT_DIR = default_out_dir('wallflip')
WALLFLIP_LIMIT_OVERRIDES = {'waist_yaw_joint': {'lower': -0.28, 'upper': 0.28}, 'waist_roll_joint': {'lower': -0.22, 'upper': 0.22}}


@dataclass(frozen=True)
class WallFlipArena:
    x_wall: float = 1.40; wall_thick: float = 0.40; wall_half_y: float = 1.45; wall_height: float = 3.20
    friction_floor: float = 0.92; friction_wall: float = 1.05

    def wall_box(self): return np.array([self.x_wall + 0.5 * self.wall_thick, 0.0, 0.5 * self.wall_height]), np.array([0.5 * self.wall_thick, self.wall_half_y, 0.5 * self.wall_height])
    def scene(self) -> Scene:
        c, h = self.wall_box()
        return Scene([Plane('floor'), Box('wall_solid', tuple(c), tuple(h), material='wall_brick', friction=self.friction_wall)])
    def sx_clear(self, p, rad, *, include_floor=True, include_wall=True, ks_beta=350.0):
        excl = [nm for nm, keep in (('floor', include_floor), ('wall_solid', include_wall)) if not keep]
        return self.scene().sx_min_clearance(p, rad, exclude=excl, beta=ks_beta)
    def np_clear(self, p, rad, *, include_floor=True, include_wall=True):
        excl = [nm for nm, keep in (('floor', include_floor), ('wall_solid', include_wall)) if not keep]
        return self.scene().np_min_clearance(p, rad, exclude=excl)

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction_floor, add_floor=True, strip_body_lights=True)
        xml_materials(asset, [('wall_brick', '0.68 0.31 0.24 1.0', 0.08, 0.12), ('wall_concrete', '0.78 0.80 0.83 1.0', 0.12, 0.15),
                              ('kick_pad', '0.16 0.20 0.26 1.0', 0.18, 0.22), ('kick_stripe', '0.94 0.66 0.14 1.0', 0.25, 0.30),
                              ('runway_mat', '0.17 0.38 0.68 1.0', 0.10, 0.12), ('runway_line', '0.96 0.97 0.99 1.0', 0.10, 0.10)])
        xml_lights(wb, [('-3.5 -5.5 6.8', '0.42 0.55 -0.72', '0.76 0.76 0.76', True, {'directional': 'true', 'specular': '0.24 0.24 0.24'}),
                        ('2.5 5.0 5.5', '-0.35 -0.50 -0.78', '0.40 0.42 0.46', False, {'directional': 'true', 'specular': '0.10 0.10 0.10'})])
        xml_geom(wb, 'runway_pad', 'box', pos=[-0.60, 0.0, -0.008], size=[2.00, 1.30, 0.009], material='runway_mat')
        xml_geom(wb, 'runway_center', 'box', pos=[-0.60, 0.0, 0.0012], size=[1.90, 0.025, 0.0006], material='runway_line')
        wbody = ET.SubElement(wb, 'body', {'name': 'kick_wall', 'pos': '0 0 0'}); c, h = self.wall_box()
        self.scene().emit_xml(wbody)
        xml_geom(wbody, 'wall_cap', 'box', pos=[c[0], 0.0, self.wall_height + 0.04], size=[h[0] + 0.03, h[1] + 0.03, 0.04], material='wall_concrete')
        xml_geom(wbody, 'wall_plinth', 'box', pos=[c[0], 0.0, 0.08], size=[h[0] + 0.015, h[1] + 0.02, 0.08], material='wall_concrete')
        xml_geom(wbody, 'wall_kick_pad', 'box', pos=[self.x_wall + 0.001, 0.0, 1.25], size=[0.002, 0.85, 0.55], material='kick_pad')
        xml_geom(wbody, 'wall_kick_stripe', 'box', pos=[self.x_wall - 0.001, 0.0, 1.25], size=[0.0015, 0.82, 0.035], material='kick_stripe')
        xml_camera(wb, 'studio_iso', '-2.85 -4.95 1.95', '0.88 -0.47 0.00 0.06 0.11 0.992', 48); xml_camera(wb, 'studio_profile', '-0.15 -5.45 1.45', '1 0 0 0 0 1', 46)
        return finalize_studio_scene(root, out_xml)


class WallFlipRobot(G1TaskRobot):
    def __init__(self, config_path=None):
        super().__init__(config_path or 'g1', extra_limit_overrides=WALLFLIP_LIMIT_OVERRIDES, gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
    def compactness_fn(self): return super().compactness_fn(list(self.hand_link_frames.values()) + list(self.foot_frames.values()))
    def _place_foot_on(self, q, pts, tgt): return self.place_foot_on(q, pts, tgt)
    def run_start_pose(self, x=-1.60):
        q = self.tree.neutral(); q[:3], q[3:7] = [x, 0.0, 0.74], ry_quat(0.14)
        set_joints(self, q, [('left_hip_pitch_joint', -0.42), ('left_knee_joint', 0.62), ('left_ankle_pitch_joint', -0.32), ('right_hip_pitch_joint', -0.18), ('right_knee_joint', 0.42), ('right_ankle_pitch_joint', -0.26), ('left_shoulder_pitch_joint', 0.35), ('right_shoulder_pitch_joint', -0.45), ('left_shoulder_roll_joint', 0.16), ('right_shoulder_roll_joint', -0.16), ('left_elbow_joint', 1.05), ('right_elbow_joint', 1.10)], clip_margin=0.03)
        return self.place_soles_on(q, np.array([x, 0.0, 0.0]))
    def run_step_pose(self, stance, phase, x):
        q = self.tree.neutral(); q[:3], q[3:7] = [x, 0.0, 0.74], ry_quat(0.18 if phase == 'plant' else 0.14)
        cfg = {('RF', 'plant'): [('right_hip_pitch_joint', -0.52), ('right_knee_joint', 0.58), ('right_ankle_pitch_joint', -0.22), ('left_hip_pitch_joint', 0.25), ('left_knee_joint', 0.95), ('left_ankle_pitch_joint', 0.15), ('left_shoulder_pitch_joint', -0.68), ('right_shoulder_pitch_joint', 0.58), ('left_shoulder_roll_joint', 0.15), ('right_shoulder_roll_joint', -0.15), ('left_elbow_joint', 1.15), ('right_elbow_joint', 1.05)],
               ('RF', 'push'): [('right_hip_pitch_joint', 0.18), ('right_knee_joint', 0.24), ('right_ankle_pitch_joint', 0.20), ('left_hip_pitch_joint', -0.82), ('left_knee_joint', 1.10), ('left_ankle_pitch_joint', -0.10), ('left_shoulder_pitch_joint', 0.58), ('right_shoulder_pitch_joint', -0.68), ('left_shoulder_roll_joint', 0.15), ('right_shoulder_roll_joint', -0.15), ('left_elbow_joint', 1.05), ('right_elbow_joint', 1.15)],
               ('LF', 'plant'): [('left_hip_pitch_joint', -0.58), ('left_knee_joint', 0.72), ('left_ankle_pitch_joint', -0.30), ('right_hip_pitch_joint', 0.20), ('right_knee_joint', 1.00), ('right_ankle_pitch_joint', 0.15), ('left_shoulder_pitch_joint', 0.55), ('right_shoulder_pitch_joint', -0.68), ('left_shoulder_roll_joint', 0.15), ('right_shoulder_roll_joint', -0.15), ('left_elbow_joint', 1.05), ('right_elbow_joint', 1.15)],
               ('LF', 'push'): [('left_hip_pitch_joint', 0.10), ('left_knee_joint', 0.22), ('left_ankle_pitch_joint', 0.24), ('right_hip_pitch_joint', -1.15), ('right_knee_joint', 1.35), ('right_ankle_pitch_joint', -0.15), ('left_shoulder_pitch_joint', -1.25), ('right_shoulder_pitch_joint', -1.25), ('left_shoulder_roll_joint', 0.18), ('right_shoulder_roll_joint', -0.18), ('left_elbow_joint', 0.95), ('right_elbow_joint', 0.95)]}[(stance, phase)]
        set_joints(self, q, cfg, clip_margin=0.03); return self._place_foot_on(q, RF_PTS if stance == 'RF' else LF_PTS, np.array([x, -0.11 if stance == 'RF' else 0.11, 0.0]))
    def standing_pose(self, x=-0.15): return self.g1_stand_pose(x, hip=-0.20, sh_p=-0.25, sh_r=0.18, elb=0.55)
    def crouch_pose(self, x=-0.15): return self.g1_crouch_pose(x, pitch=0.18, sh_p=-0.55, sh_r=0.25)
    def wall_plant_pose(self, arena, z_foot=1.20):
        q0 = self.tree.neutral(); q0[:3], q0[3:7] = [arena.x_wall - 0.62, 0.0, z_foot - 0.02], ry_quat(-0.30)
        set_joints(self, q0, [('right_hip_pitch_joint', -1.25), ('right_knee_joint', 1.25), ('right_ankle_pitch_joint', -0.15), ('left_hip_pitch_joint', -0.95), ('left_knee_joint', 1.60), ('left_ankle_pitch_joint', 0.25), ('left_shoulder_pitch_joint', -1.55), ('right_shoulder_pitch_joint', -1.55), ('left_elbow_joint', 0.85), ('right_elbow_joint', 0.85)], clip_margin=0.03)
        tgts = {'RF_ul': np.array([arena.x_wall, -0.09, z_foot + 0.09]), 'RF_ur': np.array([arena.x_wall, -0.15, z_foot + 0.09]), 'RF_hl': np.array([arena.x_wall, -0.12, z_foot - 0.08])}
        all_clr = list(self.body_spheres) + [(fid, rad, 'hand') for nm in HAND_NAMES for fid, rad in self.hand_mesh_spheres[nm]]; sc_pen = selfcol_ik_term(self, 0.010)
        def res(q, z):
            op = self.tree.frame_placements(q)[3]
            return np.concatenate([120.0 * (op[self.foot_frames[nm]] - pt) for nm, pt in tgts.items()] + [60.0 * np.array([max(0.0, 0.04 - arena.np_clear(op[fid], rad)) for fid, rad, _ in all_clr]), 40.0 * np.array([max(0.0, 0.10 - (arena.x_wall - op[self.foot_frames[nm]][0])) for nm in LF_PTS]), 90.0 * sc_pen(op), 4.0 * np.array([q[1], z[3], z[5]]), 0.4 * (z[6:] - q0[self.iq])])
        return solve_pose_ik(self, q0, res, pos_box=([-0.25, -0.10, -0.25], [0.25, 0.10, 0.25]), rot_box=([-0.35, -0.55, -0.35], [0.35, 0.55, 0.35]), q_margin=0.02, max_nfev=300, align_quat=True)
    def tuck_joint_target(self): return self.g1_tuck_joints(hip=-1.95, knee=2.25, sh_p=-0.90, sh_r=0.20, elb=1.35)

    def symbolic(self, arena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        t = self.tree; dv = ca.SX.sym('dv', t.nv); z0 = ca.SX.zeros(t.nv); M_dv = t.sx_rnea(q, z0, dv) - t.sx_rnea(q, z0, z0)
        f_fl, f_lf, f_rf, p_fl, p_lf, p_rf = ca.SX.sym('f_fl', 18), ca.SX.sym('f_lf', 9), ca.SX.sym('f_rf', 9), ca.SX.sym('p_fl', 18), ca.SX.sym('p_lf', 9), ca.SX.sym('p_rf', 9)
        lf_id, rf_id = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
        bh = self.hand_body_spheres()
        lf_sph, rf_sph = self.foot_side_spheres()
        inv_rf = ca.Function('inv_rf', [q, v, a, f_rf], [rnea - jac_wrench(jac, self.foot_frames, RF_PTS, f_rf)])
        imp_rf = ca.Function('imp_rf', [q, dv, p_rf], [M_dv - jac_wrench(jac, self.foot_frames, RF_PTS, p_rf)])
        out = {**base, 'inv_flight': base['inv_dyn_flight'], 'inv_rf': inv_rf, 'inv_wall': inv_rf, 'imp_rf': imp_rf, 'imp_wall': imp_rf,
               'inv_floor': ca.Function('inv_floor', [q, v, a, f_fl], [rnea - jac_wrench(jac, self.foot_frames, FOOT_PTS, f_fl)]),
               'inv_lf': ca.Function('inv_lf', [q, v, a, f_lf], [rnea - jac_wrench(jac, self.foot_frames, LF_PTS, f_lf)]),
               'imp_floor': ca.Function('imp_floor', [q, dv, p_fl], [M_dv - jac_wrench(jac, self.foot_frames, FOOT_PTS, p_fl)]),
               'imp_lf': ca.Function('imp_lf', [q, dv, p_lf], [M_dv - jac_wrench(jac, self.foot_frames, LF_PTS, p_lf)]),
               'foot_kin': ca.Function('foot_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in FOOT_PTS]), ca.vertcat(jac(lf_id) @ v, jac(rf_id) @ v)]),
               'lf_kin': ca.Function('lf_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in LF_PTS]), jac(lf_id) @ v]),
               'rf_kin': ca.Function('rf_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in RF_PTS]), jac(rf_id) @ v]),
               'clear_flight': self.clear_fn('cf', q, oMf_p, bh + list(self.foot_spheres), arena.sx_clear),
               'clear_floor': ca.Function('cfl', [q], [ca.vertcat(*[arena.sx_clear(oMf_p[f], rad) for f, rad, _ in bh], *[arena.sx_clear(oMf_p[f], rad, include_floor=False) for f, rad, _ in self.foot_spheres])]),
               'clear_rf': ca.Function('crf', [q], [ca.vertcat(*[arena.sx_clear(oMf_p[f], rad) for f, rad, _ in bh + lf_sph], *[arena.sx_clear(oMf_p[f], rad, include_floor=False) for f, rad, _ in rf_sph])]),
               'clear_lf': ca.Function('clf', [q], [ca.vertcat(*[arena.sx_clear(oMf_p[f], rad) for f, rad, _ in bh + rf_sph], *[arena.sx_clear(oMf_p[f], rad, include_floor=False) for f, rad, _ in lf_sph])]),
               'clear_wall': self.clear_fn('cw', q, oMf_p, bh + lf_sph, arena.sx_clear)}
        self._sym_cache[arena] = out; return out


@dataclass
class Phase: name: str; mode: str; n: int; T: tuple[float, float]
@dataclass
class WallFlipProblem:
    robot: WallFlipRobot; arena: WallFlipArena; phases: list[Phase]
    q_start: np.ndarray; q_rf_in: np.ndarray; q_rf_out: np.ndarray; q_lf_in: np.ndarray; q_lf_out: np.ndarray
    q_wall: np.ndarray; q_crouch: np.ndarray; q_land: np.ndarray; q_tuck_j: np.ndarray


def make_problem() -> WallFlipProblem:
    r, a = WallFlipRobot('g1'), WallFlipArena()
    phases = [Phase('run_start', 'floor', 5, (0.14, 0.34)), Phase('step0_LF', 'lf_floor', 6, (0.18, 0.38)), Phase('step1_RF', 'rf_floor', 6, (0.15, 0.36)),
              Phase('stride2_air', 'flight', 4, (0.06, 0.20)), Phase('step2_LF', 'lf_floor', 7, (0.16, 0.38)), Phase('wall_leap', 'flight', 6, (0.12, 0.34)),
              Phase('wall_kick', 'wall', 7, (0.12, 0.36)), Phase('wall_backflip', 'flight', 16, (0.55, 1.00)), Phase('land_stand', 'floor', 10, (0.45, 0.98))]
    return WallFlipProblem(r, a, phases, r.run_start_pose(-1.60), r.run_step_pose('RF', 'plant', -0.82), r.run_step_pose('RF', 'push', -0.82),
                           r.run_step_pose('LF', 'plant', -0.05), r.run_step_pose('LF', 'push', -0.05), r.wall_plant_pose(a, 1.20), r.crouch_pose(-0.15), r.standing_pose(-0.15), r.tuck_joint_target())


def build_motion_spec(pb: WallFlipProblem) -> MotionSpec:
    r, arena, fn, t = pb.robot, pb.arena, pb.robot.symbolic(pb.arena), pb.robot.tree
    lf_id, rf_id = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
    fids = lambda pts: tuple(r.foot_frames[nm] for nm in pts)
    clr_map = {'floor': fn['clear_floor'], 'rf_floor': fn['clear_rf'], 'lf_floor': fn['clear_lf'], 'wall': fn['clear_wall'], 'flight': fn['clear_flight']}
    wall_cone = lambda _q, f: multi_cone_3d(f, WALL_N, WALL_T1, WALL_T2, arena.friction_wall)
    q_end, zl = ry_quat(-2.0 * np.pi), float(pb.q_land[2])
    floor_c = lambda pts, vel, box, imp=None: (ContactSpec('contact', 'g1', 'surface', frame_ids=fids(pts), vel_frame_ids=vel, z_plane=0.0, pos_tol=1e-3, box_xy=box, friction=arena.friction_floor, pos_at_start_only=True, impact=imp),)
    vel_goals = lambda *rows: [BoxGoal('g1', i, lo, hi, at='end', is_vel=True) for i, lo, hi in rows]
    q_run = ry_quat(0.15)
    goals_by_ip = {
        0: [StateFix('g1', q=pb.q_start, v=np.zeros(r.nv), at='start'), *vel_goals((0, 0.25, 1.80), (2, -0.30, 0.45)),
            QuatCone('g1', q_run, 0.970, at=slice(1, pb.phases[0].n + 1))],
        1: [*vel_goals((0, 0.80, 2.60), (2, -0.50, 0.70)), QuatCone('g1', q_run, 0.970, at=slice(1, pb.phases[1].n + 1)),
            PostureHint('g1', pb.q_rf_in[r.iq], slice(pb.phases[1].n // 2, pb.phases[1].n + 1))],
        2: [*vel_goals((0, 1.30, 3.30), (2, 0.35, 2.10)), QuatCone('g1', q_run, 0.970, at=slice(1, pb.phases[2].n + 1)),
            PostureHint('g1', pb.q_rf_in[r.iq], slice(0, pb.phases[2].n // 2))],
        4: [*vel_goals((0, 1.10, 3.30), (2, 1.80, 4.50)), PostureHint('g1', pb.q_lf_in[r.iq], slice(0, pb.phases[4].n // 2))],
        6: vel_goals((0, -3.20, -0.70), (2, 1.60, 4.60), (4, -10.5, -3.5)),
        7: [RotEntry('g1', 2, 2, -INF, -0.60, at='mid'), QuatCone('g1', ry_quat(-np.pi), 0.55, at='mid'), BoxGoal('g1', 2, 1.15, INF, at='mid'), QuatCone('g1', q_end, 0.88, at='end'),
            RotEntry('g1', 2, 2, 0.80, INF, at='end'), PostureHint('g1', pb.q_tuck_j, slice(pb.phases[7].n // 4, 3 * pb.phases[7].n // 4 + 1))],
        8: [BoxGoal('g1', 2, 0.42, zl - 0.08, at=slice(2, 5)), StateFix('g1', v=np.zeros(r.nv), at='end'), BoxGoal('g1', 0, -1.25, arena.x_wall - 0.55, at='end'), BoxGoal('g1', 1, -0.25, 0.25, at='end'),
            BoxGoal('g1', 2, zl - 0.05, zl + 0.05, at='end'), QuatCone('g1', q_end, 0.992, at='end'), JointBox('g1', pb.q_land[r.iq], tol=0.20, at='end'),
            PostureHint('g1', pb.q_crouch[r.iq], slice(2, 5)), PostureHint('g1', pb.q_land[r.iq], slice(7, pb.phases[8].n + 1))],
    }
    q_nom = [pb.q_start, (pb.q_start, pb.q_rf_in), pb.q_rf_out, pb.q_lf_in, pb.q_lf_out, pb.q_wall, pb.q_wall, pb.q_land, pb.q_land]
    phases: list[PhaseSpec] = []
    for ip, p in enumerate(pb.phases):
        n, contacts, cf = p.n, (), clr_map[p.mode]
        clearances = [clr(fn['selfcol'], 0.002, 'both')] if fn['selfcol'] is not None else []
        if p.mode == 'floor':
            contacts = floor_c(FOOT_PTS, (lf_id, rf_id), ((-1.50, arena.x_wall - 0.30), (-0.55, 0.55)) if ip > 0 else None)
        elif p.mode == 'rf_floor':
            contacts = floor_c(RF_PTS, (rf_id,), ((-1.20, -0.45), (-0.32, -0.02)), imp=True)
        elif p.mode == 'lf_floor':
            lf_box = ((-1.90, -1.25), (0.02, 0.32)) if ip == 1 else ((-0.40, 0.42), (0.02, 0.32))
            contacts = floor_c(LF_PTS, (lf_id,), lf_box)
        elif p.mode == 'wall':
            contacts = (ContactSpec('contact', 'g1', 'surface', frame_ids=fids(RF_PTS), vel_frame_ids=(rf_id,), plane_point=(arena.x_wall, 0.0, 0.0), plane_normal=tuple(WALL_N), pos_tol=1e-3,
                                    box_xyz=((arena.x_wall - 0.02, arena.x_wall + 0.02), (-0.35, 0.35), (0.90, 1.65)), friction=arena.friction_wall, surface_cone_fn=wall_cone, pos_at_start_only=True),)
        if p.mode == 'flight':
            fl_lb = 0.015 if n <= 6 else 0.018
            clearances += [clr(cf, fl_lb, 'nodes', slice(1, n) if n <= 6 else slice(2, n - 1), False)] + ([clr(cf, fl_lb, 'mid', slice(1, n - 1))] if n > 2 else [])
        elif ip == 1:
            clearances += [clr(cf, 0.012, 'nodes', slice(1, n), False), clr(cf, 0.012, 'mid', slice(1, n - 1))]
        elif ip == 2:
            clearances += [clr(cf, 0.014, 'nodes', slice(1, n + 1), False), clr(cf, 0.014, 'mid', slice(1, n))]
        else:
            clearances += [clr(cf, 0.016 if p.mode in ('rf_floor', 'lf_floor') else 0.018, 'both'), clr(cf, 0.010, 'interior')]
        phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clearances), tuple(goals_by_ip.get(ip, ())), q_nom_override={'g1': q_nom[ip]}, tuck_bodies={'g1': 1.0} if ip == 7 else {},
                                sym_scale={'g1': 1.0 if ip in (7, 8) else 0.0}, swim_scale={'g1': 1.0 if ip == 7 else 0.0}, posture_scale={'g1': 0.0 if ip == 8 else 1.0}, metadata={'mode': p.mode}))
    return MotionSpec(name='wallflip', bodies=(BodySpec(name='g1', robot=r, q_nom=pb.q_land.copy(), h_ref=0.78),), phases=tuple(phases), cost=DimensionlessCostCfg())


def build(pb: WallFlipProblem):
    return compile_build(pb, build_motion_spec)


def initial_guess(pb: WallFlipProblem) -> list[dict]:
    r, fn, mg, Ts = pb.robot, pb.robot.symbolic(pb.arena), pb.robot.mass * G, [0.22, 0.26, 0.24, 0.11, 0.25, 0.22, 0.24, 0.74, 0.68]
    def _st(qa, qb, n, T, v0=None, v1=None, pts=FOOT_PTS):
        t = np.linspace(0.0, T, n + 1); Q = np.column_stack([interp_q(r.tree, qa, qb, 3 * sk ** 2 - 2 * sk ** 3) for sk in t / T])
        for k in range(1, n + 1): Q[3:7, k] = align_quat_hemi(Q[3:7, k], Q[3:7, k - 1])
        V, A = fd_vel_acc(r.tree, Q, t, v0=v0, v1=v1); L = np.zeros((3 * len(pts), n + 1)); L[2::3, :] = mg / len(pts); return Q, V, A, L
    q0_end = pb.q_start.copy(); q0_end[:3] += [0.10, 0.0, 0.0]; Q0, V0, A0, L0 = _st(pb.q_start, q0_end, pb.phases[0].n, Ts[0], v0=0.0)
    Q1, V1, A1, L1 = _st(Q0[:, -1], pb.q_rf_in, pb.phases[1].n, Ts[1], pts=LF_PTS)
    Q2, V2, A2, L2 = _st(pb.q_rf_in, pb.q_rf_out, pb.phases[2].n, Ts[2], pts=RF_PTS)
    Q3, V3, A3 = ballistic_flight_guess(r, fn['com'], Q2[:, -1], pb.q_lf_in, pb.phases[3].n, Ts[3], 0.14, 0.18)
    Q4, V4, A4, L4 = _st(pb.q_lf_in, pb.q_lf_out, pb.phases[4].n, Ts[4], pts=LF_PTS)
    Q5, V5, A5 = ballistic_flight_guess(r, fn['com'], Q4[:, -1], pb.q_wall, pb.phases[5].n, Ts[5], 0.14, -0.30)
    t6 = np.linspace(0.0, Ts[6], pb.phases[6].n + 1); Q6 = np.zeros((r.nq, pb.phases[6].n + 1))
    q_wk_end = pb.q_wall.copy(); q_wk_end[:3] += [-0.14, 0.0, 0.14]; q_wk_end[3:7] = align_quat_hemi(ry_quat(-0.78), pb.q_wall[3:7])
    set_joints(r, q_wk_end, [('right_knee_joint', 0.35), ('right_hip_pitch_joint', -0.45), ('left_hip_pitch_joint', -1.45), ('left_knee_joint', 1.85)], clip_margin=0.03)
    for k, sk in enumerate(t6 / Ts[6]): Q6[:, k] = (1 - sk) * pb.q_wall + sk * q_wk_end; Q6[3:7, k] = align_quat_hemi(ry_quat(-0.30 - 0.48 * sk), Q6[3:7, k - 1] if k > 0 else pb.q_wall[3:7])
    V6, A6 = fd_vel_acc(r.tree, Q6, t6); L6 = np.zeros((9, pb.phases[6].n + 1)); L6[0::3, :], L6[2::3, :] = -1.6 * mg / 3, 1.0 * mg / 3
    q_td = pb.q_crouch.copy(); q_td[3:7] = align_quat_hemi(ry_quat(-2 * np.pi), ry_quat(-1.8 * np.pi))
    Q7, V7, A7 = ballistic_flight_guess(r, fn['com'], Q6[:, -1], q_td, pb.phases[7].n, Ts[7], -0.78, -2 * np.pi, q_tuck=pb.q_tuck_j, amp=0.90)
    q_lnd = pb.q_land.copy(); q_lnd[3:7] = align_quat_hemi(ry_quat(-2 * np.pi), Q7[3:7, -1]); Q8, V8, A8, L8 = _st(q_td, q_lnd, pb.phases[8].n, Ts[8], v1=0.0)
    pi_rf, pi_lf, pi_w, pi_fl = np.zeros(9), np.zeros(9), np.zeros(9), np.zeros(18)
    pi_rf[2::3], pi_lf[2::3], pi_w[0::3], pi_w[2::3], pi_fl[2::3] = 0.1 * mg / 3, 0.2 * mg / 3, -0.3 * mg / 3, 0.15 * mg / 3, 0.35 * mg / 6
    return [dict(Q=Q0, V=V0, A=A0, L=L0, T=Ts[0]), dict(Q=Q1, V=V1, A=A1, L=L1, T=Ts[1]), dict(Q=Q2, V=V2, A=A2, L=L2, T=Ts[2], P_imp=pi_rf),
            dict(Q=Q3, V=V3, A=A3, L=np.zeros((0, pb.phases[3].n + 1)), T=Ts[3]), dict(Q=Q4, V=V4, A=A4, L=L4, T=Ts[4], P_imp=pi_lf), dict(Q=Q5, V=V5, A=A5, L=np.zeros((0, pb.phases[5].n + 1)), T=Ts[5]),
            dict(Q=Q6, V=V6, A=A6, L=L6, T=Ts[6], P_imp=pi_w), dict(Q=Q7, V=V7, A=A7, L=np.zeros((0, pb.phases[7].n + 1)), T=Ts[7]), dict(Q=Q8, V=V8, A=A8, L=L8, T=Ts[8], P_imp=pi_fl)]


def solve(pb: WallFlipProblem, guess=None, max_iter=1200, tol=1e-6, verbose=True, ipopt=None):
    return solve_unified(pb, build_motion_spec, initial_guess, cmap='contact', guess=guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt)


def audit_trajectory(pb: WallFlipProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena); mg = r.mass * G
    inv_map = {'floor': fn['inv_floor'], 'rf_floor': fn['inv_rf'], 'lf_floor': fn['inv_lf'], 'wall': fn['inv_wall'], 'flight': fn['inv_flight']}
    f_ch = {'floor': 'F_floor', 'rf_floor': 'F_rf', 'lf_floor': 'F_lf', 'wall': 'F_wall'}
    clr_map = {'floor': fn['clear_floor'], 'rf_floor': fn['clear_rf'], 'lf_floor': fn['clear_lf'], 'wall': fn['clear_wall'], 'flight': fn['clear_flight']}
    def _cv(i, m, tr):
        if m in ('floor', 'rf_floor', 'lf_floor'): return pyramid_cone_viol(tr[f_ch[m]][i], arena.friction_floor, 6 if m == 'floor' else 3) / mg
        if m == 'wall':
            fw = tr['F_wall'][i].reshape(3, 3)
            return float(np.max(np.maximum(fw[:, 0], np.hypot(fw[:, 1], fw[:, 2]) - arena.friction_wall * np.maximum(-fw[:, 0], 0.0)))) / mg
        return 0.0
    def _rob_g(mm, ra, m):
        if m == 'floor': return {gi for gi in ra if 'ankle_roll' not in mm.body(mm.geom_bodyid[gi]).name}
        if m in ('rf_floor', 'wall'): return {gi for gi in ra if 'right_ankle_roll' not in mm.body(mm.geom_bodyid[gi]).name}
        if m == 'lf_floor': return {gi for gi in ra if 'left_ankle_roll' not in mm.body(mm.geom_bodyid[gi]).name}
        return ra
    def _extra(tr, _ser, _s):
        t, Q, V, Fw, modes = tr['t'], tr['Q'], tr['V'], tr['F_wall'], tr['modes']
        bf_m, w_m = np.array([str(n) == 'wall_backflip' for n in tr['phase_names']]), np.array([str(m) == 'wall' for m in modes])
        run_m = np.array([str(n) in ('step1_RF', 'stride2_air', 'step2_LF') for n in tr['phase_names']])
        lsp, rsp = r.iq[r.names.index('left_shoulder_pitch_joint')], r.iq[r.names.index('right_shoulder_pitch_joint')]
        pwf = float(np.max(-np.sum(Fw[w_m, 0::3], axis=1))) if np.any(w_m) else 0.0
        return dict(approach_steps=2, approach_arm_swing_deg=float(np.max(np.abs(np.degrees(Q[run_m, lsp] - Q[run_m, rsp])))) if np.any(run_m) else 0.0,
                    apex_pelvis_z_m=float(np.max(Q[:, 2])), wall_plant_rf_z_m=float(np.mean([np.array(fn['rf_kin'](Q[i], V[i])[0])[2] for i in np.where(w_m)[0]])) if np.any(w_m) else 0.0,
                    peak_wall_normal_force_n=pwf, backflip_pitch_deg=float(abs(np.sum(V[:-1, 4][bf_m[:-1]] * np.diff(t)[bf_m[:-1]])) * 180.0 / np.pi))
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: inv_map[m], force_for_mode=lambda m, tr, idx: None if m == 'flight' else tr[f_ch[m]][idx],
        env_body_names=('kick_wall',), env_geom_filter=lambda mm, gi: mm.body(mm.geom_bodyid[gi]).name == 'kick_wall' or (mm.geom(gi).name or '') == 'floor',
        rob_geoms_for_mode=_rob_g, cone_viol_fn=_cv, env_clear_fn=clr_map, selfcol_fn=fn['selfcol'], extra_summary_fn=_extra,
    )


def run_extension(out_dir=None, max_iter=None, fps=30, render_only=False, verbose=True):
    f_key = {'floor': 'F_floor', 'rf_floor': 'F_rf', 'lf_floor': 'F_lf', 'wall': 'F_wall'}
    return run_single_body_task(
        'wallflip', make_problem(), solve, audit_trajectory, {'F_floor': 18, 'F_lf': 9, 'F_rf': 9, 'F_wall': 9},
        lambda o, gi, m, v: o[f_key[m]].__setitem__(gi, v) if m in f_key else None, out_dir=out_dir or DEFAULT_OUT_DIR, max_iter=max_iter,
        cams={'iso': 'studio_iso', 'profile': 'studio_profile'}, poster_t_fn=(6, 0.35),
        strip_t_fn=[(0, 0.0), (2, 0.5), (3, 0.0), (4, 0.5), (5, 0.5), (6, 0.0), (6, 0.70), (7, 0.25), (7, 0.52), (8, 0.0), (8, 0.38), 'end'],
        strip_labels=['1. Run Start', '2. Step 1 (RF)', '3. Arm Swing', '4. Step 2 (LF)', '5. Bound to Wall', '6. RF Wall Plant', '7. Wall Kick-Off', '8. Whip Up', '9. Inverted Apex', '10. Touchdown', '11. Absorb Land', '12. Stand Clean'],
        save_keys=['t', 'Q', 'V', 'A', 'F_floor', 'F_lf', 'F_rf', 'F_wall', 'modes', 'phase_names', 'phase_idx', 'phase_edges'], fps=fps, hold_end_s=0.55, render_only=render_only, verbose=verbose)


if __name__ == '__main__':
    run_extension()
