"""Unitree G1 PUBG-Style Parkour Running & Multi-Height Wall Vaulting (`python -m anytask vault`).

One continuous, athletic 3-wall parkour course (3 C1-ballistically-chained segments, wall heights
0.58 / 0.88 / 1.36 m proportioned to Unitree G1's 1.27 m stature, 2.60 m wall spacing with
3 natural alternating running footfalls per gap):
  1. Low Wall (0.58 m, waist-high): Smooth sprint (RF -> LF) -> one-hand speed vault (LH on top,
     hips high, torso upright, legs sweep over) -> flowing running landing (LF).
  2. Medium Wall (0.88 m, chest-high): Natural running strides (LF -> RF -> LF) -> upright
     two-hand + RF step-vault over the wall -> upright feet-first drop into running landing (RF).
  3. High Wall (1.36 m, taller than G1's 1.27 m head): Natural running strides (RF -> LF -> RF)
     right to the wall base -> reach up from low pelvis (<= 1.04 m) to grab top ledge (LH+RH) +
     LF plants on front vertical wall face to climb UP -> upright two-hand mantle pull-up ->
     plant RF ON TOP of the 1.36 m wall to step/climb over -> upright feet-first drop finish.
"""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from anytask import (
    ApparatusRobot, Box, FOOT_PTS, G, HAND_NAMES, INF, Plane, Scene, air_arc_guess,
    align_quat_hemi, audit_single_body_250hz, default_out_dir, fd_vel_acc, finalize_studio_scene,
    init_studio_scene, interp_q, jac_wrench, multi_cone_3d,
    pyramid_cone_viol, run_standard_task, ry_quat, sample_multiphase_250hz, selfcol_ik_term,
    set_joints, solve_pose_ik, xml_camera, xml_geom, xml_lights, xml_materials,
)
from anyto.unified import BodySpec, BodyVelGoal, BoxGoal, ContactSpec, DimensionlessCostCfg, JointBox, MotionSpec, PhaseSpec, PostureHint, QuatCone, RotEntry, StateFix, compile_motion, solve_motion
from anytask.tasks._g1 import G1TaskRobot
from anytask.apparatus import clr, compile_build, edge_times, from_unified_sol, to_unified_guess

LF_PTS, RF_PTS = ('LF_ul', 'LF_ur', 'LF_hl'), ('RF_ul', 'RF_ur', 'RF_hl')
WF_N, WF_T1, WF_T2 = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
DEFAULT_OUT_DIR = default_out_dir('vault')


@dataclass(frozen=True)
class VaultArena:
    w1: tuple[float, float, float] = (1.50, 0.14, 0.58); w2: tuple[float, float, float] = (4.10, 0.16, 0.88); w3: tuple[float, float, float] = (6.70, 0.18, 1.36)
    wall_half_y: float = 1.25; friction_floor: float = 0.92; friction_wall: float = 0.95

    def box(self, idx: int): xc, hx, h = (self.w1, self.w2, self.w3)[idx]; return np.array([xc, 0.0, 0.5 * h]), np.array([hx, self.wall_half_y, 0.5 * h])
    def scene(self) -> Scene:
        tags = ('wall_low', 'wall_med', 'wall_high')
        return Scene([Plane('floor')] + [Box(tags[i], tuple(self.box(i)[0]), tuple(self.box(i)[1]), material='concrete', friction=self.friction_wall) for i in range(3)])
    def sx_clear(self, p: ca.SX, rad: float, *, floor: bool = True, skip_w: int = -1, ks_beta: float = 350.0):
        tags = ('wall_low', 'wall_med', 'wall_high')
        excl = ([] if floor else ['floor']) + ([tags[skip_w]] if 0 <= skip_w < 3 else [])
        return self.scene().sx_min_clearance(p, rad, exclude=excl, beta=ks_beta)
    def np_clear(self, p: np.ndarray, rad: float, *, floor: bool = True, skip_w: int = -1) -> float:
        tags = ('wall_low', 'wall_med', 'wall_high')
        excl = ([] if floor else ['floor']) + ([tags[skip_w]] if 0 <= skip_w < 3 else [])
        return self.scene().np_min_clearance(p, rad, exclude=excl)

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction_floor, add_floor=True, strip_body_lights=True)
        xml_materials(asset, [('course_mat', '0.16 0.36 0.64 1.0', 0.10, 0.12), ('concrete', '0.78 0.80 0.84 1.0', 0.12, 0.15),
                              ('trim_low', '0.14 0.72 0.82 1.0', 0.22, 0.26), ('trim_med', '0.94 0.66 0.14 1.0', 0.22, 0.26),
                              ('trim_high', '0.86 0.24 0.20 1.0', 0.22, 0.26), ('grip_dark', '0.18 0.21 0.26 1.0', 0.18, 0.22)])
        xml_lights(wb, [('1.2 -7.2 8.2', '0.18 0.60 -0.78', '0.78 0.78 0.78', True, {'directional': 'true', 'specular': '0.24 0.24 0.24'}),
                        ('6.8 6.0 7.2', '-0.30 -0.50 -0.81', '0.40 0.42 0.46', False, {'directional': 'true', 'specular': '0.10 0.10 0.10'})])
        xml_geom(wb, 'runway_mat', 'box', pos=[3.90, 0.0, -0.006], size=[4.70, 1.35, 0.007], material='course_mat')
        wbody = ET.SubElement(wb, 'body', {'name': 'vault_walls', 'pos': '0 0 0'})
        self.scene().emit_xml(wbody)
        for idx, (tag, mat) in enumerate((('low', 'trim_low'), ('med', 'trim_med'), ('high', 'trim_high'))):
            c, h = self.box(idx); xc, hx, hz = (self.w1, self.w2, self.w3)[idx]
            xml_geom(wbody, f'trim_{tag}', 'box', pos=[xc, 0.0, hz - 0.025], size=[hx + 0.003, h[1] + 0.003, 0.026], material=mat)
        xml_geom(wbody, 'high_kick_pad', 'box', pos=[self.w3[0] - self.w3[1] - 0.001, 0.0, 0.58], size=[0.002, 0.55, 0.26], material='grip_dark')
        xml_camera(wb, 'studio_iso', '3.90 -8.40 2.45', '1 0 0 0 0.18 0.984', 47); xml_camera(wb, 'studio_profile', '3.90 -8.60 1.42', '1 0 0 0 0.04 0.999', 47)
        return finalize_studio_scene(root, out_xml)


class VaultRobot(G1TaskRobot):
    def __init__(self, config_path=None):
        super().__init__(config_path or 'g1', gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
        self.palm_frames = self.add_palm_frames('vault_palm')
        self.non_wrist_body = [(f, rad, lk) for f, rad, lk in self.body_spheres if 'wrist' not in lk]

    def standing_pose(self, x: float) -> np.ndarray: return self.g1_stand_pose(x, sh_p=-0.24, sh_r=0.18, elb=0.62)
    def crouch_pose(self, x: float, pitch: float = 0.18) -> np.ndarray: return self.g1_crouch_pose(x, pitch=pitch, sh_p=-0.50, sh_r=0.22)

    def run_start_pose(self, x: float = 0.0) -> np.ndarray:
        q = self.tree.neutral(); q[:3], q[3:7] = [x, 0.0, 0.74], ry_quat(0.12)
        set_joints(self, q, [('left_hip_pitch_joint', -0.40), ('left_knee_joint', 0.60), ('left_ankle_pitch_joint', -0.30),
                             ('right_hip_pitch_joint', -0.18), ('right_knee_joint', 0.40), ('right_ankle_pitch_joint', -0.24),
                             ('left_shoulder_pitch_joint', 0.30), ('right_shoulder_pitch_joint', -0.40),
                             ('left_shoulder_roll_joint', 0.15), ('right_shoulder_roll_joint', -0.15),
                             ('left_elbow_joint', 1.05), ('right_elbow_joint', 1.10)], clip_margin=0.03)
        return self.place_soles_on(q, np.array([x, 0.0, 0.0]))

    def run_step_pose(self, stance: str, phase: str, x: float) -> np.ndarray:
        q = self.tree.neutral(); q[:3], q[3:7] = [x, 0.0, 0.74], ry_quat(0.14 if phase == 'plant' else 0.12)
        st, sw = ('right', 'left') if stance == 'RF' else ('left', 'right')
        if phase == 'plant':
            cfg = [(f'{st}_hip_pitch_joint', -0.46), (f'{st}_knee_joint', 0.56), (f'{st}_ankle_pitch_joint', -0.22),
                   (f'{sw}_hip_pitch_joint', 0.14), (f'{sw}_knee_joint', 0.82), (f'{sw}_ankle_pitch_joint', 0.10),
                   (f'{sw}_shoulder_pitch_joint', -0.50), (f'{st}_shoulder_pitch_joint', 0.42),
                   ('left_shoulder_roll_joint', 0.15), ('right_shoulder_roll_joint', -0.15),
                   ('left_elbow_joint', 1.08), ('right_elbow_joint', 1.08)]
        else:
            cfg = [(f'{st}_hip_pitch_joint', 0.14), (f'{st}_knee_joint', 0.24), (f'{st}_ankle_pitch_joint', 0.18),
                   (f'{sw}_hip_pitch_joint', -0.76), (f'{sw}_knee_joint', 1.02), (f'{sw}_ankle_pitch_joint', -0.12),
                   (f'{sw}_shoulder_pitch_joint', 0.42), (f'{st}_shoulder_pitch_joint', -0.54),
                   ('left_shoulder_roll_joint', 0.15), ('right_shoulder_roll_joint', -0.15),
                   ('left_elbow_joint', 1.04), ('right_elbow_joint', 1.04)]
        set_joints(self, q, cfg, clip_margin=0.03)
        return self.place_foot_on(q, RF_PTS if stance == 'RF' else LF_PTS, np.array([x, -0.11 if stance == 'RF' else 0.11, 0.0]))

    def _ik(self, arena, q0, p_ref, R_ref, tgts_palm, tgts_foot, clear_feet=(), lift_z=None):
        clr_sph = list(self.non_wrist_body) + [(f, r, 'hand') for h in HAND_NAMES if h not in tgts_palm for f, r in self.hand_mesh_spheres[h]] + [(f, r, lk) for fl in clear_feet for f, r, lk in self.foot_spheres if fl in lk]
        sc_pen = selfcol_ik_term(self)
        def res(q, z):
            op = self.tree.frame_placements(q)[3]
            parts = [140.0 * (op[self.palm_frames[h]] - pt) for h, pt in tgts_palm.items()] + [130.0 * (op[self.foot_frames[nm]] - pt) for nm, pt in tgts_foot.items()]
            parts.append(75.0 * np.array([max(0.0, 0.040 - arena.np_clear(op[f], rad)) for f, rad, _ in clr_sph]))
            if lift_z is not None: parts.append(60.0 * np.array([max(0.0, lift_z - q[2])]))
            return np.concatenate(parts + [90.0 * sc_pen(op), 2.0 * z[:3], 2.5 * z[3:6], 0.35 * (z[6:] - q0[self.iq])])
        return solve_pose_ik(self, q0, res, p_ref=p_ref, R_ref=R_ref, pos_box=([-0.32, -0.25, -0.25], [0.32, 0.25, 0.32]), rot_box=([-0.65, -0.65, -0.65], [0.65, 0.65, 0.65]), q_margin=0.02, max_nfev=280, align_quat=True)

    def _seed_ik(self, arena, pos, R_des, joints, tgts_p, tgts_f, clear_feet=(), lift_z=None):
        q0 = self.tree.neutral(); q0[:3], q0[3:7] = pos, R_des.as_quat(); set_joints(self, q0, joints, clip_margin=0.03)
        return self._ik(arena, q0, q0[:3], R_des, tgts_p, tgts_f, clear_feet=clear_feet, lift_z=lift_z)

    def low_vault_pose(self, a):
        xc, _, hz = a.w1
        return self._seed_ik(a, [xc, -0.18, hz + 0.44], Rot.from_euler('y', 0.32) * Rot.from_euler('x', -0.32),
                             [('left_shoulder_pitch_joint', -0.48), ('left_shoulder_roll_joint', 0.24), ('left_elbow_joint', 0.40),
                              ('right_shoulder_pitch_joint', -0.88), ('right_shoulder_roll_joint', -0.50), ('right_elbow_joint', 0.72),
                              ('left_hip_pitch_joint', -1.25), ('right_hip_pitch_joint', -1.35), ('left_knee_joint', 1.85), ('right_knee_joint', 1.85),
                              ('left_hip_roll_joint', 0.18), ('right_hip_roll_joint', -0.30)],
                             {'LH': np.array([xc, 0.16, hz])}, {}, clear_feet=('left', 'right'), lift_z=hz + 0.36)

    def med_step_pose(self, a):
        xc, _, hz = a.w2
        return self._seed_ik(a, [xc - 0.04, 0.0, hz + 0.46], Rot.from_euler('y', 0.28),
                             [('left_shoulder_pitch_joint', -0.40), ('right_shoulder_pitch_joint', -0.40),
                              ('left_shoulder_roll_joint', 0.26), ('right_shoulder_roll_joint', -0.26),
                              ('left_elbow_joint', 0.55), ('right_elbow_joint', 0.55),
                              ('right_hip_pitch_joint', -1.25), ('right_knee_joint', 1.55), ('right_ankle_pitch_joint', -0.30),
                              ('left_hip_pitch_joint', -0.75), ('left_knee_joint', 1.40)],
                             {'LH': np.array([xc + 0.04, 0.24, hz]), 'RH': np.array([xc + 0.04, -0.24, hz])},
                             {'RF_ul': np.array([xc + 0.05, -0.06, hz]), 'RF_ur': np.array([xc + 0.05, -0.14, hz]), 'RF_hl': np.array([xc - 0.08, -0.10, hz])},
                             clear_feet=('left',))

    def high_grab_pose(self, a):
        xc, hx, hz = a.w3; xf = xc - hx
        return self._seed_ik(a, [xf - 0.30, 0.0, 0.86], Rot.from_euler('y', 0.12),
                             [('left_shoulder_pitch_joint', -2.55), ('right_shoulder_pitch_joint', -2.55),
                              ('left_shoulder_roll_joint', 0.15), ('right_shoulder_roll_joint', -0.15),
                              ('left_elbow_joint', 0.20), ('right_elbow_joint', 0.20),
                              ('left_hip_pitch_joint', -1.05), ('left_knee_joint', 1.45), ('left_ankle_pitch_joint', -0.20),
                              ('right_hip_pitch_joint', -0.20), ('right_knee_joint', 0.45)],
                             {'LH': np.array([xf + 0.06, 0.20, hz]), 'RH': np.array([xf + 0.06, -0.20, hz])},
                             {'LF_ul': np.array([xf, 0.14, 0.52]), 'LF_ur': np.array([xf, 0.06, 0.52]), 'LF_hl': np.array([xf, 0.10, 0.38])},
                             clear_feet=('right',))

    def high_pull_pose(self, a):
        xc, hx, hz = a.w3; xf = xc - hx
        return self._seed_ik(a, [xf - 0.22, 0.0, 1.24], Rot.from_euler('y', 0.24),
                             [('left_shoulder_pitch_joint', -0.80), ('right_shoulder_pitch_joint', -0.80),
                              ('left_shoulder_roll_joint', 0.28), ('right_shoulder_roll_joint', -0.28),
                              ('left_elbow_joint', 1.20), ('right_elbow_joint', 1.20),
                              ('left_hip_pitch_joint', -0.45), ('left_knee_joint', 0.85), ('left_ankle_pitch_joint', -0.15),
                              ('right_hip_pitch_joint', -1.25), ('right_knee_joint', 1.75)],
                             {'LH': np.array([xf + 0.06, 0.22, hz]), 'RH': np.array([xf + 0.06, -0.22, hz])},
                             {'LF_ul': np.array([xf, 0.14, 0.64]), 'LF_ur': np.array([xf, 0.06, 0.64]), 'LF_hl': np.array([xf, 0.10, 0.50])},
                             clear_feet=('right',))

    def high_top_step_pose(self, a):
        xc, _, hz = a.w3
        return self._seed_ik(a, [xc - 0.04, 0.0, hz + 0.46], Rot.from_euler('y', 0.28),
                             [('left_shoulder_pitch_joint', -0.40), ('right_shoulder_pitch_joint', -0.40),
                              ('left_shoulder_roll_joint', 0.26), ('right_shoulder_roll_joint', -0.26),
                              ('left_elbow_joint', 0.55), ('right_elbow_joint', 0.55),
                              ('right_hip_pitch_joint', -1.25), ('right_knee_joint', 1.55), ('right_ankle_pitch_joint', -0.30),
                              ('left_hip_pitch_joint', -0.75), ('left_knee_joint', 1.40)],
                             {'LH': np.array([xc + 0.04, 0.24, hz]), 'RH': np.array([xc + 0.04, -0.24, hz])},
                             {'RF_ul': np.array([xc + 0.05, -0.06, hz]), 'RF_ur': np.array([xc + 0.05, -0.14, hz]), 'RF_hl': np.array([xc - 0.08, -0.10, hz])},
                             clear_feet=('left',))

    def symbolic(self, arena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        t = self.tree; dv = ca.SX.sym('dv', t.nv); z0 = ca.SX.zeros(t.nv); M_dv = t.sx_rnea(q, z0, dv) - t.sx_rnea(q, z0, z0)
        f_fl, f_sf, f_lh, f_h2, f_hrf, f_hlf = ca.SX.sym('f_fl', 18), ca.SX.sym('f_sf', 9), ca.SX.sym('f_lh', 3), ca.SX.sym('f_h2', 6), ca.SX.sym('f_hrf', 15), ca.SX.sym('f_hlf', 15)
        p_fl, p_sf, p_lh, p_hrf, p_hlf = ca.SX.sym('p_fl', 18), ca.SX.sym('p_sf', 9), ca.SX.sym('p_lh', 3), ca.SX.sym('p_hrf', 15), ca.SX.sym('p_hlf', 15)
        jLH, jRH = jac(self.palm_frames['LH'])[:3, :], jac(self.palm_frames['RH'])[:3, :]
        lf_id, rf_id = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
        bh = self.hand_body_spheres(); bh_nolh = self.hand_body_spheres(exclude_hands=('LH',), exclude_wrist=True)
        lf_sph, rf_sph = self.foot_side_spheres()
        out = {**base, 'inv_flight': base['inv_dyn_flight'],
               'inv_floor': ca.Function('inv_floor', [q, v, a, f_fl], [rnea - jac_wrench(jac, self.foot_frames, FOOT_PTS, f_fl)]),
               'inv_lf_floor': ca.Function('inv_lf', [q, v, a, f_sf], [rnea - jac_wrench(jac, self.foot_frames, LF_PTS, f_sf)]),
               'inv_rf_floor': ca.Function('inv_rf', [q, v, a, f_sf], [rnea - jac_wrench(jac, self.foot_frames, RF_PTS, f_sf)]),
               'inv_lh': ca.Function('inv_lh', [q, v, a, f_lh], [rnea - jLH.T @ f_lh]),
               'inv_h2': ca.Function('inv_h2', [q, v, a, f_h2], [rnea - jLH.T @ f_h2[:3] - jRH.T @ f_h2[3:6]]),
               'inv_hrf': ca.Function('inv_hrf', [q, v, a, f_hrf], [rnea - jLH.T @ f_hrf[:3] - jRH.T @ f_hrf[3:6] - jac_wrench(jac, self.foot_frames, RF_PTS, f_hrf[6:15])]),
               'inv_hlf': ca.Function('inv_hlf', [q, v, a, f_hlf], [rnea - jLH.T @ f_hlf[:3] - jRH.T @ f_hlf[3:6] - jac_wrench(jac, self.foot_frames, LF_PTS, f_hlf[6:15])]),
               'imp_floor': ca.Function('imp_floor', [q, dv, p_fl], [M_dv - jac_wrench(jac, self.foot_frames, FOOT_PTS, p_fl)]),
               'imp_lf_floor': ca.Function('imp_lf', [q, dv, p_sf], [M_dv - jac_wrench(jac, self.foot_frames, LF_PTS, p_sf)]),
               'imp_rf_floor': ca.Function('imp_rf', [q, dv, p_sf], [M_dv - jac_wrench(jac, self.foot_frames, RF_PTS, p_sf)]),
               'imp_lh': ca.Function('imp_lh', [q, dv, p_lh], [M_dv - jLH.T @ p_lh]),
               'imp_hrf': ca.Function('imp_hrf', [q, dv, p_hrf], [M_dv - jLH.T @ p_hrf[:3] - jRH.T @ p_hrf[3:6] - jac_wrench(jac, self.foot_frames, RF_PTS, p_hrf[6:15])]),
               'imp_hlf': ca.Function('imp_hlf', [q, dv, p_hlf], [M_dv - jLH.T @ p_hlf[:3] - jRH.T @ p_hlf[3:6] - jac_wrench(jac, self.foot_frames, LF_PTS, p_hlf[6:15])]),
               'foot_kin': ca.Function('foot_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in FOOT_PTS]), ca.vertcat(jac(lf_id) @ v, jac(rf_id) @ v)]),
               'lf_kin': ca.Function('lf_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in LF_PTS]), jac(lf_id) @ v]),
               'rf_kin': ca.Function('rf_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in RF_PTS]), jac(rf_id) @ v]),
               'lh_kin': ca.Function('lh_kin', [q, v], [oMf_p[self.palm_frames['LH']], jLH @ v]),
               'h2_kin': ca.Function('h2_kin', [q, v], [ca.vertcat(oMf_p[self.palm_frames['LH']], oMf_p[self.palm_frames['RH']]), ca.vertcat(jLH @ v, jRH @ v)]),
               'hrf_kin': ca.Function('hrf_kin', [q, v], [ca.vertcat(oMf_p[self.palm_frames['LH']], oMf_p[self.palm_frames['RH']], *[oMf_p[self.foot_frames[nm]] for nm in RF_PTS]), ca.vertcat(jLH @ v, jRH @ v, jac(rf_id) @ v)]),
               'hlf_kin': ca.Function('hlf_kin', [q, v], [ca.vertcat(oMf_p[self.palm_frames['LH']], oMf_p[self.palm_frames['RH']], *[oMf_p[self.foot_frames[nm]] for nm in LF_PTS]), ca.vertcat(jLH @ v, jRH @ v, jac(lf_id) @ v)]),
               'clear_flight': self.clear_fn('cf', q, oMf_p, bh + list(self.foot_spheres), arena.sx_clear),
               'clear_vault_air': self.clear_fn('cfv', q, oMf_p, self.non_wrist_body + list(self.foot_spheres), arena.sx_clear),
               'clear_floor': ca.Function('cfl', [q], [ca.vertcat(*[arena.sx_clear(oMf_p[f], rad) for f, rad, _ in bh], *[arena.sx_clear(oMf_p[f], rad, floor=False) for f, rad, _ in self.foot_spheres])]),
               'clear_rf': ca.Function('crf', [q], [ca.vertcat(*[arena.sx_clear(oMf_p[f], rad) for f, rad, _ in bh + lf_sph], *[arena.sx_clear(oMf_p[f], rad, floor=False) for f, rad, _ in rf_sph])]),
               'clear_lf': ca.Function('clf', [q], [ca.vertcat(*[arena.sx_clear(oMf_p[f], rad) for f, rad, _ in bh + rf_sph], *[arena.sx_clear(oMf_p[f], rad, floor=False) for f, rad, _ in lf_sph])]),
               'clear_lh_w1': self.clear_fn('clh1', q, oMf_p, bh_nolh + list(self.foot_spheres), arena.sx_clear),
               'clear_hrf': self.clear_fn('chrf', q, oMf_p, self.non_wrist_body + lf_sph, arena.sx_clear),
               'clear_hlf_w3': self.clear_fn('chlf3', q, oMf_p, self.non_wrist_body + rf_sph, arena.sx_clear),
               'clear_h2_w3': self.clear_fn('ch23', q, oMf_p, self.non_wrist_body + list(self.foot_spheres), arena.sx_clear),
               'clear_body': self.clear_fn('cb', q, oMf_p, self.non_wrist_body, arena.sx_clear)}
        self._sym_cache[arena] = out; return out


@dataclass
class Phase:
    name: str; mode: str; n: int; T: tuple[float, float]; seg: int = 0
    xbnd: tuple[float, float] | None = None; vx: tuple[float, float] | None = None; vz: tuple[float, float] | None = None
@dataclass
class VaultProblem:
    robot: VaultRobot; arena: VaultArena; phases: list[Phase]
    q_start: np.ndarray; q_low: np.ndarray; q_med: np.ndarray
    q_high_g: np.ndarray; q_high_p: np.ndarray; q_high_s: np.ndarray; q_land: np.ndarray


def make_problem() -> VaultProblem:
    r, a = VaultRobot('g1'), VaultArena()
    phases = [
        # Seg 0 (9 phases): Natural sprint (RF -> LF) -> Low 0.58 m 1-hand speed vault -> running landing (LF)
        Phase('run_start', 'floor', 4, (0.16, 0.34), 0, vx=(1.1, 2.5), vz=(0.30, 1.00)),
        Phase('r1_air1', 'flight', 4, (0.06, 0.18), 0),
        Phase('r1_step_RF', 'rf_floor', 4, (0.15, 0.28), 0, xbnd=(0.35, 0.85), vx=(1.3, 2.8), vz=(0.35, 1.15)),
        Phase('r1_air2', 'flight', 4, (0.06, 0.18), 0),
        Phase('r1_step_LF', 'lf_floor', 4, (0.15, 0.28), 0, xbnd=(0.80, 1.18), vx=(1.2, 2.9), vz=(0.85, 2.50)),
        Phase('air_to_low', 'flight', 4, (0.06, 0.22), 0),
        Phase('low_hand_vault', 'lh_w1', 6, (0.16, 0.34), 0),
        Phase('low_fly_over', 'flight', 5, (0.14, 0.32), 0),
        Phase('land_low_LF', 'lf_floor', 5, (0.16, 0.30), 0, xbnd=(1.94, 2.42), vx=(1.4, 2.4), vz=(0.65, 1.25)),
        # Seg 1 (8 phases): 2 flowing strides (RF -> LF) -> Med 0.88 m upright 2-hand+RF step-vault -> running landing (RF)
        Phase('r2_air1', 'flight', 4, (0.06, 0.22), 1),
        Phase('r2_step_RF', 'rf_floor', 5, (0.15, 0.30), 1, xbnd=(2.42, 3.05), vx=(1.3, 2.7), vz=(0.45, 1.25)),
        Phase('r2_air2', 'flight', 4, (0.06, 0.22), 1),
        Phase('r2_step_LF', 'lf_floor', 5, (0.15, 0.30), 1, xbnd=(3.08, 3.62), vx=(1.1, 2.8), vz=(0.95, 2.90)),
        Phase('air_to_med', 'flight', 5, (0.08, 0.26), 1),
        Phase('med_step_vault', 'hrf_w2', 6, (0.20, 0.46), 1),
        Phase('med_fly_over', 'flight', 5, (0.16, 0.38), 1),
        Phase('land_med_RF', 'rf_floor', 5, (0.16, 0.30), 1, xbnd=(4.48, 5.02), vx=(1.4, 2.4), vz=(0.65, 1.25)),
        # Seg 2 (10 phases): 2 flowing strides (LF -> RF) -> High 1.36 m low grab + LF wall climb -> upright mantle -> RF top step-over -> finish
        Phase('r3_air1', 'flight', 4, (0.06, 0.22), 2),
        Phase('r3_step_LF', 'lf_floor', 5, (0.15, 0.30), 2, xbnd=(5.00, 5.65), vx=(1.3, 2.7), vz=(0.45, 1.25)),
        Phase('r3_air2', 'flight', 4, (0.06, 0.22), 2),
        Phase('r3_step_RF', 'rf_floor', 5, (0.15, 0.30), 2, xbnd=(5.65, 6.18), vx=(0.4, 2.1), vz=(0.55, 2.10)),
        Phase('air_to_high', 'flight', 4, (0.07, 0.22), 2),
        Phase('high_wall_climb', 'hlf_w3', 7, (0.26, 0.58), 2),
        Phase('high_pull_up', 'h2_w3', 7, (0.20, 0.50), 2),
        Phase('high_top_step', 'hrf_w3', 7, (0.22, 0.50), 2),
        Phase('high_drop_air', 'flight', 5, (0.22, 0.52), 2),
        Phase('final_land', 'floor', 6, (0.32, 0.66), 2, xbnd=(7.30, 8.05)),
    ]
    return VaultProblem(r, a, phases, r.run_start_pose(0.0), r.low_vault_pose(a), r.med_step_pose(a),
                        r.high_grab_pose(a), r.high_pull_pose(a), r.high_top_step_pose(a), r.standing_pose(7.65))


def _edge_hook_cone(f: ca.SX, mu: float) -> ca.SX:
    fx_pos = 0.5 * (f[0] + ca.sqrt(f[0] ** 2 + 1e-4))
    return ca.vertcat(f[2], f[0] + mu * f[2], mu * (f[2] + fx_pos) - f[1], mu * (f[2] + fx_pos) + f[1])


def _build_segment_spec(pb: VaultProblem, phases: list[Phase], q_start: np.ndarray, v_start: np.ndarray, *, stop_end: bool = False, name: str = 'vault_seg0') -> MotionSpec:
    r, arena = pb.robot, pb.arena; fn = r.symbolic(arena); fw, ff = arena.friction_wall, arena.friction_floor
    foot_fids, lf_fids, rf_fids = (tuple(r.foot_frames[nm] for nm in pts) for pts in (FOOT_PTS, LF_PTS, RF_PTS))
    lh_fid, rh_fid = r.palm_frames['LH'], r.palm_frames['RH']; lf_id, rf_id = r.tree.get_frame_id('left_ankle_roll_link'), r.tree.get_frame_id('right_ankle_roll_link')
    clr_map = {'floor': fn['clear_floor'], 'lf_floor': fn['clear_lf'], 'rf_floor': fn['clear_rf'], 'lh_w1': fn['clear_lh_w1'], 'hrf_w2': fn['clear_hrf'], 'hrf_w3': fn['clear_hrf'],
               'hlf_w3': fn['clear_hlf_w3'], 'h2_w3': fn['clear_h2_w3'], 'flight': fn['clear_flight']}
    hook_cone = lambda _q, f: ca.vertcat(_edge_hook_cone(f[:3], fw), _edge_hook_cone(f[3:6], fw))
    wf_cone = lambda _q, f: multi_cone_3d(f, WF_N, WF_T1, WF_T2, fw)
    q_id, q_run, cb = ry_quat(0.0), ry_quat(0.18), fn['clear_body']
    q_rf_pl_full, q_rf_pu_full, q_lf_pl_full, q_lf_pu_full = (r.run_step_pose(sd, k, 0.0) for sd in ('RF', 'LF') for k in ('plant', 'push'))
    q_run_mid_full = q_rf_pl_full.copy(); q_run_mid_full[r.iq] = 0.5 * (q_rf_pl_full[r.iq] + q_lf_pl_full[r.iq]); q_rf_pu, q_lf_pu = q_rf_pu_full[r.iq], q_lf_pu_full[r.iq]
    j = lambda *nms: tuple(int(r.iq[r.names.index(nm + '_joint')]) for nm in nms)
    i_sp, (i_lsr,), (i_rsr,), i_el, i_hp, i_kn, (i_wy, i_wr, i_wp) = j('left_shoulder_pitch', 'right_shoulder_pitch'), j('left_shoulder_roll'), j('right_shoulder_roll'), j('left_elbow', 'right_elbow'), j('left_hip_pitch', 'right_hip_pitch'), j('left_knee', 'right_knee'), j('waist_yaw', 'waist_roll', 'waist_pitch')
    q_nom_by_mode = {'lh_w1': pb.q_low, 'hrf_w2': pb.q_med, 'hrf_w3': pb.q_high_s, 'h2_w3': pb.q_high_s, 'rf_floor': q_rf_pl_full, 'lf_floor': q_lf_pl_full, 'hlf_w3': pb.q_high_g}
    surf = lambda nm, fids, z, box, **kw: ContactSpec(nm, 'g1', 'surface', frame_ids=fids, z_plane=z, pos_tol=1e-3, box_xy=box, pos_at_start_only=True, **kw)
    hook_hands = lambda xf, hz: surf('hands', (lh_fid, rh_fid), hz, ((xf + 0.02, xf + 0.16), (-0.45, 0.45)), friction=fw, surface_cone_fn=hook_cone)
    run_box = ((i_sp, -0.88, 0.68), (i_lsr, 0.10, 0.38), (i_rsr, -0.38, -0.10), (i_el, 0.70, 1.42), (i_hp, -0.95, 0.45), (i_kn, 0.16, 2.15), (i_wy, -0.20, 0.20), (i_wr, -0.14, 0.14), (i_wp, -0.02, 0.42), (2, 0.66, INF))
    spec_phases: list[PhaseSpec] = []
    for ip, p in enumerate(phases):
        n, m, is_last = p.n, p.mode, ip == len(phases) - 1
        is_run_air = p.name.startswith(('r1_air', 'r2_air', 'r3_air'))
        contacts, clearances = (), ([clr(fn['selfcol'], 0.002, 'both')] if fn['selfcol'] is not None else [])
        goals = [StateFix('g1', q=q_start, v=v_start, at='start')] if ip == 0 else []
        if is_run_air or p.name.startswith(('run_start', 'r1_step', 'r2_step', 'r3_step', 'land_low', 'land_med')):
            k0, k1 = (2 if p.name.startswith(('land_low', 'land_med')) else 1), (n - 1 if p.name in ('r1_step_LF', 'r2_step_LF', 'r3_step_RF') else n)
            if k0 <= k1:
                sl = slice(k0, k1 + 1)
                goals += [BoxGoal('g1', ix, lo, hi, at=sl) for ix, lo, hi in run_box] + [RotEntry('g1', 2, 2, 0.90, INF, at=sl), QuatCone('g1', q_run, 0.990, at=sl)]
            goals += [BoxGoal('g1', i_sp, -1.32 if p.name == 'r3_step_RF' else -1.12, 0.68, at=kk) for kk in range(n + 1) if not ((ip == 0 and kk == 0) or (k0 <= kk <= k1))]
        elif p.name in ('air_to_med', 'high_drop_air', 'final_land'):
            goals.append(BoxGoal('g1', i_sp, *((-1.25, 0.65) if p.name == 'final_land' else (-1.55, 0.68)), at=slice(1, n + 1)))
        if m == 'floor':
            contacts = (surf('foot', foot_fids, 0.0, ((p.xbnd[0], p.xbnd[1]), (-0.40, 0.40)) if (is_last and p.xbnd is not None) else None, vel_frame_ids=(lf_id, rf_id), friction=ff),)
            clearances.append(clr(clr_map['floor'], 0.016, 'both'))
        elif m in ('rf_floor', 'lf_floor'):
            is_rf = m == 'rf_floor'
            contacts = (surf('foot', rf_fids if is_rf else lf_fids, 0.0, ((p.xbnd[0], p.xbnd[1]), (-0.28, -0.02) if is_rf else (0.02, 0.28)), vel_frame_ids=(rf_id if is_rf else lf_id,), friction=ff),)
            clearances.append(clr(clr_map[m], 0.014, 'both')); goals.append(PostureHint('g1', q_rf_pu if is_rf else q_lf_pu, slice(n // 2, n + 1)))
        elif m == 'lh_w1':
            xc, hx, hz = arena.w1
            contacts = (surf('lh', (lh_fid,), hz, ((xc - hx + 0.02, xc + hx - 0.02), (-0.25, 0.45)), friction=fw),)
            clearances += [clr(clr_map['lh_w1'], 0.018, 'both'), clr(clr_map['lh_w1'], 0.014, 'interior')]
            goals += [RotEntry('g1', 2, 2, 0.66, INF, at=slice(1, n + 1)), BoxGoal('g1', 2, hz + 0.38, INF, at='mid'), BoxGoal('g1', 0, xc - 0.14, xc + 0.30, at='mid')]
        elif m in ('hrf_w2', 'hrf_w3'):
            xc, hx, hz = arena.w2 if m == 'hrf_w2' else arena.w3
            contacts = (surf('hands', (lh_fid, rh_fid), hz, ((xc - hx + 0.02, xc + hx - 0.02), (-0.45, 0.45)), friction=fw),
                        surf('rf', rf_fids, hz, ((xc - hx + 0.01, xc + hx - 0.01), (-0.45, 0.45)), vel_frame_ids=(rf_id,), friction=fw))
            clearances += [clr(clr_map[m], 0.016, 'both'), clr(cb, 0.014, 'interior')]
            goals += [RotEntry('g1', 2, 2, 0.50, INF, at=slice(1, n + 1))] + ([BoxGoal('g1', 2, hz + 0.22, INF, at='end'), BoxGoal('g1', 0, xc - 0.24, xc + 0.28, at='end')] if m == 'hrf_w3' else [])
        elif m == 'hlf_w3':
            xc, hx, hz = arena.w3; xf = xc - hx
            contacts = (hook_hands(xf, hz), ContactSpec('lf', 'g1', 'surface', frame_ids=lf_fids, vel_frame_ids=(lf_id,), plane_point=(xf, 0.0, 0.0), plane_normal=tuple(WF_N), pos_tol=1e-3,
                                                        box_xyz=((xf - 0.02, xf + 0.02), (-0.35, 0.45), (0.32, 0.88)), friction=fw, surface_cone_fn=wf_cone, pos_at_start_only=True))
            clearances += [clr(clr_map['hlf_w3'], 0.016, 'both'), clr(cb, 0.014, 'interior')]
            goals += [RotEntry('g1', 2, 2, 0.72, INF, at='all'), BoxGoal('g1', 2, 0.76, 1.04, at='start'), BoxGoal('g1', 0, xf - 0.55, xf - 0.18, at='start'), BoxGoal('g1', 2, 1.14, INF, at='end'),
                      PostureHint('g1', pb.q_high_p[r.iq], slice(n // 2, n + 1))]
        elif m == 'h2_w3':
            xc, hx, hz = arena.w3
            contacts = (hook_hands(xc - hx, hz),)
            clearances += [clr(clr_map['h2_w3'], 0.012, 'nodes', slice(2, n), False), clr(clr_map['h2_w3'], 0.012, 'mid', slice(2, n - 1)), clr(cb, 0.016, 'both'), clr(cb, 0.014, 'interior')]
            goals.append(RotEntry('g1', 2, 2, 0.48, INF, at=slice(1, n + 1)))
        else:
            cfn, fl_lb = (fn['clear_flight'], 0.012) if is_run_air else (fn['clear_vault_air'], 0.014 if n <= 4 else 0.016)
            clearances += [clr(cfn, fl_lb, 'nodes', slice(n // 2, n // 2 + 1) if is_run_air else slice(1, n), False), clr(cb, 0.016, 'both')] + ([clr(cfn, fl_lb, 'mid', slice(1, n - 1))] if n > 2 else [])
            if p.name in ('low_fly_over', 'med_fly_over', 'high_drop_air'):
                clearances += [clr(fn['clear_flight'], 0.012, 'nodes', slice(2, n), False), clr(fn['clear_flight'], 0.010, 'mid', slice(2, n - 1))]
            if not is_run_air:
                clearances.append(clr(cb, 0.014, 'interior'))
                goals.append(RotEntry('g1', 2, 2, 0.56 if p.name in ('low_fly_over', 'med_fly_over', 'high_drop_air') else 0.52, INF, at=slice(1, n)))
        if p.vx is not None and p.vz is not None:
            goals += [BoxGoal('g1', 0, *p.vx, at='end', is_vel=True), BoxGoal('g1', 2, *p.vz, at='end', is_vel=True)]
        if is_last and stop_end:
            zl = float(pb.q_land[2])
            goals += [BoxGoal('g1', 2, 0.42, zl - 0.10, at=slice(2, 4)), StateFix('g1', v=np.zeros(r.nv), at='end'), BoxGoal('g1', 0, p.xbnd[0], p.xbnd[1], at='end'), BoxGoal('g1', 1, -0.25, 0.25, at='end'), BoxGoal('g1', 2, zl - 0.05, zl + 0.05, at='end'),
                      QuatCone('g1', q_id, 0.985, at='end'), JointBox('g1', pb.q_land[r.iq], tol=0.22, at='end')]
        elif is_last:
            goals += [BoxGoal('g1', 1, -0.10, 0.10, at='end'), BoxGoal('g1', 2, 0.70, 0.84, at='end'), QuatCone('g1', q_run, 0.98, at='end'), JointBox('g1', q_lf_pu if m == 'lf_floor' else q_rf_pu, tol=0.35, at='end'),
                      BodyVelGoal('g1', 1, -0.12, 0.12, at='end'), BoxGoal('g1', (3, 4, 5), -0.50, 0.50, at='end', is_vel=True), BoxGoal('g1', tuple(int(i) for i in r.iv), -3.5, 3.5, at='end', is_vel=True)]
        spec_phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clearances), tuple(goals), q_nom_override={'g1': q_run_mid_full if is_run_air else q_nom_by_mode.get(m, pb.q_land)},
                                     sym_scale={'g1': 1.0 if m in ('floor', 'h2_w3') else 0.0}, swim_scale={'g1': 1.0 if (m == 'flight' and not is_run_air) else 0.0}, metadata={'mode': m}))
    return MotionSpec(name=name, bodies=(BodySpec(name='g1', robot=r, q_nom=pb.q_land.copy(), h_ref=0.76),), phases=tuple(spec_phases), cost=DimensionlessCostCfg())


def build_motion_spec(pb: VaultProblem) -> MotionSpec:
    """Segment-0 (sprint + low-wall vault) MotionSpec; `solve` chains all three segments."""
    return _build_segment_spec(pb, [p for p in pb.phases if p.seg == 0], pb.q_start, np.zeros(pb.robot.nv), stop_end=False, name='vault_seg0')


def build(pb: VaultProblem):
    return compile_build(pb, build_motion_spec)


def initial_guess(pb: VaultProblem) -> list[dict]:
    return _seg_guess(pb, 0, pb.q_start, np.zeros(pb.robot.nv))


def _seg_guess(pb: VaultProblem, seg: int, q_start: np.ndarray, v_start: np.ndarray) -> list[dict]:
    r, mg, ps = pb.robot, pb.robot.mass * G, [p for p in pb.phases if p.seg == seg]
    def _fl(qa, qb, x, n, T, v0=None, v1=None):
        t = np.linspace(0.0, T, n + 1); Q = np.column_stack([r.place_soles_on(interp_q(r.tree, qa, qb, sk), np.array([x, 0, 0])) for sk in t / T])
        V, A = fd_vel_acc(r.tree, Q, t, v0=v0, v1=v1); L = np.zeros((18, n + 1)); L[2::3, :] = mg / 6; P = np.zeros(18); P[2::3] = 0.22 * mg / 6; return Q, V, A, L, P
    def _st(stance, x, n, T):
        qa, qb = r.run_step_pose(stance, 'plant', x), r.run_step_pose(stance, 'push', x)
        t = np.linspace(0.0, T, n + 1); Q = np.column_stack([interp_q(r.tree, qa, qb, sk) for sk in t / T])
        for k in range(1, n + 1): Q[3:7, k] = align_quat_hemi(Q[3:7, k], Q[3:7, k - 1])
        V, A = fd_vel_acc(r.tree, Q, t); L = np.zeros((9, n + 1)); L[2::3, :] = 1.2 * mg / 3; P = np.zeros(9); P[2::3] = 0.22 * mg / 3; return Q, V, A, L, P
    def _hd(qa, qb, nf, n, T, zl=1.1):
        t = np.linspace(0.0, T, n + 1); Q = np.column_stack([interp_q(r.tree, qa, qb, sk) for sk in t / T])
        for k in range(1, n + 1): Q[3:7, k] = align_quat_hemi(Q[3:7, k], Q[3:7, k - 1])
        V, A = fd_vel_acc(r.tree, Q, t); L = np.zeros((nf, n + 1)); L[2::3, :] = zl * mg / (nf // 3); P = np.zeros(nf); P[2::3] = 0.18 * mg / (nf // 3); return Q, V, A, L, P
    if seg == 0:
        Q0, V0, A0, L0, _ = _fl(q_start, r.run_step_pose('LF', 'push', 0.0), 0.0, ps[0].n, 0.22, v0=0.0)
        Q2, V2, A2, L2, P2 = _st('RF', 0.52, ps[2].n, 0.19); Q1, V1, A1 = air_arc_guess(r, Q0[:, -1], Q2[:, 0], ps[1].n, 0.10, g_scale=0.85, z_bump=0.02)
        Q4, V4, A4, L4, P4 = _st('LF', 0.98, ps[4].n, 0.19); Q3, V3, A3 = air_arc_guess(r, Q2[:, -1], Q4[:, 0], ps[3].n, 0.10, g_scale=0.85, z_bump=0.02)
        Q5, V5, A5 = air_arc_guess(r, Q4[:, -1], pb.q_low, ps[5].n, 0.13, g_scale=0.85, z_bump=0.10); Q6, V6, A6, L6, P6 = _hd(pb.q_low, pb.q_low, 3, ps[6].n, 0.22, 0.85)
        Q8, V8, A8, L8, P8 = _st('LF', 2.12, ps[8].n, 0.22); Q7, V7, A7 = air_arc_guess(r, Q6[:, -1], Q8[:, 0], ps[7].n, 0.20, g_scale=0.85, z_bump=0.12)
        return [dict(Q=Q0, V=V0, A=A0, L=L0, T=0.22), dict(Q=Q1, V=V1, A=A1, L=np.zeros((0, ps[1].n + 1)), T=0.10),
                dict(Q=Q2, V=V2, A=A2, L=L2, P_imp=P2, T=0.19), dict(Q=Q3, V=V3, A=A3, L=np.zeros((0, ps[3].n + 1)), T=0.10),
                dict(Q=Q4, V=V4, A=A4, L=L4, P_imp=P4, T=0.19), dict(Q=Q5, V=V5, A=A5, L=np.zeros((0, ps[5].n + 1)), T=0.13),
                dict(Q=Q6, V=V6, A=A6, L=L6, P_imp=P6, T=0.22), dict(Q=Q7, V=V7, A=A7, L=np.zeros((0, ps[7].n + 1)), T=0.20),
                dict(Q=Q8, V=V8, A=A8, L=L8, P_imp=P8, T=0.22)]
    if seg == 1:
        x1 = float(np.clip(q_start[0] + 0.45, 2.45, 2.95))
        Q1, V1, A1, L1, P1 = _st('RF', x1, ps[1].n, 0.19); Q0, V0, A0 = air_arc_guess(r, q_start, Q1[:, 0], ps[0].n, 0.13, g_scale=0.85, z_bump=0.02, v0=v_start)
        Q3, V3, A3, L3, P3 = _st('LF', 3.32, ps[3].n, 0.19); Q2, V2, A2 = air_arc_guess(r, Q1[:, -1], Q3[:, 0], ps[2].n, 0.11, g_scale=0.85, z_bump=0.02)
        Q4, V4, A4 = air_arc_guess(r, Q3[:, -1], pb.q_med, ps[4].n, 0.16, g_scale=0.85, z_bump=0.20); Q5, V5, A5, L5, P5 = _hd(pb.q_med, pb.q_med, 15, ps[5].n, 0.28, 1.15)
        Q7, V7, A7, L7, P7 = _st('RF', 4.74, ps[7].n, 0.22); Q6, V6, A6 = air_arc_guess(r, Q5[:, -1], Q7[:, 0], ps[6].n, 0.22, g_scale=0.85, z_bump=0.22)
        return [dict(Q=Q0, V=V0, A=A0, L=np.zeros((0, ps[0].n + 1)), T=0.13), dict(Q=Q1, V=V1, A=A1, L=L1, P_imp=P1, T=0.19),
                dict(Q=Q2, V=V2, A=A2, L=np.zeros((0, ps[2].n + 1)), T=0.11), dict(Q=Q3, V=V3, A=A3, L=L3, P_imp=P3, T=0.19),
                dict(Q=Q4, V=V4, A=A4, L=np.zeros((0, ps[4].n + 1)), T=0.16), dict(Q=Q5, V=V5, A=A5, L=L5, P_imp=P5, T=0.28),
                dict(Q=Q6, V=V6, A=A6, L=np.zeros((0, ps[6].n + 1)), T=0.22), dict(Q=Q7, V=V7, A=A7, L=L7, P_imp=P7, T=0.22)]
    x1 = float(np.clip(q_start[0] + 0.45, 5.05, 5.55))
    Q1, V1, A1, L1, P1 = _st('LF', x1, ps[1].n, 0.19); Q0, V0, A0 = air_arc_guess(r, q_start, Q1[:, 0], ps[0].n, 0.13, g_scale=0.85, z_bump=0.02, v0=v_start)
    Q3, V3, A3, L3, P3 = _st('RF', 5.90, ps[3].n, 0.19); Q2, V2, A2 = air_arc_guess(r, Q1[:, -1], Q3[:, 0], ps[2].n, 0.11, g_scale=0.85, z_bump=0.02)
    Q4, V4, A4 = air_arc_guess(r, Q3[:, -1], pb.q_high_g, ps[4].n, 0.13, g_scale=0.85, z_bump=0.10)
    Q5, V5, A5, L5, P5 = _hd(pb.q_high_g, pb.q_high_p, 15, ps[5].n, 0.36, 1.10); L5[0:6:3, :], L5[6:15:3, :] = 0.22 * mg, -0.22 * mg / 3.0
    Q6, V6, A6, L6, _ = _hd(pb.q_high_p, pb.q_high_s, 6, ps[6].n, 0.30, 1.15)
    for k, sk in enumerate(np.linspace(0.0, 1.0, ps[6].n + 1)): Q6[0, k] -= 0.16 * 4 * sk * (1 - sk); Q6[2, k] += 0.18 * 4 * sk * (1 - sk)
    V6, A6 = fd_vel_acc(r.tree, Q6, np.linspace(0.0, 0.30, ps[6].n + 1))
    Q7, V7, A7, L7, _ = _hd(pb.q_high_s, pb.q_high_s, 15, ps[7].n, 0.30, 1.10)
    qc = r.crouch_pose(7.65, 0.15); Q8, V8, A8 = air_arc_guess(r, Q7[:, -1], qc, ps[8].n, 0.30, g_scale=0.85, z_bump=0.28)
    Q9, V9, A9, L9, P9 = _fl(qc, pb.q_land, 7.65, ps[9].n, 0.46, v1=0.0)
    return [dict(Q=Q0, V=V0, A=A0, L=np.zeros((0, ps[0].n + 1)), T=0.13), dict(Q=Q1, V=V1, A=A1, L=L1, P_imp=P1, T=0.19),
            dict(Q=Q2, V=V2, A=A2, L=np.zeros((0, ps[2].n + 1)), T=0.11), dict(Q=Q3, V=V3, A=A3, L=L3, P_imp=P3, T=0.19),
            dict(Q=Q4, V=V4, A=A4, L=np.zeros((0, ps[4].n + 1)), T=0.13), dict(Q=Q5, V=V5, A=A5, L=L5, P_imp=P5, T=0.36),
            dict(Q=Q6, V=V6, A=A6, L=L6, T=0.30), dict(Q=Q7, V=V7, A=A7, L=L7, T=0.30),
            dict(Q=Q8, V=V8, A=A8, L=np.zeros((0, ps[8].n + 1)), T=0.30), dict(Q=Q9, V=V9, A=A9, L=L9, P_imp=P9, T=0.46)]


_HANDS_FOOT = lambda ft: [('hands', slice(0, 6)), (ft, slice(6, 15))]
CMAP = {'floor': 'foot', 'lf_floor': 'foot', 'rf_floor': 'foot', 'lh_w1': 'lh', 'h2_w3': 'hands', 'hrf_w2': _HANDS_FOOT('rf'), 'hrf_w3': _HANDS_FOOT('rf'), 'hlf_w3': _HANDS_FOOT('lf')}
UNPACK = {**CMAP, 'hrf_w2': ['hands', 'rf'], 'hrf_w3': ['hands', 'rf'], 'hlf_w3': ['hands', 'lf']}


def solve(pb: VaultProblem, max_iter=2000, tol=1e-6, verbose=True, ipopt=None, two_stage: bool = True):
    sol_all, metas, q_cur, v_cur = [], [], pb.q_start.copy(), np.zeros(pb.robot.nv)
    for seg, stop_end in ((0, False), (1, False), (2, True)):
        seg_ps = [Phase(p.name, p.mode, p.n, p.T, p.seg, (float(q_cur[0] + 0.18), min(float(q_cur[0] + 0.85), p.xbnd[1])) if (seg > 0 and i == 1) else p.xbnd, p.vx, p.vz)
                  for i, p in enumerate(p for p in pb.phases if p.seg == seg)]
        g_raw = _seg_guess(pb, seg, q_cur, v_cur); g_raw[0]['Q'][:, 0], g_raw[0]['V'][:, 0] = q_cur, v_cur
        s_u, m_i = solve_motion(compile_motion(_build_segment_spec(pb, seg_ps, q_cur, v_cur, stop_end=stop_end, name=f'vault_seg{seg}')), to_unified_guess(seg_ps, g_raw, 'g1', cmap=CMAP),
                                max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt, two_stage=two_stage)
        s_i = from_unified_sol(s_u, cmap=UNPACK); sol_all.extend(s_i); metas.append(m_i); q_cur, v_cur = s_i[-1]['Q'][:, -1].copy(), s_i[-1]['V'][:, -1].copy()
    tel = lambda k: sum(m['telemetry'][k] for m in metas)
    ok = all(m['ok'] for m in metas)
    status = ('Solve_Succeeded' if all(m.get('status') == 'Solve_Succeeded' for m in metas)
              else ('Solved_To_Acceptable_Level' if ok else 'Failed'))
    return sol_all, dict(ok=ok, status=status, **{k: sum(m[k] for m in metas) for k in ('iters', 'wall_s', 'setup_s', 'objective')},
                         phase_durations={it['name']: it['T'] for it in sol_all},
                         telemetry=dict(n_bodies=1, **{k: tel(k) for k in ('n_phases', 'n_contacts', 'n_clearances', 'n_goals', 'n_custom_constraints', 'nx')}, segments=[m['telemetry'] for m in metas]))


def audit_trajectory(pb: VaultProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena); mg = r.mass * G
    inv_map = {'floor': fn['inv_floor'], 'lf_floor': fn['inv_lf_floor'], 'rf_floor': fn['inv_rf_floor'],
               'lh_w1': fn['inv_lh'], 'hrf_w2': fn['inv_hrf'], 'hrf_w3': fn['inv_hrf'],
               'hlf_w3': fn['inv_hlf'], 'h2_w3': fn['inv_h2'], 'flight': fn['inv_flight']}
    clr_map = {'floor': fn['clear_floor'], 'lf_floor': fn['clear_lf'], 'rf_floor': fn['clear_rf'],
               'lh_w1': fn['clear_lh_w1'], 'hrf_w2': fn['clear_hrf'], 'hrf_w3': fn['clear_hrf'],
               'hlf_w3': fn['clear_hlf_w3'], 'h2_w3': fn['clear_body'], 'flight': fn['clear_flight']}
    def _force(m, tr, idx):
        if m == 'flight': return None
        if m == 'lf_floor': return tr['F_floor'][idx, :9]
        if m == 'rf_floor': return tr['F_floor'][idx, 9:]
        return tr['F_floor' if m == 'floor' else ('F_lh' if m == 'lh_w1' else ('F_h2' if m == 'h2_w3' else 'F_wall'))][idx]
    def _cv(i, m, tr):
        if m == 'floor': return pyramid_cone_viol(tr['F_floor'][i], arena.friction_floor, 6) / mg
        if m == 'lf_floor': return pyramid_cone_viol(tr['F_floor'][i, :9], arena.friction_floor, 3) / mg
        if m == 'rf_floor': return pyramid_cone_viol(tr['F_floor'][i, 9:], arena.friction_floor, 3) / mg
        if m == 'lh_w1': return pyramid_cone_viol(tr['F_lh'][i], arena.friction_wall, 1) / mg
        if m in ('hrf_w2', 'hrf_w3'): return pyramid_cone_viol(tr['F_wall'][i], arena.friction_wall, 5) / mg
        if m == 'hlf_w3':
            fw = tr['F_wall'][i, 6:15].reshape(3, 3); fn_ = fw @ WF_N
            return float(np.max(np.maximum(-fn_, np.linalg.norm(fw - fn_[:, None] * WF_N[None, :], axis=1) - arena.friction_wall * np.maximum(fn_, 0.0)))) / mg
        if m == 'h2_w3': return max(0.0, -float(tr['F_h2'][i, 2]), -float(tr['F_h2'][i, 5])) / mg
        return 0.0
    lsh_idx = r.iq[r.names.index('left_shoulder_pitch_joint')]
    def _extra(tr, _ser, _s):
        Q, V, modes = tr['Q'], tr['V'], np.asarray([str(m) for m in tr['modes']])
        lm, rm, cm = (modes == 'lh_w1'), np.isin(modes, ['lf_floor', 'rf_floor']), (modes == 'hlf_w3')
        high_climb_dz = float(Q[cm, 2][-1] - Q[cm, 2][0]) if np.any(cm) else 0.0
        high_grab_z = float(Q[cm, 2][0]) if np.any(cm) else 0.0
        min_r22 = float(np.min([Rot.from_quat(q[3:7]).as_matrix()[2, 2] for q in Q]))
        return dict(n_walls=3, n_run_strides=8, avg_run_speed_m_s=float(np.mean(V[rm, 0])) if np.any(rm) else 0.0,
                    run_arm_swing_deg=float(np.degrees(np.ptp(Q[rm, lsh_idx]))) if np.any(rm) else 0.0,
                    wall_heights_m=[arena.w1[2], arena.w2[2], arena.w3[2]],
                    low_vault_peak_pelvis_z_m=float(np.max(Q[lm, 2])) if np.any(lm) else 0.0,
                    high_grab_pelvis_z_m=high_grab_z, high_climb_gain_z_m=high_climb_dz, min_upright_r22=min_r22,
                    peak_pelvis_z_m=float(np.max(Q[:, 2])), travel_x_m=float(Q[-1, 0] - Q[0, 0]))
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: inv_map[m], force_for_mode=_force, env_body_names=('vault_walls',),
        env_geom_filter=lambda mm, gi: mm.body(mm.geom_bodyid[gi]).name == 'vault_walls' or (mm.geom(gi).name or '') == 'floor',
        cone_viol_fn=_cv, env_clear_fn=clr_map, selfcol_fn=fn['selfcol'], extra_summary_fn=_extra,
    )


def run_extension(out_dir=None, max_iter=None, fps=30, render_only=False, verbose=True):
    pb = make_problem(); od = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    def _solve():
        sol, meta = solve(pb, max_iter=max_iter or 2000, verbose=verbose, ipopt={'ipopt.output_file': str(od / 'ipopt.log'), 'ipopt.file_print_level': 5})
        def _af(out, gi, mode, val):
            if mode == 'lf_floor': out['F_floor'][gi, :9] = val
            elif mode == 'rf_floor': out['F_floor'][gi, 9:] = val
            else: out['F_floor' if mode == 'floor' else ('F_lh' if mode == 'lh_w1' else ('F_h2' if mode == 'h2_w3' else 'F_wall'))][gi] = val
        return sample_multiphase_250hz(pb.robot, sol, force_channels={'F_floor': 18, 'F_lh': 3, 'F_h2': 6, 'F_wall': 15}, assign_force_fn=_af), meta
    return run_standard_task(
        tag='vault', out_dir=od, pb=pb, solve_fn=_solve, audit_fn=audit_trajectory, cams={'iso': 'studio_iso', 'profile': 'studio_profile'},
        poster_t_fn=(6, 0.5), strip_t_fn=lambda tr: edge_times(tr, [(2, .5), (6, .5), (7, .5), (10, .5), (14, .5), (15, .5), (18, .5)]) + [tr['phase_edges'][22] + 0.04] + edge_times(tr, [(22, .5), (23, .5), (24, .5), 'end']),
        strip_labels=['1. Sprint to Low', '2. Low: 1-Hand Vault', '3. Low: Clear Wall', '4. Strides to Med', '5. Med: Step-Vault', '6. Med: Upright Drop',
                      '7. Strides to High', '8. High: Low Grab', '9. High: Wall Climb', '10. High: Mantle Up', '11. High: Step Over', '12. Course Finish'],
        save_keys=['t', 'Q', 'V', 'A', 'F_floor', 'F_lh', 'F_h2', 'F_wall', 'modes', 'phase_names', 'phase_idx', 'phase_edges'], fps=fps, hold_start_s=0.30, hold_end_s=0.55, render_only=render_only, verbose=verbose,
    )


if __name__ == '__main__':
    run_extension()
