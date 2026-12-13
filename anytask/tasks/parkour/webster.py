"""Unitree G1 In-Place Sagittal Webster Frontflip into 3-Point Superhero Landing (`python -m anytask webster`)."""
from dataclasses import dataclass
from pathlib import Path
import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from anytask import (
    ApparatusRobot, FOOT_PTS, G, INF, align_quat_hemi, audit_single_body_250hz, ballistic_flight_guess, default_out_dir,
    fd_vel_acc, finalize_studio_scene, init_studio_scene, interp_q, jac_wrench, pyramid_cone_viol, ry_quat,
    selfcol_ik_term, set_joints, solve_pose_ik, xml_camera, xml_geom, xml_lights, xml_materials,
)
from anytask.tasks._g1 import G1TaskRobot
from anytask.apparatus import clr, compile_build, run_single_body_task, solve_unified
from anyto.unified import (
    BodySpec, BoxGoal, ContactSpec, DimensionlessCostCfg, FrameDiffGoal, FrameGoal, JointBox, MotionSpec,
    PhaseSpec, PostureHint, QuatCone, RotEntry, StateFix,
)

LF_PTS, RF_PTS = ('LF_ul', 'LF_ur', 'LF_hl'), ('RF_ul', 'RF_ur', 'RF_hl')
DEFAULT_OUT_DIR = default_out_dir('webster')
WEBSTER_LIMIT_OVERRIDES = {'waist_yaw_joint': {'lower': -0.22, 'upper': 0.22}, 'waist_roll_joint': {'lower': -0.18, 'upper': 0.18}, 'left_hip_yaw_joint': {'lower': -0.22, 'upper': 0.22}, 'right_hip_yaw_joint': {'lower': -0.22, 'upper': 0.22}}


@dataclass(frozen=True)
class WebsterArena:
    friction: float = 0.92; mat_x_min: float = -1.40; mat_x_max: float = 1.80

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction, add_floor=True, strip_body_lights=True)
        xml_materials(asset, [('spring_mat', '0.15 0.36 0.68 1.0', 0.10, 0.14), ('mat_border', '0.22 0.27 0.34 1.0', 0.10, 0.12), ('takeoff_mark', '0.94 0.56 0.12 1.0', 0.18, 0.20), ('mat_line', '0.96 0.97 0.99 1.0', 0.10, 0.10)])
        xml_lights(wb, [('-2.8 -4.8 6.2', '0.38 0.56 -0.74', '0.78 0.78 0.78', True, {'directional': 'true', 'specular': '0.24 0.24 0.24'}), ('3.2 4.5 5.2', '-0.40 -0.48 -0.78', '0.42 0.44 0.48', False, {'directional': 'true', 'specular': '0.10 0.10 0.10'})])
        mx, mhx = 0.5 * (self.mat_x_min + self.mat_x_max), 0.5 * (self.mat_x_max - self.mat_x_min)
        xml_geom(wb, 'mat_outer', 'box', pos=[mx, 0.0, -0.005], size=[mhx + 0.30, 1.45, 0.0055], material='mat_border')
        xml_geom(wb, 'spring_floor', 'box', pos=[mx, 0.0, -0.004], size=[mhx, 1.20, 0.005], material='spring_mat')
        xml_geom(wb, 'center_line', 'box', pos=[mx, 0.0, 0.0012], size=[mhx - 0.15, 0.025, 0.0006], material='mat_line')
        xml_geom(wb, 'takeoff_box', 'box', pos=[0.05, 0.0, 0.0014], size=[0.32, 0.55, 0.0007], material='takeoff_mark')
        xml_camera(wb, 'studio_iso', '-1.95 -3.95 1.65', '0.88 -0.47 0.00 0.06 0.11 0.992', 47); xml_camera(wb, 'studio_profile', '0.10 -4.45 1.35', '1 0 0 0 0 1', 46)
        return finalize_studio_scene(root, out_xml)


class WebsterRobot(G1TaskRobot):
    def __init__(self, config_path=None):
        super().__init__(config_path or 'g1', extra_limit_overrides=WEBSTER_LIMIT_OVERRIDES, gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
        self.rh_fist_frame = self.add_contact_frame('right_hero_fist', self.hand_link_frames['RH'], [0.065, 0.0, -0.015])
        self.r_knee_frame = self.tree.get_frame_id('right_knee_link')
    def compactness_fn(self): return super().compactness_fn(list(self.hand_link_frames.values()) + list(self.foot_frames.values()))
    def place_left_sole_on(self, q, tgt): return self.place_foot_on(q, LF_PTS, tgt)
    def _lf_pose(self, pos, pitch, joints):
        q = self.tree.neutral(); q[:3], q[3:7] = pos, ry_quat(pitch); set_joints(self, q, joints, clip_margin=0.03)
        return self.place_left_sole_on(q, np.array([0.0, 0.11, 0.0]))
    def webster_start_pose(self):
        return self._lf_pose([0.0, 0.0, 0.76], 0.06, [('left_hip_pitch_joint', -0.28), ('left_knee_joint', 0.48), ('left_ankle_pitch_joint', -0.22), ('right_hip_pitch_joint', -0.82), ('right_knee_joint', 1.25), ('right_ankle_pitch_joint', -0.10), ('left_shoulder_pitch_joint', -0.30), ('right_shoulder_pitch_joint', -0.30), ('left_shoulder_roll_joint', 0.18), ('right_shoulder_roll_joint', -0.18), ('left_elbow_joint', 0.65), ('right_elbow_joint', 0.65)])
    def webster_fwd_pose(self):
        return self._lf_pose([0.0, 0.0, 0.72], 0.04, [('left_hip_pitch_joint', -0.75), ('left_knee_joint', 1.05), ('left_ankle_pitch_joint', -0.42), ('right_hip_pitch_joint', -1.25), ('right_knee_joint', 0.35), ('right_ankle_pitch_joint', 0.10), ('left_shoulder_pitch_joint', 0.55), ('right_shoulder_pitch_joint', 0.55), ('left_shoulder_roll_joint', 0.18), ('right_shoulder_roll_joint', -0.18), ('left_elbow_joint', 0.70), ('right_elbow_joint', 0.70)])
    def webster_whip_pose(self):
        return self._lf_pose([0.03, 0.0, 0.80], 0.48, [('left_hip_pitch_joint', -0.22), ('left_knee_joint', 0.16), ('left_ankle_pitch_joint', 0.25), ('right_hip_pitch_joint', 1.12), ('right_knee_joint', 0.25), ('right_ankle_pitch_joint', 0.35), ('left_shoulder_pitch_joint', -1.85), ('right_shoulder_pitch_joint', -1.85), ('left_shoulder_roll_joint', 0.18), ('right_shoulder_roll_joint', -0.18), ('left_elbow_joint', 0.55), ('right_elbow_joint', 0.55)])
    def hero_landing_pose(self, x=0.14):
        q0 = self.tree.neutral(); q0[:3], q0[3:7] = [x - 0.04, 0.02, 0.40], ry_quat(2.0 * np.pi + 0.52)
        set_joints(self, q0, [('left_hip_pitch_joint', -1.85), ('left_knee_joint', 1.75), ('left_ankle_pitch_joint', -0.45), ('left_hip_roll_joint', 0.12), ('right_hip_pitch_joint', -0.25), ('right_knee_joint', 1.85), ('right_ankle_pitch_joint', -0.75), ('right_hip_roll_joint', -0.10), ('waist_pitch_joint', 0.25), ('right_shoulder_pitch_joint', -0.85), ('right_shoulder_roll_joint', -0.18), ('right_elbow_joint', 0.30), ('left_shoulder_pitch_joint', 0.95), ('left_shoulder_roll_joint', 0.38), ('left_elbow_joint', 0.45)], clip_margin=0.03)
        tgts = {'LF_ul': np.array([x + 0.26, 0.19, 0.0]), 'LF_ur': np.array([x + 0.26, 0.13, 0.0]), 'LF_hl': np.array([x + 0.09, 0.16, 0.0]), 'RF_ul': np.array([x - 0.12, -0.11, 0.0]), 'RF_ur': np.array([x - 0.12, -0.17, 0.0]), 'RF_hl': np.array([x - 0.29, -0.14, 0.0])}
        fist_tgt = np.array([x + 0.20, -0.06, 0.024]); body_no_rh = [(f, rad) for f, rad, lk in self.body_spheres if 'right_wrist' not in lk]; sc_pen = selfcol_ik_term(self)
        def res(q, z):
            op = self.tree.frame_placements(q)[3]
            return np.concatenate([130.0 * (op[self.foot_frames[nm]] - pt) for nm, pt in tgts.items()] + [130.0 * (op[self.rh_fist_frame] - fist_tgt), 18.0 * np.array([op[self.r_knee_frame][2] - 0.12]), 95.0 * np.array([max(0.0, 0.022 - (op[f][2] - rad)) for f, rad in body_no_rh]), 95.0 * sc_pen(op), 6.0 * np.array([z[3], z[5]]), 0.5 * (z[6:] - q0[self.iq])])
        qh = solve_pose_ik(self, q0, res, p_ref=q0[:3], R_ref=Rot.from_euler('y', 0.52), pos_box=([-0.22, -0.12, -0.14], [0.22, 0.12, 0.16]), rot_box=([-0.15, -0.35, -0.15], [0.15, 0.35, 0.15]), q_margin=0.02, max_nfev=350)
        qh[3:7] = align_quat_hemi(qh[3:7], ry_quat(2.0 * np.pi)); return qh
    def hero_touchdown_pose(self, q_hero):
        q = q_hero.copy(); q[2] += 0.14
        set_joints(self, q, [('left_hip_pitch_joint', -1.25), ('left_knee_joint', 1.35), ('left_ankle_pitch_joint', -0.45), ('right_hip_pitch_joint', -0.45), ('right_knee_joint', 1.35), ('right_ankle_pitch_joint', -0.60), ('right_shoulder_pitch_joint', -1.10), ('right_elbow_joint', 0.65), ('left_shoulder_pitch_joint', 0.55), ('left_shoulder_roll_joint', 0.32), ('left_elbow_joint', 0.60)], clip_margin=0.03)
        return self.place_soles_on(q, np.array([q_hero[0], 0.0, 0.0]))
    def tuck_joint_target(self): return self.g1_tuck_joints(hip=-2.05, knee=2.30, sh_p=-0.75, sh_r=0.18, elb=1.40, waist_p=0.35)

    def symbolic(self, arena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        t = self.tree; dv = ca.SX.sym('dv', t.nv); z0 = ca.SX.zeros(t.nv); M_dv = t.sx_rnea(q, z0, dv) - t.sx_rnea(q, z0, z0)
        f_lf, f_both, f_hero, p_both = ca.SX.sym('f_lf', 9), ca.SX.sym('f_both', 18), ca.SX.sym('f_hero', 21), ca.SX.sym('p_both', 18)
        j_rh = jac(self.rh_fist_frame)[:3, :]; lf_id, rf_id = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
        bh = self.hand_body_spheres()
        b_norh = [(f, rad, lk) for f, rad, lk in self.body_spheres if 'right_wrist' not in lk] + [(f, rad, 'hand') for f, rad in self.hand_mesh_spheres['LH']]
        _, rf_sph = self.foot_side_spheres(); z_sdf = lambda p, rad: p[2] - float(rad)
        out = {**base, 'inv_flight': base['inv_dyn_flight'],
               'inv_lf': ca.Function('inv_lf', [q, v, a, f_lf], [rnea - jac_wrench(jac, self.foot_frames, LF_PTS, f_lf)]),
               'inv_both': ca.Function('inv_both', [q, v, a, f_both], [rnea - jac_wrench(jac, self.foot_frames, FOOT_PTS, f_both)]),
               'inv_hero': ca.Function('inv_hero', [q, v, a, f_hero], [rnea - jac_wrench(jac, self.foot_frames, FOOT_PTS, f_hero[:18]) - j_rh.T @ f_hero[18:]]),
               'imp_both': ca.Function('imp_both', [q, dv, p_both], [M_dv - jac_wrench(jac, self.foot_frames, FOOT_PTS, p_both)]),
               'lf_kin': ca.Function('lf_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in LF_PTS]), jac(lf_id) @ v]),
               'rf_pos': ca.Function('rf_pos', [q], [oMf_p[self.foot_frames['RF_hl']]]),
               'foot_kin': ca.Function('foot_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in FOOT_PTS]), ca.vertcat(jac(lf_id) @ v, jac(rf_id) @ v)]),
               'rh_kin': ca.Function('rh_kin', [q, v], [oMf_p[self.rh_fist_frame], j_rh @ v]),
               'clear_lf': self.clear_fn('clf', q, oMf_p, bh + rf_sph, z_sdf), 'clear_flight': self.clear_fn('cair', q, oMf_p, bh + list(self.foot_spheres), z_sdf),
               'clear_both': self.clear_fn('cboth', q, oMf_p, bh, z_sdf), 'clear_hero': self.clear_fn('chero', q, oMf_p, b_norh, z_sdf)}
        self._sym_cache[arena] = out; return out


@dataclass
class Phase: name: str; mode: str; n: int; T: tuple[float, float]
@dataclass
class WebsterProblem: robot: WebsterRobot; arena: WebsterArena; phases: list[Phase]; q_start: np.ndarray; q_fwd: np.ndarray; q_whip: np.ndarray; q_td: np.ndarray; q_hero: np.ndarray; q_tuck_j: np.ndarray


def make_problem() -> WebsterProblem:
    r, a = WebsterRobot('g1'), WebsterArena(); q_hero = r.hero_landing_pose(0.14)
    phases = [Phase('single_leg_whip', 'left_foot', 12, (0.48, 0.88)), Phase('webster_frontflip', 'flight', 18, (0.55, 0.85)), Phase('stagger_touchdown', 'both_feet', 8, (0.22, 0.54)), Phase('superhero_plant', 'hero_3pt', 8, (0.26, 0.65))]
    return WebsterProblem(r, a, phases, r.webster_start_pose(), r.webster_fwd_pose(), r.webster_whip_pose(), r.hero_touchdown_pose(q_hero), q_hero, r.tuck_joint_target())


def build_motion_spec(pb: WebsterProblem) -> MotionSpec:
    r, arena, fn, t = pb.robot, pb.arena, pb.robot.symbolic(pb.arena), pb.robot.tree
    foot_fids, lf_fids = tuple(r.foot_frames[nm] for nm in FOOT_PTS), tuple(r.foot_frames[nm] for nm in LF_PTS)
    lf_hl_fid, rf_hl_fid, lf_id, rf_id = r.foot_frames['LF_hl'], r.foot_frames['RF_hl'], t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
    idx_wy, idx_wr = int(r.iq[r.names.index('waist_yaw_joint')]), int(r.iq[r.names.index('waist_roll_joint')])
    feet = lambda **kw: ContactSpec('feet', 'g1', 'surface', frame_ids=foot_fids, vel_frame_ids=(lf_id, rf_id), z_plane=0.0, pos_tol=1e-3, friction=arena.friction, pos_at_start_only=True, **kw)
    q_nom_map = {'left_foot': pb.q_start, 'flight': pb.q_td, 'both_feet': pb.q_td, 'hero_3pt': pb.q_hero}
    phases: list[PhaseSpec] = []
    for ip, p in enumerate(pb.phases):
        n, contacts, fl = p.n, (), p.mode == 'flight'
        clearances = [clr(fn['selfcol'], 0.002, 'both'), clr(fn['selfcol'], 0.002, 'interior')] if fn['selfcol'] is not None else []
        goals = [RotEntry('g1', 1, 0, -0.14, 0.14, at=slice(1, n + 1)), RotEntry('g1', 1, 2, -0.14, 0.14, at=slice(1, n + 1)), BoxGoal('g1', (idx_wy, idx_wr), -0.10, 0.10, at=slice(1, n + 1))] if ip in (0, 1) else []
        if p.mode == 'left_foot':
            contacts = (ContactSpec('lf', 'g1', 'surface', frame_ids=lf_fids, vel_frame_ids=(lf_id,), z_plane=0.0, pos_tol=1e-3, friction=arena.friction, pos_at_start_only=True),)
            clearances += [clr(fn['clear_lf'], 0.022, 'both'), clr(fn['clear_lf'], 0.010, 'interior')]
            goals += [StateFix('g1', q=pb.q_start, v=np.zeros(r.nv), at='start'), FrameDiffGoal('g1', rf_hl_fid, None, 0, 0.28, INF, at=4), FrameGoal('g1', rf_hl_fid, 2, 0.18, INF, at=4),
                      FrameGoal('g1', rf_hl_fid, 2, 0.56, INF, at='end'), FrameDiffGoal('g1', rf_hl_fid, None, 0, -INF, -0.24, at='end'),
                      *(BoxGoal('g1', i, lo, hi, at='end', is_vel=True) for i, lo, hi in ((0, -0.20, 0.50), (1, -0.22, 0.22), (2, 2.40, 3.80), (3, -0.50, 0.50), (4, 3.80, 10.5), (5, -0.50, 0.50))),
                      PostureHint('g1', pb.q_fwd[r.iq], slice(2, 6)), PostureHint('g1', pb.q_whip[r.iq], slice(8, n + 1))]
        elif fl:
            clearances += [clr(fn['clear_flight'], 0.020, 'nodes', slice(2, n - 1), False), clr(fn['clear_flight'], 0.020, 'mid', slice(1, n - 1))]
            goals += [RotEntry('g1', 2, 2, -INF, -0.60, at=9), QuatCone('g1', ry_quat(np.pi), 0.60, at=9), BoxGoal('g1', 2, 1.15, INF, at=9), QuatCone('g1', ry_quat(2.0 * np.pi), 0.86, at='end'),
                      RotEntry('g1', 2, 2, 0.75, INF, at='end'), BoxGoal('g1', 0, -0.25, 0.45, at='end'), PostureHint('g1', pb.q_tuck_j, slice(4, 15))]
        elif p.mode == 'both_feet':
            contacts = (feet(box_xy=((-0.55, 0.75), (-0.45, 0.45))),)
            clearances += [clr(fn['clear_both'], 0.018, 'nodes', slice(1, n), False), clr(fn['clear_hero'], 0.015, 'nodes', slice(n, n + 1), False), clr(fn['clear_hero'], 0.015, 'mid'), clr(fn['clear_hero'], 0.010, 'interior')]
            goals += [FrameDiffGoal('g1', lf_hl_fid, rf_hl_fid, 0, 0.22, 0.55, at='start'), PostureHint('g1', pb.q_hero[r.iq], slice(n // 2, n + 1))]
        else:
            contacts = (feet(), ContactSpec('rh_fist', 'g1', 'surface', frame_ids=(r.rh_fist_frame,), z_plane=0.024, pos_tol=1e-3, box_xy=((-0.25, 0.75), (-0.30, 0.15)), friction=arena.friction, pos_at_start_only=True))
            clearances += [clr(fn['clear_hero'], 0.015, 'both'), clr(fn['clear_hero'], 0.010, 'interior')]
            goals += [StateFix('g1', v=np.zeros(r.nv), at='end'), BoxGoal('g1', 0, -0.25, 0.45, at='end'), BoxGoal('g1', 1, -0.18, 0.18, at='end'), BoxGoal('g1', 2, 0.30, 0.48, at='end'),
                      QuatCone('g1', pb.q_hero[3:7], 0.96, at='end'), JointBox('g1', pb.q_hero[r.iq], tol=0.28, at='end')]
        phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clearances), tuple(goals), q_nom_override={'g1': q_nom_map[p.mode]}, tuck_bodies={'g1': 1.0} if fl else {},
                                sym_scale={'g1': float(fl)}, swim_scale={'g1': float(fl)}, metadata={'mode': p.mode}))
    return MotionSpec(name='webster', bodies=(BodySpec(name='g1', robot=r, q_nom=pb.q_start.copy(), h_ref=0.78),), phases=tuple(phases), cost=DimensionlessCostCfg())


def build(pb: WebsterProblem):
    return compile_build(pb, build_motion_spec)


def initial_guess(pb: WebsterProblem) -> list[dict]:
    r, fn, mg = pb.robot, pb.robot.symbolic(pb.arena), pb.robot.mass * G; p0, p1, p2, p3 = pb.phases; T0, T1, T2, T3 = 0.66, 0.76, 0.36, 0.42
    t0 = np.linspace(0.0, T0, p0.n + 1); Q0 = np.zeros((r.nq, p0.n + 1))
    for k, sk in enumerate(t0 / T0):
        u = sk / 0.36 if sk <= 0.36 else (sk - 0.36) / 0.64
        qk = interp_q(r.tree, pb.q_start if sk <= 0.36 else pb.q_fwd, pb.q_fwd if sk <= 0.36 else pb.q_whip, 3 * u ** 2 - 2 * u ** 3)
        if k > 0: qk[3:7] = align_quat_hemi(qk[3:7], Q0[3:7, k - 1])
        Q0[:, k] = r.place_left_sole_on(qk, np.array([0.0, 0.11, 0.0]))
    Q0[:, 0] = pb.q_start; V0, A0 = fd_vel_acc(r.tree, Q0, t0, v0=0.0); L0 = np.zeros((9, p0.n + 1)); L0[2::3, :] = mg / 3
    q_td = pb.q_td.copy(); q_td[3:7] = align_quat_hemi(q_td[3:7], ry_quat(1.8 * np.pi))
    Q1, V1, A1 = ballistic_flight_guess(r, fn['com'], Q0[:, -1], q_td, p1.n, T1, 0.48, 2.0 * np.pi + 0.40, q_tuck=pb.q_tuck_j, amp=0.90)
    q_hr = pb.q_hero.copy(); q_hr[3:7] = align_quat_hemi(q_hr[3:7], Q1[3:7, -1]); t2 = np.linspace(0.0, T2, p2.n + 1)
    Q2 = np.column_stack([interp_q(r.tree, Q1[:, -1], q_hr, 3 * sk ** 2 - 2 * sk ** 3) for sk in t2 / T2])
    for k in range(1, p2.n + 1): Q2[3:7, k] = align_quat_hemi(Q2[3:7, k], Q2[3:7, k - 1])
    V2, A2 = fd_vel_acc(r.tree, Q2, t2); L2 = np.zeros((18, p2.n + 1)); L2[2::3, :] = mg / 6
    t3 = np.linspace(0.0, T3, p3.n + 1); Q3 = np.tile(q_hr[:, None], (1, p3.n + 1)); V3, A3 = fd_vel_acc(r.tree, Q3, t3, v1=0.0)
    L3 = np.zeros((21, p3.n + 1)); L3[2:18:3, :], L3[-1, :] = 0.85 * mg / 6, 0.15 * mg; p_imp = np.zeros(18); p_imp[2::3] = 0.35 * mg / 6
    return [dict(Q=Q0, V=V0, A=A0, L=L0, T=T0), dict(Q=Q1, V=V1, A=A1, L=np.zeros((0, p1.n + 1)), T=T1), dict(Q=Q2, V=V2, A=A2, L=L2, T=T2, P_imp=p_imp), dict(Q=Q3, V=V3, A=A3, L=L3, T=T3)]


CMAP = {'left_foot': 'lf', 'both_feet': 'feet', 'hero_3pt': [('feet', slice(0, 18)), ('rh_fist', slice(18, 21))]}


def solve(pb: WebsterProblem, guess=None, max_iter=1200, tol=1e-6, verbose=True, ipopt=None):
    return solve_unified(pb, build_motion_spec, initial_guess, cmap=CMAP, unpack_map={**CMAP, 'hero_3pt': ['feet', 'rh_fist']}, guess=guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt)


def audit_trajectory(pb: WebsterProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena); mg = r.mass * G
    inv_map = {'left_foot': fn['inv_lf'], 'flight': fn['inv_flight'], 'both_feet': fn['inv_both'], 'hero_3pt': fn['inv_hero']}
    f_ch = {'left_foot': ('F_lf', 3), 'both_feet': ('F_both', 6), 'hero_3pt': ('F_hero', 7)}
    clr_map = {'left_foot': fn['clear_lf'], 'both_feet': fn['clear_both'], 'hero_3pt': fn['clear_hero'], 'flight': fn['clear_flight']}
    def _rob_g(mm, ra, m):
        if m == 'left_foot': return {gi for gi in ra if 'left_ankle_roll' not in mm.body(mm.geom_bodyid[gi]).name}
        if m == 'both_feet': return {gi for gi in ra if 'ankle_roll' not in mm.body(mm.geom_bodyid[gi]).name}
        if m == 'hero_3pt': return {gi for gi in ra if 'ankle_roll' not in mm.body(mm.geom_bodyid[gi]).name and 'right_wrist' not in mm.body(mm.geom_bodyid[gi]).name and 'right_hand_col' not in (mm.geom(gi).name or '')}
        return ra
    def _extra(tr, _ser, s):
        t, Q, V, Fh, modes = tr['t'], tr['Q'], tr['V'], tr['F_hero'], tr['modes']
        air_m, p0_m = np.array([str(m) == 'flight' for m in modes]), np.array([str(m) == 'left_foot' for m in modes])
        rf_pts = np.array(fn['rf_pos'].map(int(np.sum(p0_m)))(Q[p0_m].T)).T if np.any(p0_m) else np.zeros((0, 3))
        rf_dx = rf_pts[:, 0] - Q[p0_m, 0] if len(rf_pts) else np.zeros(1); wy_i = r.iq[r.names.index('waist_yaw_joint')]
        return dict(apex_pelvis_z_m=float(np.max(Q[:, 2])), peak_whip_rf_z_m=float(np.max(rf_pts[:, 2])) if len(rf_pts) else 0.0,
                    min_whip_rf_z_m=float(np.min(rf_pts[:, 2])) if len(rf_pts) else 0.0, peak_fwd_rf_dx_m=float(np.max(rf_dx)), peak_back_rf_dx_m=float(np.min(rf_dx)),
                    frontflip_pitch_deg=float(abs(np.sum(V[:-1, 4][air_m[:-1]] * np.diff(t)[air_m[:-1]])) * 180.0 / np.pi), travel_x_m=float(Q[-1, 0] - Q[0, 0]),
                    max_takeoff_waist_yaw_deg=float(np.max(np.abs(np.degrees(Q[p0_m, wy_i])))) if np.any(p0_m) else 0.0, final_pelvis_z_m=float(Q[-1, 2]),
                    peak_hero_fist_force_n=float(np.max(Fh[:, -1])) if Fh.size else 0.0, min_floor_clear_mm=s['min_env_clear_mm'], max_mujoco_floor_pen_mm=s['max_mujoco_env_pen_mm'])
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: inv_map[m], force_for_mode=lambda m, tr, idx: None if m == 'flight' else tr[f_ch[m][0]][idx],
        env_geom_filter=lambda mm, gi: (mm.geom(gi).name or '') == 'floor', rob_geoms_for_mode=_rob_g,
        cone_viol_fn=lambda i, m, tr: 0.0 if m == 'flight' else pyramid_cone_viol(tr[f_ch[m][0]][i], arena.friction, f_ch[m][1]) / mg,
        env_clear_fn=clr_map, selfcol_fn=fn['selfcol'], extra_summary_fn=_extra,
    )


def run_extension(out_dir=None, max_iter=None, fps=30, render_only=False, verbose=True):
    f_key = {'left_foot': 'F_lf', 'both_feet': 'F_both', 'hero_3pt': 'F_hero'}
    return run_single_body_task(
        'webster', make_problem(), solve, audit_trajectory, {'F_lf': 9, 'F_both': 18, 'F_hero': 21},
        lambda o, gi, m, v: o[f_key[m]].__setitem__(gi, v) if m in f_key else None, out_dir=out_dir or DEFAULT_OUT_DIR, max_iter=max_iter,
        cams={'iso': 'studio_iso', 'profile': 'studio_profile'}, poster_t_fn=(3, 0.5),
        strip_t_fn=[(0, 0.0), (0, 0.34), (0, 0.85), (1, 0.0), (1, 0.22), (1, 0.46), (1, 0.72), (2, 0.0), (2, 0.5), (3, 0.0), (3, 0.45), 'end'],
        strip_labels=['1. LF Ready', '2. RF Forward Swing', '3. RF Back Whip', '4. In-Place Launch', '5. Pitch Tuck', '6. Inverted Apex', '7. Spot Mat', '8. Stagger Touchdown', '9. Fist Drop', '10. Fist Slam', '11. Hero Lock', '12. Superhero Pose'],
        save_keys=['t', 'Q', 'V', 'A', 'F_lf', 'F_both', 'F_hero', 'modes', 'phase_names', 'phase_idx', 'phase_edges'], fps=fps, hold_end_s=0.85, render_only=render_only, verbose=verbose)


if __name__ == '__main__':
    run_extension()
