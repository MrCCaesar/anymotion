"""Unitree G1 Spider-Man Web-Swing & Three-Point Superhero Landing (`python -m anytask spiderman`)."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import casadi as ca
import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation as Rot
from anytask import (
    ApparatusRobot, Box, Capsule, FOOT_PTS, G, HAND_NAMES, INF, Plane, Scene,
    align_quat_hemi, audit_single_body_250hz, ballistic_flight_guess, default_out_dir, fd_vel_acc,
    finalize_studio_scene, init_studio_scene, interp_q, jac_wrench, pyramid_cone_viol,
    run_standard_task, ry_quat, sample_multiphase_250hz, set_joints, solve_pose_ik,
    xml_camera, xml_geom, xml_lights, xml_materials,
)
from anytask.apparatus import compile_build, solve_unified
from anyto.unified import (
    BodySpec, BoxGoal, ClearanceSpec, ContactSpec, DimensionlessCostCfg, FrameGoal, JointBox,
    MotionSpec, PhaseSpec, PostureHint, QuatCone, RotEntry, StateFix,
)

FIST_RADIUS = 0.015
DEFAULT_OUT_DIR = default_out_dir('spiderman')


@dataclass(frozen=True)
class SpiderManArena:
    roof_x_min: float = -4.50; roof_x_max: float = -2.85; roof_y_half: float = 0.90; roof_z_top: float = 2.40
    anchor_x: float = 0.00; anchor_y: float = 0.00; anchor_z: float = 5.20; web_length: float = 3.20
    gantry_y_back: float = 1.45; gantry_col_x: float = 1.15; gantry_beam_rad: float = 0.065
    plaza_x_min: float = 1.50; plaza_x_max: float = 6.80; target_x: float = 4.30; target_y: float = 0.00; friction: float = 0.85; web_tension_max_n: float = 1100.0

    @property
    def p_anchor(self) -> np.ndarray: return np.array([self.anchor_x, self.anchor_y, self.anchor_z], float)
    @property
    def roof_center(self) -> np.ndarray: return np.array([0.5 * (self.roof_x_min + self.roof_x_max), 0.0, 0.5 * self.roof_z_top], float)
    @property
    def roof_half_size(self) -> np.ndarray: return np.array([0.5 * (self.roof_x_max - self.roof_x_min), self.roof_y_half, 0.5 * self.roof_z_top], float)

    def gantry_capsules(self):
        yb, cx, az = self.gantry_y_back, self.gantry_col_x, self.anchor_z + 0.10
        return [('gantry_cantilever', np.array([self.anchor_x, yb, az]), np.array([self.anchor_x, -0.35, az]), self.gantry_beam_rad),
                ('gantry_header', np.array([-cx, yb, az]), np.array([cx, yb, az]), self.gantry_beam_rad),
                ('gantry_col_negX', np.array([-cx, yb, 0.0]), np.array([-cx, yb, az]), 0.075), ('gantry_col_posX', np.array([cx, yb, 0.0]), np.array([cx, yb, az]), 0.075)]

    def scene(self) -> Scene:
        prims = [Plane('floor'), Box('rooftop_block', tuple(self.roof_center), tuple(self.roof_half_size), material='roof_slate', friction=self.friction)]
        prims += [Capsule(tag, tuple(a), tuple(b), rad, material=('gantry_accent' if tag == 'gantry_cantilever' else 'gantry_steel'), friction=self.friction) for tag, a, b, rad in self.gantry_capsules()]
        return Scene(prims)

    def sx_min_clearance(self, p: ca.SX, sphere_radius: float, include_floor: bool = True, include_roof: bool = True, include_gantry: bool = True, ks_beta: float = 400.0) -> ca.SX:
        excl = ([] if include_floor else ['floor']) + ([] if include_roof else ['rooftop_block']) + ([] if include_gantry else [t for t, *_ in self.gantry_capsules()])
        return self.scene().sx_min_clearance(p, sphere_radius, exclude=excl, beta=ks_beta)

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path, target_x: float | None = None) -> Path:
        tx = self.target_x if target_x is None else float(target_x)
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction, add_floor=True)
        xml_materials(asset, [('roof_slate', '0.24 0.27 0.34 1.0', 0.18, 0.25), ('roof_deck', '0.40 0.44 0.51 1.0', 0.12, 0.15), ('roof_rib', '0.17 0.20 0.26 1.0', 0.20, 0.20),
                              ('safety_crimson', '0.86 0.14 0.18 1.0', 0.35, 0.45), ('safety_gold', '0.96 0.74 0.12 1.0', 0.30, 0.40), ('gantry_steel', '0.22 0.26 0.33 1.0', 0.65, 0.65),
                              ('gantry_accent', '0.52 0.57 0.65 1.0', 0.75, 0.75), ('plaza_pad', '0.22 0.25 0.32 1.0', 0.12, 0.15), ('plaza_ring_red', '0.84 0.16 0.20 1.0', 0.25, 0.20),
                              ('plaza_ring_white', '0.95 0.96 0.99 1.0', 0.15, 0.20), ('anchor_glow', '0.98 0.98 1.00 1.0', 0.90, None, {'emission': '0.65'})])
        xml_lights(wb, [('-1.0 -6.5 8.0', '0.15 0.60 -1.0', '0.58 0.58 0.60', True, {'specular': '0.18 0.18 0.18'}), ('6.0 -4.5 7.0', '-0.35 0.45 -1.0', '0.38 0.38 0.40', False, {'specular': '0.12 0.12 0.12'}), ('0.5 5.5 6.5', '0.0 -0.60 -0.80', '0.26 0.28 0.32', False, {'specular': '0.08 0.08 0.08'})])
        rc, rhs, sc = self.roof_center, self.roof_half_size, self.scene()
        rb = ET.SubElement(wb, 'body', {'name': 'rooftop_building', 'pos': '0 0 0'}); sc.primitives[1].to_xml(rb)
        xml_geom(rb, 'rooftop_deck_inlay', 'box', pos=[rc[0] - 0.03, 0, self.roof_z_top - 0.008], size=[rhs[0] - 0.06, rhs[1] - 0.04, 0.010], material='roof_deck')
        xml_geom(rb, 'rooftop_edge_crimson', 'box', pos=[self.roof_x_max - 0.030, 0, self.roof_z_top - 0.014], size=[0.032, self.roof_y_half + 0.002, 0.016], material='safety_crimson')
        xml_geom(rb, 'rooftop_edge_gold', 'box', pos=[self.roof_x_max - 0.085, 0, self.roof_z_top - 0.008], size=[0.018, self.roof_y_half - 0.01, 0.010], material='safety_gold')
        for bz in (0.60, 1.20, 1.80): xml_geom(rb, f'rooftop_band_{int(bz * 100)}', 'box', pos=[rc[0], 0, bz], size=[rhs[0] + 0.008, rhs[1] + 0.008, 0.022], material='roof_rib')
        gb = ET.SubElement(wb, 'body', {'name': 'web_anchor_gantry', 'pos': '0 0 0'})
        for pr in sc.primitives[2:]: pr.to_xml(gb)
        yb, cx, az = self.gantry_y_back, self.gantry_col_x, self.anchor_z + 0.10
        for sgn, nm in ((-1, 'negX'), (+1, 'posX')):
            xml_geom(gb, f'gantry_plinth_{nm}', 'box', pos=[sgn * cx, yb, 0.06], size=[0.18, 0.18, 0.06], material='roof_rib')
            xml_geom(gb, f'gantry_brace_{nm}', 'capsule', fromto=([sgn * cx, yb, az - 0.65], [self.anchor_x, yb, az]), size=0.032, material='gantry_steel')
        xml_geom(gb, 'web_anchor_housing', 'cylinder', pos=[self.anchor_x, self.anchor_y, self.anchor_z + 0.04], size=[0.115, 0.055], material='safety_crimson')
        xml_geom(gb, 'web_anchor_node', 'sphere', pos=[self.anchor_x, self.anchor_y, self.anchor_z], size=0.080, material='anchor_glow')
        px, phx = 0.5 * (self.plaza_x_min + self.plaza_x_max), 0.5 * (self.plaza_x_max - self.plaza_x_min)
        xml_geom(wb, 'landing_plaza_slab', 'box', pos=[px, 0, -0.009], size=[phx, 1.35, 0.010], material='plaza_pad')
        for nm, r_cyl, z_cyl, mat in (('target_ring_outer', 0.88, 0.0014, 'plaza_ring_red'), ('target_ring_mid', 0.72, 0.0018, 'plaza_pad'), ('target_ring_inner', 0.38, 0.0022, 'plaza_ring_white'), ('target_ring_core', 0.28, 0.0026, 'plaza_ring_red')):
            xml_geom(wb, nm, 'cylinder', pos=[tx, self.target_y, z_cyl], size=[r_cyl, 0.0008], material=mat)
        xml_camera(wb, 'spiderman_profile', '0.70 -10.20 2.55', '1 0 0 0 0 1'); xml_camera(wb, 'spiderman_iso', '6.15 -9.80 2.95', '0.86 0.51 0.00 -0.05 0.08 0.995')
        return finalize_studio_scene(root, out_xml)


class SpiderManRobot(ApparatusRobot):
    def __init__(self, config_path: str | Path | None = None):
        super().__init__(config_path or 'g1', extra_limit_overrides={'left_hip_roll_joint': {'lower': -0.45, 'upper': 0.85}, 'right_hip_roll_joint': {'lower': -0.85, 'upper': 0.45}}, gym_limits=True, add_spec_frames=True)
        self.web_frame = self.add_contact_frame('right_web_palm', self.hand_link_frames['RH'], [0.075, 0.0, 0.0])
        self.fist_frame = self.add_contact_frame('right_fist_pad', self.hand_link_frames['RH'], [0.126, 0.008, 0.0])
    def web_hand_pos(self, q: np.ndarray) -> np.ndarray: return self.tree.frame_placements(q)[3][self.web_frame].copy()
    def fist_pos(self, q: np.ndarray) -> np.ndarray: return self.tree.frame_placements(q)[3][self.fist_frame].copy()
    def compactness_fn(self): return super().compactness_fn([self.web_frame, self.hand_link_frames['LH']] + list(self.foot_frames.values()))

    def rooftop_pose(self, arena: SpiderManArena, x_start: float, crouch: bool = False) -> np.ndarray:
        q = self.make_pose([x_start, 0.0, arena.roof_z_top], 0.54 if crouch else 0.74, 0.0, 0.34 if crouch else 0.14,
                           [('hip_pitch_joint', -1.20 if crouch else -0.34, False), ('knee_joint', 1.72 if crouch else 0.56, False), ('ankle_pitch_joint', -0.86 if crouch else -0.36, False),
                            ('shoulder_pitch_joint', 0.55 if crouch else 0.25, False), ('elbow_joint', 0.85 if crouch else 0.95, False), ('shoulder_roll_joint', 0.30 if crouch else 0.26, True)])
        set_joints(self, q, [('waist_pitch_joint' if crouch else 'right_shoulder_pitch_joint', 0.16 if crouch else -0.35)], clip_margin=1e-2)
        q[2] += arena.roof_z_top - min(p[2] for p in self.foot_positions(q).values()); return q

    def web_hang_pose(self, arena: SpiderManArena) -> np.ndarray:
        p_des = arena.p_anchor + [0.0, 0.0, -arena.web_length]; q0 = self.tree.neutral(); q0[:3], q0[3:7] = p_des + [0.0, 0.06, -0.72], Rot.from_euler('x', 0.10).as_quat()
        set_joints(self, q0, [('right_shoulder_pitch_joint', -2.95), ('right_shoulder_roll_joint', -0.18), ('right_elbow_joint', 1.54), ('left_shoulder_pitch_joint', -0.35), ('left_shoulder_roll_joint', 0.85), ('left_elbow_joint', 0.65), ('left_hip_pitch_joint', -0.65), ('left_knee_joint', 1.20), ('right_hip_pitch_joint', -0.18), ('right_knee_joint', 0.45)])
        fn, mg, zv = self.symbolic(arena), self.mass * G, np.zeros(self.nv)
        def res(q, z):
            p_wh = self.tree.frame_placements(q)[3][self.web_frame]; t_mg, t_hi = np.array(fn['inv_dyn_web'](q, zv, zv, mg)).ravel(), np.array(fn['inv_dyn_web'](q, zv, zv, 650.0)).ravel()
            return np.concatenate([60.0 * (p_wh - p_des), 30.0 * (t_mg[:6] / mg), 20.0 * (t_mg[self.iv] / self.tau_max), 40.0 * ((t_hi[self.iv] - t_mg[self.iv]) / self.tau_max), 60.0 * np.maximum(0.0, 0.020 - np.array(fn['selfcol'](q)).ravel()), 1.5 * (z[6:] - q0[self.iq])])
        q_out = solve_pose_ik(self, q0, res, pos_box=([-0.4] * 3, [0.4] * 3), rot_box=([-0.7] * 3, [0.7] * 3), q_margin=0.02, max_nfev=400)
        q_out[3:7] = align_quat_hemi(q_out[3:7], np.array([0, 0, 0, 1.0])); return q_out

    def superhero_landing_pose(self, arena: SpiderManArena, x_land: float = 4.30) -> np.ndarray:
        fn, rhs = self.symbolic(arena), self.hand_mesh_spheres['RH']; q0 = self.tree.neutral(); q0[:3], q0[3:7] = [x_land - 0.08, 0.0, 0.46], Rot.from_euler('yxz', [0.68, 0.04, -0.08]).as_quat()
        set_joints(self, q0, [('left_hip_pitch_joint', -1.78), ('left_hip_roll_joint', 0.14), ('left_knee_joint', 1.95), ('left_ankle_pitch_joint', -0.82), ('right_hip_pitch_joint', -1.10), ('right_hip_roll_joint', -0.14), ('right_knee_joint', 1.90), ('right_ankle_pitch_joint', -0.78),
                              ('waist_yaw_joint', -0.18), ('waist_pitch_joint', 0.36), ('right_shoulder_pitch_joint', -0.70), ('right_shoulder_roll_joint', -0.10), ('right_elbow_joint', 1.38), ('right_wrist_pitch_joint', 0.55), ('right_wrist_roll_joint', -0.45), ('left_shoulder_pitch_joint', 1.35), ('left_shoulder_roll_joint', 0.68), ('left_shoulder_yaw_joint', -0.25), ('left_elbow_joint', 1.15)])
        def res(q, z):
            oMf_p = self.tree.frame_placements(q)[3]; fp, pf_rh = [oMf_p[self.foot_frames[nm]] for nm in FOOT_PTS], oMf_p[self.fist_frame]
            lf_c, rf_c = (fp[0] + fp[1] + fp[2]) / 3.0, (fp[3] + fp[4] + fp[5]) / 3.0; com, rpy = np.array(fn['com'](q)).ravel(), Rot.from_quat(q[3:7]).as_euler('xyz')
            return np.concatenate([160.0 * np.array([p[2] for p in fp]), 160.0 * np.array([pf_rh[2] - FIST_RADIUS]), 14.0 * np.array([lf_c[0] - (x_land + 0.14), lf_c[1] - 0.16, rf_c[0] - (x_land - 0.16), rf_c[1] + 0.16, pf_rh[0] - (x_land + 0.26), pf_rh[1] + 0.04]),
                12.0 * np.array([com[0] - (x_land + 0.04), com[1]]), 18.0 * np.array([rpy[0] - 0.03, rpy[2] + 0.06]), 100.0 * np.maximum(0.0, 0.018 - np.array(fn['selfcol'](q)).ravel()),
                100.0 * np.maximum(0.0, 0.030 - np.array([oMf_p[fid][2] - rad for fid, rad, _ in self.body_spheres])), 180.0 * np.maximum(0.0, 0.001 - np.array([oMf_p[fid][2] - rad for fid, rad in rhs])), 1.2 * (z[6:] - q0[self.iq])])
        q_out = solve_pose_ik(self, q0, res, pos_box=([-0.30, -0.20, -0.25], [0.30, 0.20, 0.25]), rot_box=([-0.55] * 3, [0.55] * 3), q_margin=0.02, max_nfev=600)
        q_out[3:7] = align_quat_hemi(q_out[3:7], np.array([0, 0, 0, 1.0])); return q_out

    def symbolic(self, arena: SpiderManArena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        f_foot, t_web, f_hero = ca.SX.sym('f_foot', 18), ca.SX.sym('t_web', 1), ca.SX.sym('f_hero', 21)
        p_wh = oMf_p[self.web_frame]; d_web = ca.DM(arena.p_anchor) - p_wh; dist_web = ca.sqrt(ca.sumsqr(d_web) + 1e-12); u_hat = d_web / dist_web
        J_web, J_fist = jac(self.web_frame)[:3, :], jac(self.fist_frame)[:3, :]; v_wh = J_web @ v
        hs_all = [(fid, rad) for nm in HAND_NAMES for fid, rad in self.hand_mesh_spheres[nm]]
        out = {**base,
               'inv_dyn_foot': ca.Function('inv_dyn_foot', [q, v, a, f_foot], [rnea - jac_wrench(jac, self.foot_frames, FOOT_PTS, f_foot)]),
               'inv_dyn_web': ca.Function('inv_dyn_web', [q, v, a, t_web], [rnea - J_web.T @ (t_web * u_hat)]),
               'inv_dyn_hero': ca.Function('inv_dyn_hero', [q, v, a, f_hero], [rnea - jac_wrench(jac, self.foot_frames, FOOT_PTS, f_hero[:18]) - J_fist.T @ f_hero[18:]]),
               'web_kin': ca.Function('web_kin', [q, v], [p_wh, v_wh, dist_web, ca.dot(u_hat, v_wh)]),
               'body_clear_all': ca.Function('body_clear_all', [q], [ca.vertcat(*[arena.sx_min_clearance(oMf_p[fid], rad, True, True, True) for fid, rad, _ in self.body_spheres], *[arena.sx_min_clearance(oMf_p[fid], rad, False, True, True) for fid, rad, _ in self.foot_spheres])]),
               'body_clear_roof': ca.Function('body_clear_roof', [q], [ca.vertcat(*[arena.sx_min_clearance(oMf_p[fid], rad, True, True, True) for fid, rad, _ in self.body_spheres], *[arena.sx_min_clearance(oMf_p[fid], rad, True, False, True) for fid, rad, _ in self.foot_spheres])]),
               'foot_floor': ca.Function('foot_floor', [q], [ca.vertcat(*[oMf_p[self.foot_frames[nm]][2] for nm in FOOT_PTS])]),
               'hand_clear_all': self.clear_fn('hand_clear_all', q, oMf_p, hs_all, lambda p, rad: arena.sx_min_clearance(p, rad, True, True, True, 500.0)),
               'hand_clear_lh': self.clear_fn('hand_clear_lh', q, oMf_p, self.hand_mesh_spheres['LH'], lambda p, rad: arena.sx_min_clearance(p, rad, True, True, True, 500.0)),
               'hand_clear_rh_floor': self.clear_fn('hand_clear_rh_floor', q, oMf_p, self.hand_mesh_spheres['RH'], lambda p, rad: p[2] - float(rad)),
               'hand_clear_rh_other': self.clear_fn('hand_clear_rh_other', q, oMf_p, [s for si, s in enumerate(self.hand_mesh_spheres['RH']) if si != 3], lambda p, rad: p[2] - float(rad))}
        self._sym_cache[arena] = out; return out


@dataclass
class Phase: name: str; mode: str; n: int; T: tuple[float, float]
@dataclass
class SpiderManProblem: robot: SpiderManRobot; arena: SpiderManArena; phases: list[Phase]; q_roof_start: np.ndarray; q_roof_crouch: np.ndarray; q_web_hang: np.ndarray; q_hero: np.ndarray


def make_problem(x_land_nom: float = 4.30) -> SpiderManProblem:
    r, a = SpiderManRobot('g1'), SpiderManArena()
    phases = [Phase('rooftop_leap', 'rooftop', 7, (0.35, 0.85)), Phase('dive_webshoot', 'dive', 6, (0.20, 0.65)), Phase('web_swing', 'web', 14, (0.65, 1.35)),
              Phase('aerial_flip', 'flip', 14, (0.65, 1.30)), Phase('hero_absorb', 'absorb', 4, (0.14, 0.48)), Phase('superhero_landing', 'hero', 6, (0.35, 0.90))]
    return SpiderManProblem(r, a, phases, r.rooftop_pose(a, -3.18, False), r.rooftop_pose(a, -3.18, True), r.web_hang_pose(a), r.superhero_landing_pose(a, x_land_nom))


def build_motion_spec(pb: SpiderManProblem) -> MotionSpec:
    r, arena = pb.robot, pb.arena; fn, t = r.symbolic(arena), r.tree
    foot_fids = tuple(r.foot_frames[nm] for nm in FOOT_PTS)
    vel_fids = (t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link'))
    q_flip_inv, q_flip_open, q_td_up = ry_quat(-np.pi), ry_quat(-1.55 * np.pi), ry_quat(-2.0 * np.pi + 0.30)
    q_hero_quat = align_quat_hemi(pb.q_hero[3:7], ry_quat(-2.0 * np.pi))
    plaza_box = ((arena.plaza_x_min, arena.plaza_x_max), (-0.85, 0.85))
    body = BodySpec(name='g1', robot=r, q_nom=pb.q_roof_start.copy(), h_ref=0.78)
    phases: list[PhaseSpec] = []
    for p in pb.phases:
        n, m = p.n, p.mode
        contacts, clr, goals = (), [], []
        if m == 'rooftop':
            contacts = (ContactSpec('rooftop', 'g1', 'surface', frame_ids=foot_fids, vel_frame_ids=vel_fids, z_plane=arena.roof_z_top, pos_tol=3e-3,
                                    box_xy=((arena.roof_x_min + 0.08, arena.roof_x_max - 0.03), (-arena.roof_y_half + 0.12, arena.roof_y_half - 0.12)), friction=arena.friction, skip_start_fixed=True, skip_end_fixed_v=False),)
            clr = [ClearanceSpec(('g1',), fn['body_clear_roof'], 0.015, at='nodes'), ClearanceSpec(('g1',), fn['selfcol'], 0.0, at='nodes'), ClearanceSpec(('g1',), fn['hand_clear_all'], 0.015, at='nodes')]
            goals = [StateFix('g1', q=pb.q_roof_start, v=np.zeros(r.nv), at='start'), BoxGoal('g1', 0, 1.85, 4.50, at='end', is_vel=True), BoxGoal('g1', 2, 0.35, 4.20, at='end', is_vel=True), PostureHint('g1', pb.q_roof_crouch[r.iq], slice(2, 5))]
        elif m == 'dive':
            sl = slice(1, n + 1)
            clr = [ClearanceSpec(('g1',), fn['body_clear_all'], 0.055, at='nodes', knot_slice=sl, skip_first=False), ClearanceSpec(('g1',), fn['selfcol'], 0.0, at='nodes', knot_slice=sl, skip_first=False),
                   ClearanceSpec(('g1',), fn['hand_clear_all'], 0.015, at='nodes', knot_slice=sl, skip_first=False), ClearanceSpec(('g1',), fn['foot_floor'], 0.025, at='nodes', knot_slice=sl, skip_first=False),
                   ClearanceSpec(('g1',), fn['body_clear_roof'], 0.025, at='mid', knot_slice=slice(0, 1)), ClearanceSpec(('g1',), fn['body_clear_all'], 0.055, at='mid', knot_slice=slice(1, n)), ClearanceSpec(('g1',), fn['selfcol'], 0.005, at='mid')]
            goals = [FrameGoal('g1', r.web_frame, 0, -2.45, -1.55, at='end'), FrameGoal('g1', r.web_frame, 1, -0.25, 0.25, at='end'), FrameGoal('g1', r.web_frame, 2, 2.20, 3.60, at='end'), BoxGoal('g1', 0, arena.roof_x_max + 0.65, -1.40, at='end')]
        elif m == 'web':
            contacts = (ContactSpec('web', 'g1', 'tether', frame_ids=(r.web_frame,), anchor_world=tuple(float(x) for x in arena.p_anchor), cable_length=arena.web_length, cable_tol=2e-3, tension_min_n=15.0, tension_max_n=arena.web_tension_max_n, skip_start_fixed=False),)
            clr = [ClearanceSpec(('g1',), fn['body_clear_all'], 0.015, at='nodes'), ClearanceSpec(('g1',), fn['selfcol'], 0.0, at='nodes'), ClearanceSpec(('g1',), fn['selfcol'], 0.005, at='mid'), ClearanceSpec(('g1',), fn['hand_clear_all'], 0.015, at='nodes'), ClearanceSpec(('g1',), fn['foot_floor'], 0.040, at='nodes')]
            goals = [FrameGoal('g1', r.web_frame, 1, -0.35, 0.35, at='all'), FrameGoal('g1', r.web_frame, 0, -0.45, 0.45, at=n // 2), BoxGoal('g1', 0, 2.20, 8.50, at=n // 2, is_vel=True),
                     FrameGoal('g1', r.web_frame, 0, 1.75, 2.75, at='end'), FrameGoal('g1', r.web_frame, 2, 2.40, 4.00, at='end'), BoxGoal('g1', 0, 1.10, 4.50, at='end', is_vel=True), BoxGoal('g1', 2, 2.20, 6.80, at='end', is_vel=True), BoxGoal('g1', 4, -7.50, -1.00, at='end', is_vel=True)]
        elif m == 'flip':
            clr = [ClearanceSpec(('g1',), fn['body_clear_all'], 0.015, at='nodes'), ClearanceSpec(('g1',), fn['selfcol'], 0.0, at='all'),
                   ClearanceSpec(('g1',), fn['hand_clear_all'], 0.015, at='nodes'), ClearanceSpec(('g1',), fn['foot_floor'], 0.020, at='nodes', knot_slice=slice(1, n), skip_first=False)]
            goals = [RotEntry('g1', 2, 2, -INF, -0.55, at=6), QuatCone('g1', q_flip_inv, 0.55, at=6), BoxGoal('g1', 2, 2.15, INF, at=6), QuatCone('g1', q_flip_open, 0.45, at=10),
                     QuatCone('g1', q_td_up, 0.80, at='end'), BoxGoal('g1', 0, arena.plaza_x_min + 0.60, arena.plaza_x_max - 0.60, at='end'), BoxGoal('g1', 1, -0.35, 0.35, at='end')]
        else:
            clr = [ClearanceSpec(('g1',), fn['body_clear_all'], 0.015, at='nodes'), ClearanceSpec(('g1',), fn['selfcol'], 0.0, at='nodes'), ClearanceSpec(('g1',), fn['selfcol'], 0.005, at='mid'), ClearanceSpec(('g1',), fn['hand_clear_lh'], 0.015, at='nodes'), ClearanceSpec(('g1',), fn['hand_clear_rh_other'], -0.002, at='nodes')]
            foot_c = ContactSpec('foot', 'g1', 'surface', frame_ids=foot_fids, vel_frame_ids=vel_fids, z_plane=0.0, pos_tol=3e-3, box_xy=plaza_box, friction=arena.friction, skip_start_fixed=False, skip_end_fixed_v=(m == 'hero'))
            if m == 'absorb':
                contacts = (foot_c,)
            else:
                contacts = (foot_c, ContactSpec('fist', 'g1', 'surface', frame_ids=(r.fist_frame,), z_plane=FIST_RADIUS, pos_tol=3e-3, box_xy=plaza_box, friction=arena.friction, f_bounds=(np.array([-INF, -INF, 8.0]), np.array([INF, INF, INF])), skip_start_fixed=False, skip_end_fixed_v=True))
                goals = [StateFix('g1', v=np.zeros(r.nv), at='end'), BoxGoal('g1', 0, 3.30, 5.70, at='end'), BoxGoal('g1', 1, -0.30, 0.30, at='end'), QuatCone('g1', q_hero_quat, 0.96, at='end'), JointBox('g1', pb.q_hero[r.iq], tol=0.24, at='end'), PostureHint('g1', pb.q_hero[r.iq], slice(2, n + 1))]
        q_nom = pb.q_roof_start if m in ('rooftop', 'flip') else (pb.q_web_hang if m in ('dive', 'web') else pb.q_hero)
        phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clr), tuple(goals), q_nom_override={'g1': q_nom}, tuck_bodies={'g1': 1.0} if m == 'flip' else {}, sym_scale={'g1': 1.0 if m == 'rooftop' else 0.0}, metadata={'mode': m}))
    return MotionSpec(name='spiderman', bodies=(body,), phases=tuple(phases), cost=DimensionlessCostCfg())


def build(pb: SpiderManProblem):
    return compile_build(pb, build_motion_spec)


def solve(pb: SpiderManProblem, guess=None, max_iter: int = 1000, tol: float = 1e-6, verbose: bool = True, ipopt=None):
    return solve_unified(
        pb, build_motion_spec, initial_guess,
        cmap={'rooftop': 'rooftop', 'web': 'web', 'absorb': 'foot', 'hero': [('foot', slice(0, 18)), ('fist', slice(18, 21))]},
        unpack_map={'rooftop': 'rooftop', 'web': 'web', 'absorb': 'foot', 'hero': ('foot', 'fist')},
        guess=guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt,
    )


def initial_guess(pb: SpiderManProblem) -> list[dict]:
    r, arena = pb.robot, pb.arena; mg, fn, p_anc = r.mass * G, r.symbolic(arena), arena.p_anchor; com_fn = fn['com']
    L_eff = float(p_anc[2] - np.array(com_fn(pb.q_web_hang)).ravel()[2]) + 0.12; p0, p1, p2, p3, p4, p5 = pb.phases
    def _web_pose(th, prev_q=None):
        q, R = pb.q_web_hang.copy(), Rot.from_euler('y', -th); q[:3] = p_anc + R.apply(pb.q_web_hang[:3] - p_anc)
        q[3:7] = align_quat_hemi((R * Rot.from_quat(pb.q_web_hang[3:7])).as_quat(), prev_q if prev_q is not None else ry_quat(-th)); return q
    sol_sw = solve_ivp(lambda t, y: [y[1], -(G / L_eff) * np.sin(y[0])], [0.0, 2.0], [np.radians(-40.0), 1.35], dense_output=True, max_step=0.010)
    ts_sw = np.linspace(0.0, 2.0, 2001); hit = np.where(sol_sw.sol(ts_sw)[0] >= np.radians(48.0))[0]
    T2 = float(np.clip(ts_sw[hit[0]] if len(hit) else 0.98, p2.T[0] + 0.05, p2.T[1] - 0.05)); t2 = np.linspace(0.0, T2, p2.n + 1)
    Q2, V2, A2, F2, prev_q2 = np.zeros((r.nq, p2.n + 1)), np.zeros((r.nv, p2.n + 1)), np.zeros((r.nv, p2.n + 1)), np.zeros((1, p2.n + 1)), ry_quat(-np.radians(-40.0))
    for k, tk in enumerate(t2):
        th, dth = sol_sw.sol(tk); ddth = -(G / L_eff) * np.sin(th); qk = _web_pose(float(th), prev_q2); prev_q2 = qk[3:7].copy(); rp = qk[:3] - p_anc
        vk, ak = np.zeros(r.nv), np.zeros(r.nv); vk[4], ak[4] = -dth, -ddth; vk[:3] = np.cross([0.0, -dth, 0.0], rp); ak[:3] = np.cross([0.0, -ddth, 0.0], rp) + np.cross([0.0, -dth, 0.0], vk[:3])
        Q2[:, k], V2[:, k], A2[:, k], F2[0, k] = qk, vk, ak, float(np.clip(mg * np.cos(th) + r.mass * L_eff * dth ** 2, 80.0, arena.web_tension_max_n - 50.0))
    T0 = 0.52; t0 = np.linspace(0.0, T0, p0.n + 1); s0, Q0 = t0 / T0, np.zeros((r.nq, p0.n + 1))
    for k, sk in enumerate(s0): qk = interp_q(r.tree, pb.q_roof_start, pb.q_roof_crouch, np.sin(np.pi * sk)); qk[2] += arena.roof_z_top - min(p[2] for p in r.foot_positions(qk).values()); Q0[:, k] = qk
    Q0[:, 0] = pb.q_roof_start; V0, _ = fd_vel_acc(r.tree, Q0, t0, v0=0.0); V0[0, -1], V0[2, -1] = 2.15, 1.15; A0 = np.gradient(V0, t0, axis=1)
    F0 = np.zeros((18, p0.n + 1)); F0[2::3, :] = (mg / 6) * (1.0 + 0.9 * np.exp(-((s0 - 0.72) / 0.18) ** 2))
    T1 = 0.42; t1 = np.linspace(0.0, T1, p1.n + 1); c_to, c_cat = np.array(com_fn(Q0[:, -1])).ravel(), np.array(com_fn(Q2[:, 0])).ravel()
    vx1, vy1, vz1 = (c_cat[0] - c_to[0]) / T1, (c_cat[1] - c_to[1]) / T1, (c_cat[2] - c_to[2] + 0.5 * G * T1 ** 2) / T1
    q_cat = Q2[:, 0].copy(); q_cat[3:7] = align_quat_hemi(q_cat[3:7], Q0[3:7, -1]); Q1 = np.zeros((r.nq, p1.n + 1))
    for k, (tk, sk) in enumerate(zip(t1, t1 / T1)):
        qk = interp_q(r.tree, Q0[:, -1], q_cat, 3 * sk ** 2 - 2 * sk ** 3); qk[:3] += np.array([c_to[0] + vx1 * tk, c_to[1] + vy1 * tk, c_to[2] + vz1 * tk - 0.5 * G * tk ** 2]) - np.array(com_fn(qk)).ravel(); Q1[:, k] = qk
    Q1[:, 0], Q1[:, -1] = Q0[:, -1], Q2[:, 0]; V1, A1 = fd_vel_acc(r.tree, Q1, t1, v0=V0[:, -1])
    qs_s = ca.SX.sym('q', r.nq); oR, oP, oF = r.tree.sx_frames_fk(qs_s)
    M_cat, Jw_cat = np.array(ca.Function('M_ig', [qs_s], [r.tree.sx_crba(qs_s)])(Q2[:, 0])), np.array(ca.Function('J_ig', [qs_s], [r.tree.sx_frame_jacobian_lwa(oR, oP, oF[r.web_frame], r.web_frame)[:3, :]])(Q2[:, 0]))
    u_cat = p_anc - r.web_hand_pos(Q2[:, 0]); u_cat /= max(float(np.linalg.norm(u_cat)), 1e-6); J_rad, Minv = (u_cat @ Jw_cat)[None, :], np.linalg.inv(M_cat)
    p_web_imp = np.array([float(np.clip(-np.linalg.solve(J_rad @ Minv @ J_rad.T, J_rad @ V1[:, -1]).ravel()[0], 5.0, 180.0))])
    V2[:, 0] = V1[:, -1] + Minv @ (J_rad.T.ravel() * p_web_imp[0]); A2 = np.gradient(V2, t2, axis=1)
    c_rel = np.array(com_fn(Q2[:, -1])).ravel(); q_hx = pb.q_hero.copy(); q_hx[3:7] = align_quat_hemi(q_hx[3:7], ry_quat(-2.0 * np.pi))
    T3 = 0.96; x_land = float(np.clip(c_rel[0] + float(np.clip(V2[0, -1], 1.30, 2.30)) * T3, 3.60, 5.20)); q_hx[0] += x_land - arena.target_x
    q_td = q_hx.copy(); q_td[3:7] = align_quat_hemi(ry_quat(-2.0 * np.pi + 0.30), q_hx[3:7])
    set_joints(r, q_td, [('left_hip_pitch_joint', -1.05), ('left_knee_joint', 1.20), ('left_ankle_pitch_joint', -0.45), ('right_hip_pitch_joint', -0.60), ('right_knee_joint', 1.20), ('right_ankle_pitch_joint', -0.55), ('right_shoulder_pitch_joint', -0.55), ('right_elbow_joint', 0.95)])
    q_td[2] -= min(p[2] for p in r.foot_positions(q_td).values()); q_tuck = pb.q_roof_start.copy()
    set_joints(r, q_tuck, [('hip_pitch_joint', -1.50, False), ('knee_joint', 2.05, False), ('ankle_pitch_joint', 0.25, False), ('shoulder_pitch_joint', -0.55, False), ('shoulder_roll_joint', 0.42, True), ('elbow_joint', 0.70, False)], sym=True, clip_margin=0.02)
    set_joints(r, q_tuck, [('waist_pitch_joint', 0.15)], clip_margin=0.02)
    Q3, V3, A3 = ballistic_flight_guess(r, com_fn, Q2[:, -1], q_td, p3.n, T3, -float(sol_sw.sol(T2)[0]), -2.0 * np.pi + 0.30, q_tuck=q_tuck[r.iq], amp=0.85, v0=V2[:, -1])
    T4 = 0.24; t4 = np.linspace(0.0, T4, p4.n + 1); s4 = t4 / T4; q_hx[3:7] = align_quat_hemi(q_hx[3:7], Q3[3:7, -1]); Q4 = np.zeros((r.nq, p4.n + 1))
    for k, sk in enumerate(s4): qk = interp_q(r.tree, Q3[:, -1], q_hx, np.sin(0.5 * np.pi * sk)); qk[2] -= min(p[2] for p in r.foot_positions(qk).values()); Q4[:, k] = qk
    Q4[:, 0], Q4[:, -1] = Q3[:, -1], q_hx; V4, A4 = fd_vel_acc(r.tree, Q4, t4, v1=0.0); F4, p_foot_imp = np.zeros((18, p4.n + 1)), np.zeros(18)
    F4[2::3, :], p_foot_imp[2::3] = (mg / 6) * (1.5 + 1.0 * (1.0 - s4)), max(0.0, -0.35 * r.mass * V3[2, -1] / 6)
    T5 = 0.55; Q5, V5, A5 = np.repeat(q_hx[:, None], p5.n + 1, axis=1), np.zeros((r.nv, p5.n + 1)), np.zeros((r.nv, p5.n + 1))
    F5 = np.zeros((21, p5.n + 1)); F5[2:18:3, :], F5[20, :] = (mg - 30.0) / 6, 30.0
    return [dict(Q=Q0, V=V0, A=A0, T=T0, F=F0, P_imp=None), dict(Q=Q1, V=V1, A=A1, T=T1, F=None, P_imp=None), dict(Q=Q2, V=V2, A=A2, T=T2, F=F2, P_imp=p_web_imp), dict(Q=Q3, V=V3, A=A3, T=T3, F=None, P_imp=None), dict(Q=Q4, V=V4, A=A4, T=T4, F=F4, P_imp=p_foot_imp), dict(Q=Q5, V=V5, A=A5, T=T5, F=F5, P_imp=None)]


def _add_web_strand(scene, p_hand: np.ndarray, p_anchor: np.ndarray) -> None:
    import mujoco
    if scene.ngeom + 2 > scene.maxgeom: return
    g = scene.geoms[scene.ngeom]; mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array([0.99, 0.99, 1.00, 0.98], np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.011, np.asarray(p_hand, float), np.asarray(p_anchor, float)); g.emission, g.specular, g.shininess = 0.35, 0.85, 0.80; scene.ngeom += 1
    g2 = scene.geoms[scene.ngeom]; mujoco.mjv_initGeom(g2, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.026, 0.0, 0.0]), np.asarray(p_hand, float), np.eye(3).ravel(), np.array([1.0, 1.0, 1.0, 1.0], np.float32))
    g2.emission = 0.55; scene.ngeom += 1


def audit_trajectory(pb: SpiderManProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena); mg = r.mass * G
    arena_names = {'floor', 'rooftop_block'} | {nm for nm, _, _, _ in arena.gantry_capsules()}
    inv_map = {'rooftop': fn['inv_dyn_foot'], 'absorb': fn['inv_dyn_foot'], 'web': fn['inv_dyn_web'], 'hero': fn['inv_dyn_hero'], 'dive': fn['inv_dyn_flight'], 'flip': fn['inv_dyn_flight']}
    def _force(m, tr, idx):
        return tr['F_roof'][idx] if m == 'rooftop' else (tr['T_web'][idx, None] if (m == 'web' and tr['T_web'].ndim == 1) else (tr['T_web'][idx] if m == 'web' else (tr['F_hero'][idx, :18] if m == 'absorb' else (tr['F_hero'][idx] if m == 'hero' else None))))
    def _cv(i, m, tr):
        return pyramid_cone_viol(tr['F_roof'][i], arena.friction, 6) / mg if m == 'rooftop' else (max(0.0, -float(tr['T_web'][i])) / mg if m == 'web' else (pyramid_cone_viol(tr['F_hero'][i, :18], arena.friction, 6) / mg if m == 'absorb' else (pyramid_cone_viol(tr['F_hero'][i], arena.friction, 7) / mg if m == 'hero' else 0.0)))
    def _extra(tr, _ser, s):
        t, Q, V, Tw, Fh, wa, modes, pidx = (tr[k] for k in ('t', 'Q', 'V', 'T_web', 'F_hero', 'web_active', 'modes', 'phase_idx')); N = len(t)
        w_ids, p3, h_ids = np.where(wa)[0], np.where(pidx == 3)[0], np.where(pidx == 5)[0]
        w_lerr = np.array([abs(float(fn['web_kin'](Q[i], V[i])[2]) - arena.web_length) for i in w_ids]) if len(w_ids) else np.zeros(1)
        h_clr = [float(np.min(np.array(fn['hand_clear_all'](Q[i])))) if str(modes[i]) not in ('absorb', 'hero') else min(float(np.min(np.array(fn['hand_clear_lh'](Q[i])))), float(np.min(np.array(fn['hand_clear_rh_floor'](Q[i]))))) for i in range(N)]
        wy = np.array([Rot.from_quat(Q[i, 3:7]).apply(V[i, 3:6])[1] for i in range(N)]); cum_p = np.concatenate(([0.0], np.cumsum(0.5 * (wy[:-1] + wy[1:]) * np.diff(t))))
        r22 = np.array([Rot.from_quat(Q[i, 3:7]).as_matrix()[2, 2] for i in range(N)])
        fp_end, rh_end = r.foot_positions(Q[-1]), r.fist_pos(Q[-1])
        lf_end, rf_end = (fp_end['LF_ul'] + fp_end['LF_ur'] + fp_end['LF_hl']) / 3.0, (fp_end['RF_ul'] + fp_end['RF_ur'] + fp_end['RF_hl']) / 3.0
        return dict(max_pelvis_z_m=float(np.max(Q[:, 2])), min_swing_pelvis_z_m=float(np.min(Q[w_ids, 2])) if len(w_ids) else 0.0, landing_x_m=float((lf_end[0] + rf_end[0] + rh_end[0]) / 3.0),
                    min_web_tension_n=float(np.min(Tw[w_ids])) if len(w_ids) else 0.0, max_web_tension_n=float(np.max(Tw[w_ids])) if len(w_ids) else 0.0, max_web_length_err_mm=float(np.max(w_lerr) * 1000.0),
                    aerial_flip_deg=float(np.degrees(abs(cum_p[p3[-1]] - cum_p[p3[0]]))) if len(p3) else 0.0, min_flip_r22=float(np.min(r22[p3])) if len(p3) else 1.0,
                    hero_lf_fz_rest_n=float(np.sum(Fh[-1, 2:9:3])), hero_rf_fz_rest_n=float(np.sum(Fh[-1, 11:18:3])), hero_rh_fist_fz_rest_n=float(Fh[-1, 20]),
                    hero_rh_fist_fz_peak_n=float(np.max(Fh[h_ids, 20])) if len(h_ids) else 0.0, min_body_clear_mm=s['min_env_clear_mm'], min_hand_clear_mm=float(min(h_clr) * 1000.0), max_mujoco_pen_mm=s['max_mujoco_env_pen_mm'])
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: inv_map[m], force_for_mode=_force, env_geom_filter=lambda mm, gi: (mm.geom(gi).name or '') in arena_names,
        nonfoot_modes=('rooftop', 'absorb', 'hero'), cone_viol_fn=_cv,
        env_clear_fn=lambda i, m, tr: float(np.min(np.array(fn['body_clear_roof' if (m == 'rooftop' or (m == 'dive' and tr['t'][i] - tr['phase_edges'][1] < 0.05)) else 'body_clear_all'](tr['Q'][i])))),
        selfcol_fn=fn['selfcol'], extra_summary_fn=_extra)


def run_extension(out_dir: Path | None = None, max_iter: int | None = None, fps: int = 30, render_only: bool = False, verbose: bool = True):
    pb, holder = make_problem(), {}
    def _solve():
        sol, meta = solve(pb, max_iter=max_iter or 1000, verbose=verbose)
        def _assign(c, gi, m, fk):
            if m == 'rooftop': c['F_roof'][gi] = fk
            elif m == 'web': c['T_web'][gi] = float(fk[0])
            elif m == 'absorb': c['F_hero'][gi, :18] = fk
            elif m == 'hero': c['F_hero'][gi] = fk
        traj = sample_multiphase_250hz(pb.robot, sol, force_channels={'F_roof': 18, 'T_web': 1, 'F_hero': 21}, assign_force_fn=_assign)
        traj['web_active'], traj['web_anchor'], traj['web_hand_pos'] = np.array([m == 'web' for m in traj['modes']], bool), pb.arena.p_anchor.copy(), np.array([pb.robot.web_hand_pos(q) for q in traj['Q']])
        holder['traj'] = traj; return traj, meta
    def _audit(pb_, tr, xml):
        holder['traj'] = tr; return audit_trajectory(pb_, tr, xml)
    def _pt(e, i, f): return e[i] + f * (e[i + 1] - e[i])
    return run_standard_task(
        tag='spiderman', out_dir=out_dir or DEFAULT_OUT_DIR, pb=pb, solve_fn=_solve, audit_fn=_audit, cams={'iso': 'spiderman_iso', 'profile': 'spiderman_profile'},
        poster_t_fn=lambda tr: _pt(tr['phase_edges'], 2, 0.62),
        strip_t_fn=lambda tr: [0.0, *(_pt(tr['phase_edges'], i, f) for i, f in [(0, 0.55), (1, 0.45), (2, 0.02), (2, 0.42), (2, 0.78), (3, 0.05), (3, 0.38), (3, 0.72), (4, 0.35), (5, 0.15)]), tr['phase_edges'][6]],
        save_keys=('t', 'Q', 'V', 'A', 'F_roof', 'T_web', 'F_hero', 'web_active', 'web_anchor', 'web_hand_pos', 'modes', 'phase_idx', 'phase_edges'),
        fps=fps, hold_end_s=0.75, render_only=render_only, verbose=verbose,
        post_scene_fn=lambda sc, idx: _add_web_strand(sc, holder['traj']['web_hand_pos'][idx], holder['traj']['web_anchor']) if holder['traj']['web_active'][idx] else None)


if __name__ == '__main__':
    run_extension()
