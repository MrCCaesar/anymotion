"""Unitree G1 Authentic Chimney Wall-Bounce to Rooftop (`python -m anytask wallbounce`)."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from anytask import (
    ApparatusRobot, Box, FOOT_PTS, G, HAND_NAMES, INF, Plane, Scene, air_arc_guess, align_quat_hemi, audit_single_body_250hz, default_out_dir,
    fd_vel_acc, finalize_studio_scene, init_studio_scene, interp_q, jac_wrench, multi_cone_3d, pyramid_cone_viol, selfcol_ik_term, set_joints,
    solve_pose_ik, xml_camera, xml_geom, xml_lights, xml_materials,
)
from anytask.tasks._g1 import G1TaskRobot
from anytask.apparatus import clr, compile_build, run_single_body_task, solve_unified
from anyto.unified import (
    BodySpec, BoxGoal, ContactSpec, DimensionlessCostCfg, FrameGoal, JointBox, MotionSpec, PhaseSpec, PostureHint, QuatCone, RotEntry, StateFix,
)

LF_PTS, RF_PTS = ('LF_ul', 'LF_ur', 'LF_hl'), ('RF_ul', 'RF_ur', 'RF_hl')
WR_N, WR_T1, WR_T2 = np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
WL_N, WL_T1, WL_T2 = np.array([+1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
DEFAULT_OUT_DIR = default_out_dir('wallbounce')
YAW_R, YAW_L, YAW_MID = 0.0, -np.pi, -0.5 * np.pi


def _z_y_quat(yaw: float, pitch: float = 0.0, roll: float = 0.0) -> np.ndarray:
    return (Rot.from_euler('z', yaw) * Rot.from_euler('y', pitch) * Rot.from_euler('x', roll)).as_quat()


@dataclass(frozen=True)
class WallBounceArena:
    x_left: float = -0.78; x_right: float = +0.78; wall_half_y: float = 1.30
    left_thick: float = 0.45; left_height: float = 3.25; right_thick: float = 1.65; right_height: float = 2.38
    friction_floor: float = 0.92; friction_wall: float = 0.92

    def left_box(self): return np.array([self.x_left - 0.5 * self.left_thick, 0.0, 0.5 * self.left_height]), np.array([0.5 * self.left_thick, self.wall_half_y, 0.5 * self.left_height])
    def right_box(self): return np.array([self.x_right + 0.5 * self.right_thick, 0.0, 0.5 * self.right_height]), np.array([0.5 * self.right_thick, self.wall_half_y, 0.5 * self.right_height])

    def scene(self) -> Scene:
        cl, hl = self.left_box(); cr, hr = self.right_box()
        return Scene([
            Plane('floor'),
            Box('wall_left', tuple(cl), tuple(hl), material='brick_red', friction=self.friction_wall),
            Box('wall_right', tuple(cr), tuple(hr), material='concrete', friction=self.friction_wall),
        ])

    def sx_clear(self, p: ca.SX, rad: float, *, floor: bool = True, left: bool = True, right: bool = True, ks_beta: float = 350.0) -> ca.SX:
        excl = [nm for nm, keep in (('floor', floor), ('wall_left', left), ('wall_right', right)) if not keep]
        return self.scene().sx_min_clearance(p, rad, exclude=excl, beta=ks_beta)

    def np_clear(self, p: np.ndarray, rad: float, *, floor: bool = True, left: bool = True, right: bool = True) -> float:
        excl = [nm for nm, keep in (('floor', floor), ('wall_left', left), ('wall_right', right)) if not keep]
        return self.scene().np_min_clearance(p, rad, exclude=excl)

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction_floor, add_floor=True, strip_body_lights=True)
        xml_materials(asset, [('brick_red', '0.68 0.31 0.24 1.0', 0.08, 0.12), ('concrete', '0.74 0.77 0.82 1.0', 0.12, 0.15), ('alley_mat', '0.16 0.37 0.66 1.0', 0.10, 0.12),
                              ('rooftop_mat', '0.15 0.45 0.36 1.0', 0.12, 0.15), ('kick_pad', '0.16 0.20 0.26 1.0', 0.18, 0.22), ('kick_gold', '0.94 0.66 0.14 1.0', 0.25, 0.30)])
        xml_lights(wb, [('-2.8 -6.0 8.0', '0.25 0.58 -0.78', '0.78 0.78 0.78', True, {'directional': 'true', 'specular': '0.24 0.24 0.24'}),
                        ('3.2 5.2 6.8', '-0.35 -0.48 -0.80', '0.40 0.42 0.46', False, {'directional': 'true', 'specular': '0.10 0.10 0.10'})])
        xml_geom(wb, 'alley_floor', 'box', pos=[0.0, 0.0, -0.006], size=[self.x_right, 1.25, 0.007], material='alley_mat')
        wbody = ET.SubElement(wb, 'body', {'name': 'chimney_walls', 'pos': '0 0 0'})
        cl, hl = self.left_box(); cr, hr = self.right_box()
        self.scene().emit_xml(wbody)
        xml_geom(wbody, 'wall_left_cap', 'box', pos=[cl[0], 0.0, self.left_height + 0.04], size=[hl[0] + 0.03, hl[1] + 0.03, 0.04], material='concrete')
        xml_geom(wbody, 'rooftop_deck', 'box', pos=[cr[0], 0.0, self.right_height + 0.002], size=[hr[0] - 0.04, hr[1] - 0.06, 0.002], material='rooftop_mat')
        xml_geom(wbody, 'rooftop_edge', 'box', pos=[self.x_right + 0.035, 0.0, self.right_height - 0.02], size=[0.036, hr[1] + 0.004, 0.022], material='kick_gold')
        for xw, sgn, pads in ((self.x_right, -1.0, ((0.82, 'R1'), (1.76, 'R3'))), (self.x_left, +1.0, ((1.30, 'L2'), (2.22, 'L4')))):
            for zk, tag in pads:
                xml_geom(wbody, f'pad_{tag}', 'box', pos=[xw + sgn * 0.001, 0.0, zk], size=[0.002, 0.55, 0.18], material='kick_pad')
                xml_geom(wbody, f'stripe_{tag}', 'box', pos=[xw + sgn * 0.0025, 0.0, zk], size=[0.001, 0.52, 0.020], material='kick_gold')
        xml_camera(wb, 'studio_iso', '-1.15 -5.40 1.90', '0.96 -0.28 0.00 0.03 0.10 0.994', 47)
        xml_camera(wb, 'studio_profile', '0.28 -5.55 1.72', '1 0 0 0 0 1', 47)
        return finalize_studio_scene(root, out_xml)


class WallBounceRobot(G1TaskRobot):
    def __init__(self, config_path: str | Path | None = None):
        super().__init__(config_path or 'g1', gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
        self.palm_frames = self.add_palm_frames('wall_palm')
        self.non_wrist_body = [(f, rad, lk) for f, rad, lk in self.body_spheres if 'wrist' not in lk]

    def standing_pose(self, x: float, z_floor: float = 0.0, yaw: float = YAW_R) -> np.ndarray:
        return self.g1_stand_pose(x, z_floor, yaw, sh_p=-0.28, sh_r=0.20, elb=0.65)
    def crouch_pose(self, x: float, z_floor: float = 0.0, yaw: float = YAW_R) -> np.ndarray:
        return self.g1_crouch_pose(x, z_floor, yaw, pitch=0.15, sh_r=0.26)

    def wall_plant_pose(self, arena: WallBounceArena, side: str, z_foot: float) -> np.ndarray:
        is_r = (side == 'R'); xw, sgn, yaw = (arena.x_right, 1.0, YAW_R) if is_r else (arena.x_left, -1.0, YAW_L)
        q0 = self.tree.neutral(); q0[:3], q0[3:7] = [xw - sgn * 0.38, 0.0, z_foot + 0.24], _z_y_quat(yaw, 0.10, 0.0)
        st, sw = ('right', 'left') if is_r else ('left', 'right')
        set_joints(self, q0, [(f'{st}_hip_pitch_joint', -1.10), (f'{st}_knee_joint', 1.40), (f'{st}_ankle_pitch_joint', -0.25),
                              (f'{sw}_hip_pitch_joint', -0.45), (f'{sw}_knee_joint', 1.15), (f'{sw}_ankle_pitch_joint', 0.10),
                              ('left_shoulder_pitch_joint', -1.25), ('right_shoulder_pitch_joint', -1.25),
                              ('left_shoulder_roll_joint', 0.22), ('right_shoulder_roll_joint', -0.22),
                              ('left_elbow_joint', 0.85), ('right_elbow_joint', 0.85)], clip_margin=0.03)
        pts, sw_pts = (RF_PTS, LF_PTS) if is_r else (LF_PTS, RF_PTS)
        y_st = -0.10
        y_ul, y_ur = (y_st + 0.03 * sgn, y_st - 0.03 * sgn)
        tgts = {pts[0]: np.array([xw, y_ul, z_foot + 0.07]), pts[1]: np.array([xw, y_ur, z_foot + 0.07]), pts[2]: np.array([xw, y_st, z_foot - 0.08])}
        palm_tgts = {'LH': np.array([xw, +0.22 * sgn, z_foot + 0.56]), 'RH': np.array([xw, -0.22 * sgn, z_foot + 0.56])}
        clr_sph = list(self.non_wrist_body) + [(f, r, lk) for f, r, lk in self.foot_spheres if sw in lk]; sc_pen = selfcol_ik_term(self)
        def res(q, z):
            op = self.tree.frame_placements(q)[3]
            return np.concatenate([120.0 * (op[self.foot_frames[nm]] - pt) for nm, pt in tgts.items()] +
                                  [110.0 * (op[self.palm_frames[h]] - pt) for h, pt in palm_tgts.items()] + [
                65.0 * np.array([max(0.0, 0.040 - arena.np_clear(op[f], r)) for f, r, _ in clr_sph]),
                40.0 * np.array([max(0.0, 0.14 - sgn * (xw - op[self.foot_frames[nm]][0])) for nm in sw_pts]),
                90.0 * sc_pen(op), 5.0 * np.array([q[1], z[3], z[5]]), 0.4 * (z[6:] - q0[self.iq])])
        return solve_pose_ik(self, q0, res, p_ref=q0[:3], R_ref=Rot.from_euler('z', yaw) * Rot.from_euler('y', 0.10),
                             pos_box=([-0.24, -0.10, -0.22], [0.24, 0.10, 0.24]), rot_box=([-0.30, -0.35, -0.25], [0.30, 0.35, 0.25]), q_margin=0.02, max_nfev=300, align_quat=True)

    def symbolic(self, arena: WallBounceArena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        t = self.tree; f_fl, f_w, dv, p_fl, p_w = ca.SX.sym('f_fl', 18), ca.SX.sym('f_w', 15), ca.SX.sym('dv', t.nv), ca.SX.sym('p_fl', 18), ca.SX.sym('p_w', 15)
        z0 = ca.SX.zeros(t.nv); M_dv = t.sx_rnea(q, z0, dv) - t.sx_rnea(q, z0, z0)
        jLH, jRH = jac(self.palm_frames['LH'])[:3, :], jac(self.palm_frames['RH'])[:3, :]
        lf_id, rf_id = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
        bh = self.hand_body_spheres(); lf_sph, rf_sph = self.foot_side_spheres()
        out = {**base, 'inv_flight': base['inv_dyn_flight'],
               'inv_floor': ca.Function('inv_floor', [q, v, a, f_fl], [rnea - jac_wrench(jac, self.foot_frames, FOOT_PTS, f_fl)]),
               'inv_wall_R': ca.Function('inv_wall_R', [q, v, a, f_w], [rnea - jac_wrench(jac, self.foot_frames, RF_PTS, f_w[:9]) - jLH.T @ f_w[9:12] - jRH.T @ f_w[12:15]]),
               'inv_wall_L': ca.Function('inv_wall_L', [q, v, a, f_w], [rnea - jac_wrench(jac, self.foot_frames, LF_PTS, f_w[:9]) - jLH.T @ f_w[9:12] - jRH.T @ f_w[12:15]]),
               'imp_floor': ca.Function('imp_floor', [q, dv, p_fl], [M_dv - jac_wrench(jac, self.foot_frames, FOOT_PTS, p_fl)]),
               'imp_wall_R': ca.Function('imp_wall_R', [q, dv, p_w], [M_dv - jac_wrench(jac, self.foot_frames, RF_PTS, p_w[:9]) - jLH.T @ p_w[9:12] - jRH.T @ p_w[12:15]]),
               'imp_wall_L': ca.Function('imp_wall_L', [q, dv, p_w], [M_dv - jac_wrench(jac, self.foot_frames, LF_PTS, p_w[:9]) - jLH.T @ p_w[9:12] - jRH.T @ p_w[12:15]]),
               'foot_kin': ca.Function('foot_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in FOOT_PTS]), ca.vertcat(jac(lf_id) @ v, jac(rf_id) @ v)]),
               'wr_kin': ca.Function('wr_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in RF_PTS], oMf_p[self.palm_frames['LH']], oMf_p[self.palm_frames['RH']]), jac(rf_id) @ v, ca.vertcat(jLH @ v, jRH @ v)]),
               'wl_kin': ca.Function('wl_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in LF_PTS], oMf_p[self.palm_frames['LH']], oMf_p[self.palm_frames['RH']]), jac(lf_id) @ v, ca.vertcat(jLH @ v, jRH @ v)]),
               'clear_flight': self.clear_fn('cf', q, oMf_p, self.non_wrist_body + list(self.foot_spheres), arena.sx_clear),
               'clear_body': self.clear_fn('cb', q, oMf_p, self.non_wrist_body, arena.sx_clear),
               'clear_floor': ca.Function('cfl', [q], [ca.vertcat(*[arena.sx_clear(oMf_p[f], rad) for f, rad, _ in bh], *[arena.sx_clear(oMf_p[f], rad, floor=False) for f, rad, _ in self.foot_spheres])]),
               'clear_rooftop': ca.Function('crt', [q], [ca.vertcat(*[arena.sx_clear(oMf_p[f], rad) for f, rad, _ in bh], *[arena.sx_clear(oMf_p[f], rad, right=False) for f, rad, _ in self.foot_spheres])]),
               'clear_wall_R': self.clear_fn('cwr', q, oMf_p, self.non_wrist_body + lf_sph, arena.sx_clear),
               'clear_wall_L': self.clear_fn('cwl', q, oMf_p, self.non_wrist_body + rf_sph, arena.sx_clear)}
        self._sym_cache[arena] = out; return out


@dataclass
class Phase: name: str; mode: str; n: int; T: tuple[float, float]; z_hint: float = 0.0
@dataclass
class WallBounceProblem: robot: WallBounceRobot; arena: WallBounceArena; phases: list[Phase]; q_start: np.ndarray; q_kicks: list[np.ndarray]; q_crouch_top: np.ndarray; q_land_top: np.ndarray


def make_problem() -> WallBounceProblem:
    r, a = WallBounceRobot('g1'), WallBounceArena()
    phases = [Phase('floor_launch', 'floor', 7, (0.26, 0.54)), Phase('air_to_R1', 'flight', 6, (0.14, 0.36))]
    for i, (side, z) in enumerate((('R', 0.82), ('L', 1.30), ('R', 1.76), ('L', 2.22))):
        tag = f'{side}{i + 1}'
        phases += [Phase(f'kick_{tag}_catch', f'wall_{side}_catch', 3, (0.08, 0.18), z), Phase(f'kick_{tag}_push', f'wall_{side}_push', 4, (0.08, 0.18), z)]
        if i < 3: phases.append(Phase(f'air_{tag}_to_{"LR"[side == "L"]}{i + 2}', 'flight', 7, (0.24, 0.52)))
    phases += [Phase('air_to_rooftop', 'flight', 9, (0.34, 0.72)), Phase('rooftop_land', 'rooftop', 8, (0.38, 0.85))]
    q_kicks = [r.wall_plant_pose(a, s, z) for s, z in (('R', 0.82), ('L', 1.30), ('R', 1.76), ('L', 2.22))]
    x_top = a.x_right + 0.68
    return WallBounceProblem(r, a, phases, r.standing_pose(-0.24, 0.0, YAW_R), q_kicks, r.crouch_pose(x_top, a.right_height, YAW_R), r.standing_pose(x_top, a.right_height, YAW_R))


def build_motion_spec(pb: WallBounceProblem) -> MotionSpec:
    r, arena, fn, t = pb.robot, pb.arena, pb.robot.symbolic(pb.arena), pb.robot.tree
    fids = lambda pts: tuple(r.foot_frames[nm] for nm in pts)
    lf_id, rf_id, palm_fids = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link'), (r.palm_frames['LH'], r.palm_frames['RH'])
    clr_map = {'floor': fn['clear_floor'], 'rooftop': fn['clear_rooftop'], 'wall_R_catch': fn['clear_wall_R'], 'wall_R_push': fn['clear_wall_R'],
               'wall_L_catch': fn['clear_wall_L'], 'wall_L_push': fn['clear_wall_L'], 'flight': fn['clear_flight']}
    cone_R = lambda _q, f: multi_cone_3d(f, WR_N, WR_T1, WR_T2, arena.friction_wall)
    cone_L = lambda _q, f: multi_cone_3d(f, WL_N, WL_T1, WL_T2, arena.friction_wall)
    kick_map, zl, x_r, x_far = {2: 0, 3: 0, 5: 1, 6: 1, 8: 2, 9: 2, 11: 3, 12: 3}, float(pb.q_land_top[2]), arena.x_right, arena.x_right + arena.right_thick
    phases: list[PhaseSpec] = []
    for ip, p in enumerate(pb.phases):
        n, contacts, cf, sl = p.n, (), clr_map[p.mode], slice(1, p.n + 1)
        clearances = [clr(fn['selfcol'], 0.002, 'both')] if fn['selfcol'] is not None else []
        goals: list = [RotEntry('g1', 2, 2, 0.58, INF, at=sl)]
        if p.mode == 'flight':
            clearances += [clr(cf, 0.014, 'nodes', slice(1, n), False), clr(cf, 0.014, 'mid', slice(1, n - 1)), clr(fn['clear_body'], 0.016, 'both'), clr(fn['clear_body'], 0.012, 'interior')]
            if p.name != 'air_to_R1': goals.append(RotEntry('g1', 1, 0, -INF, 0.40, at=sl))
        else:
            clearances += [clr(cf, 0.016, 'both'), clr(cf, 0.012, 'interior')]
        if p.mode in ('floor', 'rooftop'):
            roof = p.mode == 'rooftop'
            contacts = (ContactSpec('foot', 'g1', 'surface', frame_ids=fids(FOOT_PTS), vel_frame_ids=(lf_id, rf_id), z_plane=arena.right_height if roof else 0.0, pos_tol=1e-3,
                                    box_xy=((x_r + 0.34, x_far - 0.18), (-0.45, 0.45)) if roof else None, friction=arena.friction_floor, pos_at_start_only=True),)
            goals.append(RotEntry('g1', 0, 0, 0.78, INF, at=sl))
            goals += ([BoxGoal('g1', 0, x_r + 0.34, x_far - 0.20, at='start'), BoxGoal('g1', 2, arena.right_height + 0.42, zl - 0.05, at=slice(2, 5)), StateFix('g1', v=np.zeros(r.nv), at='end'),
                       BoxGoal('g1', 0, x_r + 0.40, x_far - 0.22, at='end'), BoxGoal('g1', 1, -0.25, 0.25, at='end'), BoxGoal('g1', 2, zl - 0.05, zl + 0.05, at='end'),
                       QuatCone('g1', _z_y_quat(YAW_R), 0.985, at='end'), JointBox('g1', pb.q_land_top[r.iq], tol=0.22, at='end'),
                       PostureHint('g1', pb.q_crouch_top[r.iq], slice(2, 5)), PostureHint('g1', pb.q_land_top[r.iq], slice(6, n + 1))] if roof else
                      [StateFix('g1', q=pb.q_start, v=np.zeros(r.nv), at='start'), BoxGoal('g1', 0, 0.60, 2.80, at='end', is_vel=True), BoxGoal('g1', 2, 1.55, 4.00, at='end', is_vel=True)])
        elif p.mode != 'flight':
            is_r, catch = p.mode.startswith('wall_R'), p.mode.endswith('catch')
            xw, wn, w_cone = (x_r, tuple(WR_N), cone_R) if is_r else (arena.x_left, tuple(WL_N), cone_L)
            wall = lambda nm, fr, **kw: ContactSpec(nm, 'g1', 'surface', frame_ids=fr, plane_point=(xw, 0.0, 0.0), plane_normal=wn, pos_tol=1e-3, friction=arena.friction_wall, surface_cone_fn=w_cone, pos_at_start_only=True, **kw)
            foot = wall('foot', fids(RF_PTS if is_r else LF_PTS), vel_frame_ids=(rf_id,) if is_r else (lf_id,), box_xyz=((xw - 0.02, xw + 0.02), (-0.35, 0.35), (p.z_hint - 0.18, p.z_hint + 0.18)) if catch else None)
            if catch:
                contacts = (foot, wall('palms', palm_fids, box_xyz=((xw - 0.02, xw + 0.02), (-0.45, 0.45), (p.z_hint + 0.25, p.z_hint + 0.90))))
                goals.append(RotEntry('g1', 0, 0, *((0.85, INF) if is_r else (-INF, -0.85)), at='all'))
            else:
                fx = (-INF, xw) if is_r else (xw, INF)
                contacts = (foot,)
                goals += [RotEntry('g1', 0, 0, *((0.25, INF) if is_r else (-INF, -0.25)), at=sl), FrameGoal('g1', r.palm_frames['LH'], 0, *fx, at=sl), FrameGoal('g1', r.palm_frames['RH'], 0, *fx, at=sl),
                          BoxGoal('g1', 0, *((-3.20, -0.55) if is_r else (0.55, 3.20)), at='end', is_vel=True), BoxGoal('g1', 2, 1.45, 4.20, at='end', is_vel=True)]
        phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clearances), tuple(goals), q_nom_override={'g1': pb.q_kicks[kick_map[ip]] if ip in kick_map else pb.q_land_top},
                                sym_scale={'g1': 1.0 if p.mode in ('floor', 'rooftop') else 0.0}, posture_scale={'g1': 0.0 if p.mode == 'rooftop' else 1.0}, metadata={'mode': p.mode}))
    return MotionSpec(name='wallbounce', bodies=(BodySpec(name='g1', robot=r, q_nom=pb.q_land_top.copy(), h_ref=0.78),), phases=tuple(phases), cost=DimensionlessCostCfg())


def build(pb: WallBounceProblem):
    return compile_build(pb, build_motion_spec)


def initial_guess(pb: WallBounceProblem) -> list[dict]:
    r, a, mg = pb.robot, pb.arena, pb.robot.mass * G
    Ts = [0.36, 0.22, 0.11, 0.13, 0.40, 0.11, 0.13, 0.40, 0.11, 0.13, 0.40, 0.11, 0.13, 0.48, 0.58]

    def _kick_pair(qk, side, n_c, T_c, n_p, T_p):
        sgn = 1.0 if side == 'R' else -1.0; qe = qk.copy(); qe[:3] += [-sgn * 0.12, 0.0, 0.12]; qe[3:7] = _z_y_quat((YAW_R if side == 'R' else YAW_L) - 0.45 * sgn, 0.18)
        tc, tp, Qc = np.linspace(0.0, T_c, n_c + 1), np.linspace(0.0, T_p, n_p + 1), np.tile(qk[:, None], (1, n_c + 1)); Vc, Ac = fd_vel_acc(r.tree, Qc, tc)
        Lc, Lp, pi = np.zeros((15, n_c + 1)), np.zeros((9, n_p + 1)), np.zeros(15)
        Lc[0:9:3, :], Lc[2:9:3, :], Lc[9:15:3, :], Lc[11:15:3, :] = -sgn * 1.4 * mg / 3.0, 1.2 * mg / 3.0, -sgn * 0.35 * mg / 2.0, 0.25 * mg / 2.0
        Lp[0:9:3, :], Lp[2:9:3, :], pi[0::3], pi[2::3] = -sgn * 1.4 * mg / 3.0, 1.2 * mg / 3.0, -sgn * 0.22 * mg / 5.0, 0.16 * mg / 5.0
        Qp = np.column_stack([interp_q(r.tree, qk, qe, k / n_p) for k in range(n_p + 1)])
        for k in range(1, n_p + 1): Qp[3:7, k] = align_quat_hemi(Qp[3:7, k], Qp[3:7, k - 1])
        Vp, Ap = fd_vel_acc(r.tree, Qp, tp)
        return [dict(Q=Qc, V=Vc, A=Ac, L=Lc, P_imp=pi, T=T_c), dict(Q=Qp, V=Vp, A=Ap, L=Lp, T=T_p)]

    def _turn_air(qa, qb, yaw_a, yaw_b, n, T, z_bump=0.0):
        Qa, _, _ = air_arc_guess(r, qa, qb, n, T, z_bump=z_bump); t = np.linspace(0.0, T, n + 1)
        pa, pb_ = (float(Rot.from_quat(q[3:7]).as_euler('zyx')[1]) for q in (qa, qb))
        for k, sk in enumerate(t / T): Qa[3:7, k] = align_quat_hemi(_z_y_quat((1.0 - sk) * yaw_a + sk * yaw_b, (1.0 - sk) * pa + sk * pb_), Qa[3:7, k - 1] if k > 0 else qa[3:7])
        Qa[3:7, 0] = qa[3:7]; Qa[3:7, -1] = align_quat_hemi(qb[3:7], Qa[3:7, -2])
        return (Qa, *fd_vel_acc(r.tree, Qa, t))

    q0c, t0 = r.crouch_pose(-0.24, 0.0, YAW_R), np.linspace(0.0, Ts[0], pb.phases[0].n + 1)
    Q0 = np.column_stack([r.place_soles_on(interp_q(r.tree, pb.q_start, q0c, np.sin(np.pi * sk) ** 2), np.array([-0.24, 0.0, 0.0])) for sk in t0 / Ts[0]]); Q0[:, 0] = pb.q_start
    V0, A0 = fd_vel_acc(r.tree, Q0, t0, v0=0.0); L0 = np.zeros((18, pb.phases[0].n + 1)); L0[2::3, :] = mg / 6
    gs, yaws = [dict(Q=Q0, V=V0, A=A0, L=L0, T=Ts[0])], [YAW_R, YAW_R, YAW_L, YAW_R, YAW_L]
    for ki, (side, ip_a, ip_c, ip_p) in enumerate((('R', 1, 2, 3), ('L', 4, 5, 6), ('R', 7, 8, 9), ('L', 10, 11, 12))):
        qk = pb.q_kicks[ki].copy(); Qa, Va, Aa = _turn_air(gs[-1]['Q'][:, -1], qk, yaws[ki], yaws[ki + 1], pb.phases[ip_a].n, Ts[ip_a]); qk[3:7] = align_quat_hemi(qk[3:7], Qa[3:7, -1])
        gs += [dict(Q=Qa, V=Va, A=Aa, L=np.zeros((0, pb.phases[ip_a].n + 1)), T=Ts[ip_a]), *_kick_pair(qk, side, pb.phases[ip_c].n, Ts[ip_c], pb.phases[ip_p].n, Ts[ip_p])]
    top = np.array([a.x_right + 0.68, 0.0, a.right_height]); q_la = pb.q_crouch_top.copy(); q_la[2] += 0.14; q_la = r.place_soles_on(q_la, top)
    Q_air, V_air, A_air = _turn_air(gs[-1]['Q'][:, -1], q_la, YAW_L, YAW_R, pb.phases[13].n, Ts[13], z_bump=0.35); q_la[3:7] = align_quat_hemi(q_la[3:7], Q_air[3:7, -1])
    q_ct, q_lt = pb.q_crouch_top.copy(), pb.q_land_top.copy(); q_ct[3:7] = align_quat_hemi(q_ct[3:7], q_la[3:7]); q_lt[3:7] = align_quat_hemi(q_lt[3:7], q_ct[3:7])
    t_top = np.linspace(0.0, Ts[14], pb.phases[14].n + 1)
    Q_top = np.column_stack([r.place_soles_on(interp_q(r.tree, q_la, q_ct, sk / 0.35) if sk <= 0.35 else interp_q(r.tree, q_ct, q_lt, (sk - 0.35) / 0.65), top) for sk in t_top / Ts[14]]); Q_top[:, -1] = q_lt
    V_top, A_top = fd_vel_acc(r.tree, Q_top, t_top, v1=0.0); L_top, P_top = np.zeros((18, pb.phases[14].n + 1)), np.zeros(18); L_top[2::3, :], P_top[2::3] = mg / 6, 0.20 * mg / 6
    return gs + [dict(Q=Q_air, V=V_air, A=A_air, L=np.zeros((0, pb.phases[13].n + 1)), T=Ts[13]), dict(Q=Q_top, V=V_top, A=A_top, L=L_top, P_imp=P_top, T=Ts[14])]


_CATCH, _PUSH = [('foot', slice(0, 9)), ('palms', slice(9, 15))], [('foot', slice(0, 9))]
CMAP = {'floor': 'foot', 'rooftop': 'foot', 'wall_R_catch': _CATCH, 'wall_L_catch': _CATCH, 'wall_R_push': _PUSH, 'wall_L_push': _PUSH}
UNPACK = {**CMAP, 'wall_R_catch': ['foot', 'palms'], 'wall_L_catch': ['foot', 'palms'], 'wall_R_push': ['foot', 6], 'wall_L_push': ['foot', 6]}


def solve(pb: WallBounceProblem, guess=None, max_iter: int = 1200, tol: float = 1e-6, verbose: bool = True, ipopt=None):
    return solve_unified(pb, build_motion_spec, initial_guess, cmap=CMAP, unpack_map=UNPACK, guess=guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt)


def audit_trajectory(pb: WallBounceProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena); mg = r.mass * G
    inv_map = {
        'floor': fn['inv_floor'], 'rooftop': fn['inv_floor'], 'flight': fn['inv_flight'],
        'wall_R': fn['inv_wall_R'], 'wall_R_catch': fn['inv_wall_R'], 'wall_R_push': fn['inv_wall_R'],
        'wall_L': fn['inv_wall_L'], 'wall_L_catch': fn['inv_wall_L'], 'wall_L_push': fn['inv_wall_L'],
    }
    clr_map = {
        'floor': fn['clear_floor'], 'rooftop': fn['clear_rooftop'], 'flight': fn['clear_flight'],
        'wall_R': fn['clear_wall_R'], 'wall_R_catch': fn['clear_wall_R'], 'wall_R_push': fn['clear_wall_R'],
        'wall_L': fn['clear_wall_L'], 'wall_L_catch': fn['clear_wall_L'], 'wall_L_push': fn['clear_wall_L'],
    }
    wall_R_modes = ('wall_R', 'wall_R_catch', 'wall_R_push')
    wall_L_modes = ('wall_L', 'wall_L_catch', 'wall_L_push')
    wall_all_modes = wall_R_modes + wall_L_modes
    def _cv(i, m, tr):
        if m in ('floor', 'rooftop'): return pyramid_cone_viol(tr['F_floor'][i], arena.friction_floor, 6) / mg
        if m in wall_all_modes:
            nw = WR_N if m in wall_R_modes else WL_N; fw = tr['F_wall'][i].reshape(5, 3); fn_ = fw @ nw
            return float(np.max(np.maximum(-fn_, np.linalg.norm(fw - fn_[:, None] * nw[None, :], axis=1) - arena.friction_wall * np.maximum(fn_, 0.0)))) / mg
        return 0.0
    def _extra(tr, _ser, _s):
        Q, Fw, modes = tr['Q'], tr['F_wall'], tr['modes']
        pwf = max((float(np.sum(Fw[i].reshape(5, 3) @ (WR_N if str(modes[i]) in wall_R_modes else WL_N))) for i in range(len(modes)) if str(modes[i]) in wall_all_modes), default=0.0)
        catch_modes = ('wall_R', 'wall_L', 'wall_R_catch', 'wall_L_catch')
        fcos = [((1.0 if str(modes[i]) in wall_R_modes else -1.0) * Rot.from_quat(Q[i, 3:7]).as_matrix()[0, 0]) for i in range(len(modes)) if str(modes[i]) in catch_modes]
        return dict(n_wall_kicks=4, min_wall_facing_cos=float(min(fcos)) if fcos else 0.0, mean_wall_facing_cos=float(np.mean(fcos)) if fcos else 0.0, rooftop_height_m=float(arena.right_height), peak_pelvis_z_m=float(np.max(Q[:, 2])), final_pelvis_x_m=float(Q[-1, 0]), final_pelvis_z_m=float(Q[-1, 2]), peak_wall_normal_force_n=pwf)
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: inv_map[m],
        force_for_mode=lambda m, tr, idx: None if m == 'flight' else tr['F_floor' if m in ('floor', 'rooftop') else 'F_wall'][idx],
        env_body_names=('chimney_walls',), env_geom_filter=lambda mm, gi: mm.body(mm.geom_bodyid[gi]).name == 'chimney_walls' or (mm.geom(gi).name or '') == 'floor',
        rob_geoms_for_mode=lambda mm, ra, _m: {gi for gi in ra if 'ankle_roll' not in mm.body(mm.geom_bodyid[gi]).name and 'hand_col' not in (mm.geom(gi).name or '') and 'wrist' not in mm.body(mm.geom_bodyid[gi]).name},
        cone_viol_fn=_cv, env_clear_fn=clr_map, selfcol_fn=fn['selfcol'], extra_summary_fn=_extra,
    )


def run_extension(out_dir: Path | None = None, max_iter: int | None = None, fps: int = 30, render_only: bool = False, verbose: bool = True) -> dict:
    return run_single_body_task(
        'wallbounce', make_problem(), solve, audit_trajectory, {'F_floor': 18, 'F_wall': 15}, lambda o, gi, m, v: o['F_floor' if m in ('floor', 'rooftop') else 'F_wall'].__setitem__(gi, v),
        out_dir=out_dir or DEFAULT_OUT_DIR, max_iter=max_iter, cams={'iso': 'studio_iso', 'profile': 'studio_profile'}, poster_t_fn=lambda tr: 0.5 * (tr['phase_edges'][8] + tr['phase_edges'][10]),
        strip_t_fn=[(0, 0.0), (1, 0.5), (3, 0.0), (4, 0.5), (6, 0.0), (7, 0.5), (9, 0.0), (10, 0.5), (12, 0.0), (13, 0.5), (14, 0.30), 'end'],
        strip_labels=['1. Alley Start', '2. Leap to R1', '3. Kick R1 (0.8m)', '4. Air to L2', '5. Kick L2 (1.3m)', '6. Air to R3', '7. Kick R3 (1.8m)', '8. Air to L4', '9. Kick L4 (2.2m)', '10. Vault Rooftop', '11. Roof Squat', '12. Rooftop Stand'],
        save_keys=['t', 'Q', 'V', 'A', 'F_floor', 'F_wall', 'modes', 'phase_names', 'phase_idx', 'phase_edges'], fps=fps, hold_start_s=0.35, hold_end_s=0.60, render_only=render_only, verbose=verbose)


if __name__ == '__main__':
    run_extension()
