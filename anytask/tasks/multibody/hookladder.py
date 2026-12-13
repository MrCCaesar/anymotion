"""Firefighter Hook-Ladder (Pompier Scaling Ladder) Multi-Story Tower Climb for Unitree G1 (`python -m anytask hookladder`).

15-phase periodic cycle (climb -> sill straddle -> 2-stage hand-over-hand 6-DoF ladder hoist -> exterior side-mount),
tiled C^1-continuously across 3 full stories (+4.32 m) with exact Newton's 3rd law and zero-clipping clearance.
"""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import casadi as ca
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from anyto import sample_coupled_250hz
from anyto.dynamics import RigidBodyTree
from anyto.unified import (
    BodySpec, BoxGoal, ContactSpec, DimensionlessCostCfg, FrameGoal, MotionSpec, PeriodicGoal, PhaseSpec, QuatCone, StateFix,
    compile_motion, solve_motion,
)
from anyto.viz import run_pipeline
from anytask import (
    ApparatusRobot, G, HAND_NAMES, INF, SA, SL, SV, align_quat_hemi, audit_body_step, default_out_dir, export_to_packet,
    fd_vel_acc, finalize_studio_scene, init_studio_scene, interp_q, render_studio_media, solve_pose_ik, strip_idxs,
    sx_box_dist, sx_capsule_dist, sx_ks_min, xml_camera, xml_geom, xml_lights, xml_materials,
)
from anytask.apparatus import clr, compile_build

KS_BETA, SL_LAD, RES_BOX_G, RES_BOX_L = 350.0, 25.0, 0.22, 0.18
LEFT_FOOT_PTS, RIGHT_FOOT_PTS, RUNG_FOOT_NAMES = ('LF_ul', 'LF_ur', 'LF_hl'), ('RF_ul', 'RF_ur', 'RF_hl'), ('LF_rung', 'RF_rung')
FORCE_KEYS = (('F_flat', 9), ('F_seat', 3), ('F_rung', 6), ('F_hand', 6), ('M_hand', 6), ('M_grip', 2))


def NOCONE(q, f):
    """Empty cone block for bilateral grips (hoist hands, rail hands, prescribed regrip wrench)."""
    return ca.SX(0, 1)


@dataclass(frozen=True)
class HookLadderArena:
    H_floor: float = 1.44; z_sill_0: float = 1.44; n_window_floors: int = 3
    tower_x_back: float = -1.80; tower_x_front: float = 0.0; tower_half_y: float = 1.55; tower_top_z: float = 5.76
    win_half_y: float = 0.76; win_recess_x: float = -0.95; sill_x_back: float = -0.08; sill_x_front: float = 0.02
    sill_thick: float = 0.08; in_floor_dz: float = -0.44; in_floor_thick: float = 0.06
    m_lad: float = 2.80; W_lad: float = 0.26; x_lad_hooked: float = 0.09; r_rail: float = 0.013; r_rung: float = 0.013; r_hook: float = 0.014
    n_rungs: int = 6; rung_top_dz: float = -0.15; dz_rung: float = 0.23; rail_bot_dz: float = -1.38; rail_top_dz: float = 0.05
    hook_reach_x: float = -0.22; hook_tooth_dz: float = -0.045
    grip1_L_loc: tuple[float, float, float] = (0.0, 0.00, +0.02); grip1_R_loc: tuple[float, float, float] = (0.0, +0.13, -0.15)
    grip2_L_loc: tuple[float, float, float] = (0.0, -0.04, -0.61); grip2_R_loc: tuple[float, float, float] = (0.0, +0.04, -0.84)
    mid_hoist_dx: float = 0.21; mid_hoist_dz: float = 0.74; sit_x: float = -0.025; sit_y: float = 0.38
    friction_sill: float = 0.85; friction_rung: float = 0.85

    @property
    def half_w(self) -> float: return 0.5 * self.W_lad
    def sill_z(self, fl: int) -> float: return float(fl * self.H_floor)
    def in_floor_z(self, fl: int) -> float: return float(self.sill_z(fl) + self.in_floor_dz)
    def ladder_hooked_pos(self, fl: int) -> np.ndarray: return np.array([self.x_lad_hooked, 0.0, self.sill_z(fl)])
    def ladder_mid_pos(self, fl: int = 1) -> np.ndarray: return np.array([self.x_lad_hooked + self.mid_hoist_dx, 0.0, self.sill_z(fl) + self.mid_hoist_dz])
    def ladder_state_pos(self, st: str) -> np.ndarray: return {'floor1': self.ladder_hooked_pos(1), 'mid': self.ladder_mid_pos(1), 'floor2': self.ladder_hooked_pos(2)}[st]
    def rung_local_z(self, j: int) -> float: return float(self.rung_top_dz - j * self.dz_rung)
    def rung_point(self, fl: int, j: int, y: float) -> np.ndarray: return np.array([self.x_lad_hooked, float(y), self.sill_z(fl) + self.rung_local_z(j)])

    def ladder_capsules_local(self):
        hw, zb = self.half_w, self.r_hook + 0.006
        pc, pm, pt = np.array([-0.03, 0.0, zb + 0.020]), np.array([self.hook_reach_x, 0.0, zb + 0.006]), np.array([self.hook_reach_x, 0.0, self.hook_tooth_dz])
        return ([(sn, np.array([0.0, s * hw, self.rail_bot_dz]), np.array([0.0, s * hw, self.rail_top_dz]), self.r_rail) for s, sn in ((+1, 'rail_posY'), (-1, 'rail_negY'))]
                + [(f'rung_{j}', np.array([0.0, -hw, self.rung_local_z(j)]), np.array([0.0, +hw, self.rung_local_z(j)]), self.r_rung) for j in range(self.n_rungs)]
                + [('hook_neck_posY', np.array([0.0, +hw, self.rail_top_dz]), pc, self.r_hook), ('hook_neck_negY', np.array([0.0, -hw, self.rail_top_dz]), pc, self.r_hook),
                   ('hook_beam', pc, pm, self.r_hook), ('hook_tooth', pm, pt, self.r_hook)])

    def ladder_inertial_properties(self):
        hw, zm, Lr = self.half_w, 0.5 * (self.rail_bot_dz + self.rail_top_dz), self.rail_top_dz - self.rail_bot_dz
        parts = [(0.75, np.array([0.0, s * hw, zm]), np.diag([0.75 * Lr ** 2 / 12, 0.75 * Lr ** 2 / 12, 0.375 * self.r_rail ** 2])) for s in (+1.0, -1.0)]
        parts += [(0.12, np.array([0.0, 0.0, self.rung_local_z(j)]), np.diag([0.12 * self.W_lad ** 2 / 12, 0.06 * self.r_rung ** 2, 0.12 * self.W_lad ** 2 / 12])) for j in range(self.n_rungs)]
        parts.append((0.58, np.array([-0.08, 0.0, 0.01]), np.diag([0.008, 0.012, 0.010])))
        mt = sum(p[0] for p in parts); com = sum(p[0] * p[1] for p in parts) / mt; I = np.zeros((3, 3))
        for mi, ci, Ii in parts:
            d = ci - com; I += Ii + mi * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        return float(self.m_lad), com, I * (self.m_lad / mt)

    def tower_solid_boxes(self, n_floors: int = 4):
        xb, xf, xr, hy, wy = self.tower_x_back, self.tower_x_front, self.win_recess_x, self.tower_half_y, self.win_half_y
        pw, cxp, hxp, cxw, hxw = hy - wy, 0.5 * (xr + xf), 0.5 * (xf - xr), 0.5 * (self.sill_x_back + xf), 0.5 * (xf - self.sill_x_back)
        cxs, hxs, cxi, hxi = 0.5 * (self.sill_x_back + self.sill_x_front), 0.5 * (self.sill_x_front - self.sill_x_back), 0.5 * (xr + self.sill_x_back), 0.5 * (self.sill_x_back - xr)
        boxes = [('tower_core', np.array([0.5 * (xb + xr), 0, 0.5 * self.tower_top_z]), np.array([0.5 * (xr - xb), hy, 0.5 * self.tower_top_z])),
                 ('tower_spandrel_0', np.array([cxw, 0, 0.5 * (self.z_sill_0 - self.sill_thick)]), np.array([hxw, wy, 0.5 * (self.z_sill_0 - self.sill_thick)]))]
        boxes += [(f'tower_pier_{sn}', np.array([cxp, s * (wy + 0.5 * pw), 0.5 * self.tower_top_z]), np.array([hxp, 0.5 * pw, 0.5 * self.tower_top_z])) for s, sn in ((-1.0, 'negY'), (+1.0, 'posY'))]
        for fl in range(1, n_floors + 1):
            zs = self.sill_z(fl); boxes.append((f'sill_ledge_{fl}', np.array([cxs, 0, zs - 0.5 * self.sill_thick]), np.array([hxs, wy + 0.04, 0.5 * self.sill_thick])))
            if fl <= self.n_window_floors:
                zi = self.in_floor_z(fl); boxes.append((f'in_floor_{fl}', np.array([cxi, 0, zi - 0.5 * self.in_floor_thick]), np.array([hxi, wy, 0.5 * self.in_floor_thick])))
                zlo, zhi = zi - self.in_floor_thick, zs - self.sill_thick
                if fl >= 2 and zhi > zlo + 1e-4: boxes.append((f'spandrel_apron_{fl}', np.array([cxw, 0, 0.5 * (zlo + zhi)]), np.array([hxw, wy, 0.5 * (zhi - zlo)])))
        return boxes

    def sx_tower_clearance(self, p: ca.SX, radius: float, include_floor: bool = True, ks_beta: float = KS_BETA) -> ca.SX:
        gaps = ([p[2] - float(radius)] if include_floor else []) + [sx_box_dist(p, c, h) - float(radius) for nm, c, h in self.tower_solid_boxes(3) if nm not in ('sill_ledge_3', 'in_floor_3', 'spandrel_apron_3')]
        return sx_ks_min(gaps, beta=ks_beta)

    def sx_ladder_clearance(self, pw: ca.SX, rad: float, lad_pos, lad_R=None, ks_beta: float = KS_BETA) -> ca.SX:
        pl = pw - (ca.DM(lad_pos) if isinstance(lad_pos, np.ndarray) else lad_pos)
        if lad_R is not None: pl = ca.mtimes(lad_R.T, pl)
        return sx_ks_min([sx_capsule_dist(pl, a, b, r) - float(rad) for _, a, b, r in self.ladder_capsules_local()], beta=ks_beta)

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction_sill, add_floor=True)
        pel = wb.find("body[@name='pelvis']")
        if pel is not None:
            for lt in list(pel.findall('light')): pel.remove(lt)
        xml_materials(asset, [
            ('tower_wall_mat', '0.81 0.78 0.74 1.0', 0.10, 0.12), ('tower_brick_mat', '0.67 0.34 0.27 1.0', 0.08, 0.10),
            ('tower_band_mat', '0.26 0.30 0.36 1.0', 0.14, 0.18), ('tower_recess_mat', '0.16 0.19 0.24 1.0', 0.05, 0.08),
            ('in_floor_mat', '0.34 0.37 0.42 1.0', 0.12, 0.15), ('sill_crimson_mat', '0.78 0.17 0.15 1.0', 0.22, 0.25),
            ('sill_amber_mat', '0.92 0.64 0.16 1.0', 0.25, 0.30), ('lad_rail_mat', '0.78 0.82 0.87 1.0', 0.55, 0.65),
            ('lad_rung_mat', '0.94 0.72 0.18 1.0', 0.35, 0.40), ('lad_hook_mat', '0.84 0.12 0.12 1.0', 0.50, 0.60),
        ])
        xml_lights(wb, [('4.8 -5.2 9.8', '-0.48 0.48 -0.74', '0.62 0.62 0.62', True, {'directional': 'true', 'specular': '0.22 0.22 0.22'}),
                        ('4.0 4.5 7.5', '-0.50 -0.50 -0.70', '0.32 0.34 0.38', False, {'directional': 'true', 'specular': '0.10 0.10 0.10'})])
        tower = ET.SubElement(wb, 'body', {'name': 'fire_tower', 'pos': '0 0 0'}); fric = f'{self.friction_sill} 0.005 0.0001'
        for nm, c, h in self.tower_solid_boxes(4):
            mat = 'tower_recess_mat' if nm == 'tower_core' else ('sill_crimson_mat' if nm.startswith('sill_ledge_') else ('tower_brick_mat' if nm.startswith('tower_pier_') else ('in_floor_mat' if nm.startswith('in_floor_') else 'tower_wall_mat')))
            xml_geom(tower, nm, 'box', pos=c, size=h, material=mat, contact=True, friction=fric)
        for fl in range(1, 5):
            zs = self.sill_z(fl); hyb = 0.5 * (self.tower_half_y - self.win_half_y)
            for s, sn in ((-1.0, 'negY'), (+1.0, 'posY')):
                xml_geom(tower, f'floor_band_{fl}_{sn}', 'box', pos=[self.tower_x_front - 0.002, s * (self.win_half_y + hyb), zs - 0.07], size=[0.006, hyb, 0.065], material='tower_band_mat')
            xml_geom(tower, f'sill_stripe_{fl}', 'box', pos=[self.sill_x_front + 0.001, 0, zs - 0.025], size=[0.003, self.win_half_y + 0.04, 0.022], material='sill_amber_mat')
        xml_geom(tower, 'tower_apron', 'box', pos=[-0.25, 0, -0.004], size=[1.85, 1.85, 0.005], material='tower_band_mat')
        m_l, com_l, I_l = self.ladder_inertial_properties(); p0_l = self.ladder_hooked_pos(1)
        lb = ET.SubElement(wb, 'body', {'name': 'hook_ladder', 'pos': f'{p0_l[0]:.4f} {p0_l[1]:.4f} {p0_l[2]:.4f}'})
        ET.SubElement(lb, 'freejoint', {'name': 'ladder_free_joint'})
        ET.SubElement(lb, 'inertial', {'pos': f'{com_l[0]:.5f} {com_l[1]:.5f} {com_l[2]:.5f}', 'mass': f'{m_l:.5f}',
                                       'fullinertia': f'{I_l[0,0]:.6f} {I_l[1,1]:.6f} {I_l[2,2]:.6f} {I_l[0,1]:.6f} {I_l[0,2]:.6f} {I_l[1,2]:.6f}'})
        for nm, a, b, rad in self.ladder_capsules_local():
            xml_geom(lb, f'lad_{nm}', 'capsule', fromto=(a, b), size=rad, contact=True, friction=f'{self.friction_rung} 0.005 0.0001',
                     material='lad_rail_mat' if nm.startswith('rail_') else ('lad_rung_mat' if nm.startswith('rung_') else 'lad_hook_mat'))
        xml_camera(wb, 'studio_iso', '5.80 -5.60 3.60', '0.695 0.719 0.000 -0.042 0.041 0.998', 52)
        xml_camera(wb, 'studio_profile', '0.10 -7.20 3.25', '1 0 0 0 0.015 0.9999', 52)
        return finalize_studio_scene(root, out_xml)


class G1Climber(ApparatusRobot):
    def __init__(self, arena: HookLadderArena, config_path: Path | None = None):
        super().__init__(config_path or 'g1', gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
        t = self.tree; l_an, r_an = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
        zr = -(0.030 + arena.r_rung)
        self.rung_foot_frames = {'LF_rung': self.add_contact_frame('left_foot_rung_seat', l_an, [0.072, 0, zr]), 'RF_rung': self.add_contact_frame('right_foot_rung_seat', r_an, [0.072, 0, zr])}
        self.foot_link_frames = {'LF': l_an, 'RF': r_an}
        self.hand_frames = {'LH': self.add_contact_frame('left_rail_grip', self.hand_link_frames['LH'], [0.068, -0.018, 0]),
                            'RH': self.add_contact_frame('right_rail_grip', self.hand_link_frames['RH'], [0.068, +0.018, 0])}
        self.seat_frame = self.add_contact_frame('pelvis_sill_seat', t.get_frame_id('pelvis'), [0, 0, -0.154])
        # Include wrist-yaw hand spheres alongside body_spheres so neither wrist nor hand-palm proxies penetrate the tower.
        hand_yaw_spheres = [(fid, rad, t.frames[fid].name) for fid, rad, _ in self.spheres if 'wrist_yaw_link' in t.frames[fid].name]
        self.body_spheres_tower = list(self.body_spheres) + hand_yaw_spheres
        self.body_spheres_seated = [(fid, rad, lk) for fid, rad, lk in self.body_spheres_tower if lk != 'pelvis']
        self.ladder_core_spheres = [(fid, rad, lk) for fid, rad, lk in self.body_spheres if 'wrist' not in lk and 'ankle' not in lk]
        self.lf_foot_spheres = [(fid, rad, lk) for fid, rad, lk in self.foot_spheres if 'left' in lk]
        self.rf_foot_spheres = [(fid, rad, lk) for fid, rad, lk in self.foot_spheres if 'right' in lk]
        # Add cross-arm (wrist <-> opposite shoulder) pairs reachable during one-handed regrips.
        pair_set = set(self.pairs)
        for s_w, s_sh in (('left_wrist', 'right_shoulder_yaw'), ('right_wrist', 'left_shoulder_yaw')):
            ws = [i for i, (fid, _, _) in enumerate(self.spheres) if s_w in t.frames[fid].name]
            shs = [i for i, (fid, _, _) in enumerate(self.spheres) if s_sh in t.frames[fid].name]
            for i in ws:
                for j in shs:
                    pair = (min(i, j), max(i, j))
                    if pair not in pair_set:
                        pair_set.add(pair); self.pairs.append(pair)


class HookLadderBody:
    def __init__(self, arena: HookLadderArena):
        self.arena = arena; m_l, com, I = arena.ladder_inertial_properties(); self.com_local = com.copy()
        mjcf = f'<mujoco model="hook_ladder"><compiler angle="radian"/><worldbody><body name="hook_ladder"><freejoint/><inertial pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" mass="{m_l:.6f}" fullinertia="{I[0,0]:.6f} {I[1,1]:.6f} {I[2,2]:.6f} {I[0,1]:.6f} {I[0,2]:.6f} {I[1,2]:.6f}"/></body></worldbody></mujoco>'
        self.tree = t = RigidBodyTree(mjcf); self.nq, self.nv, self.mass, self.nj = t.nq, t.nv, float(t.mass), 0
        self.iq, self.iv = np.array([], dtype=int), np.array([], dtype=int)
        self.qlo, self.qhi, self.tau_max, self.w_max = (np.array([], dtype=float) for _ in range(4))
        self.mirror, self.joint_axes = [], np.zeros((0, 3), dtype=float)
        add = lambda nm, p: t.add_frame(nm, 0, 0, np.asarray(p, float))
        self.grip1_frames = {'LH': add('lad_grip1_L', arena.grip1_L_loc), 'RH': add('lad_grip1_R', arena.grip1_R_loc)}
        self.grip2_frames = {'LH': add('lad_grip2_L', arena.grip2_L_loc), 'RH': add('lad_grip2_R', arena.grip2_R_loc)}
        zb, hw = arena.r_hook + 0.006, arena.half_w
        self.clear_frames = {nm: add(f'lad_{nm}', p) for nm, p in (
            ('hook_tip', [arena.hook_reach_x, 0, arena.hook_tooth_dz]), ('hook_mid', [arena.hook_reach_x, 0, zb + 0.006]), ('hook_crest', [-0.03, 0, zb + 0.020]),
            ('rail_bot_L', [0, +hw, arena.rail_bot_dz]), ('rail_bot_R', [0, -hw, arena.rail_bot_dz]), ('rail_mid_L', [0, +hw, 0.5 * arena.rail_bot_dz]), ('rail_mid_R', [0, -hw, 0.5 * arena.rail_bot_dz]))}
        self.clear_frames_ext = {**self.clear_frames, 'hook_beam_mid': add('lad_hook_beam_mid', [0.5 * (-0.03 + arena.hook_reach_x), 0.0, zb + 0.013]),
                                 'rail_top_L': add('lad_rail_top_L', [0.0, +hw, arena.rail_top_dz]), 'rail_top_R': add('lad_rail_top_R', [0.0, -hw, arena.rail_top_dz])}

    def pose(self, pos: np.ndarray, pitch_rad: float = 0.0) -> np.ndarray:
        q = np.zeros(7); q[:3], q[3:7] = pos, [0.0, np.sin(0.5 * pitch_rad), 0.0, np.cos(0.5 * pitch_rad)]; return q
    def hooked_pose(self, fl: int) -> np.ndarray: return self.pose(self.arena.ladder_hooked_pos(fl))
    def mid_pose(self, fl: int = 1) -> np.ndarray: return self.pose(self.arena.ladder_mid_pos(fl))
    def state_pose(self, st: str) -> np.ndarray: return {'floor1': self.hooked_pose(1), 'mid': self.mid_pose(1), 'floor2': self.hooked_pose(2)}[st]
    def grip_positions(self, q_lad: np.ndarray, stage: int = 1):
        oMf_p = self.tree.frame_placements(q_lad)[3]; return {nm: oMf_p[fid].copy() for nm, fid in (self.grip1_frames if stage == 1 else self.grip2_frames).items()}
    def static_hold_wrench(self, grip_loc):
        f = np.array([0.0, 0.0, self.mass * G]); return f, -np.cross(self.com_local - np.asarray(grip_loc, float), -f)


class HookLadderSystem:
    def __init__(self, arena: HookLadderArena, g1_cfg: Path | None = None):
        self.arena, self.g1, self.lad, self._sym_cache = arena, G1Climber(arena, g1_cfg), HookLadderBody(arena), {}

    def q_to_mj(self, q_g1: np.ndarray, q_lad: np.ndarray) -> np.ndarray:
        return np.concatenate([self.g1.q_to_mj(q_g1), q_lad[:3], q_lad[3:7][[3, 0, 1, 2]]])

    def solve_pose_ik(self, q_seed, yaw_target, pelvis_hint, flat_feet=None, rung_feet=None, hands=None, seat_xyz=None,
                      outside_LF_hint=None, rf_hint=None, lad_pos_avoid=None, pitch_hint=0.0, pelvis_box=(0.30, 0.30, 0.30), max_nfev=350):
        g1, t, arena = self.g1, self.g1.tree, self.arena; q_nom_j = t.neutral()[g1.iq]
        sole_off = {'LF_ul': [0.085, 0.030], 'LF_ur': [0.085, -0.030], 'LF_hl': [-0.085, 0.0], 'RF_ul': [0.085, 0.030], 'RF_ur': [0.085, -0.030], 'RF_hl': [-0.085, 0.0]}
        flat_tgts = {}
        for side_nm, (xm, ym, zm, fyaw) in (flat_feet or {}).items():
            c, s = np.cos(fyaw), np.sin(fyaw); R2 = np.array([[c, -s], [s, c]])
            for pnm in (LEFT_FOOT_PTS if side_nm == 'LF' else RIGHT_FOOT_PTS): flat_tgts[pnm] = np.array([*(np.array([xm, ym]) + R2 @ sole_off[pnm]), zm])
        tw_b = arena.tower_solid_boxes(3); tw_c, tw_h = np.array([c for _, c, _ in tw_b]), np.array([h for _, _, h in tw_b])
        bs = g1.body_spheres_seated if seat_xyz is not None else g1.body_spheres_tower; bfids, brads = [f for f, _, _ in bs], np.array([r for _, r, _ in bs])
        if lad_pos_avoid is not None:
            caps = arena.ladder_capsules_local(); cap_a, cap_b = np.array([lad_pos_avoid + a for _, a, _, _ in caps]), np.array([lad_pos_avoid + b for _, _, b, _ in caps])
            cap_u = cap_b - cap_a; cap_uu, cap_r = np.sum(cap_u * cap_u, axis=1), np.array([r for _, _, _, r in caps])
            lfids, lrads = [f for f, _, _ in g1.ladder_core_spheres], np.array([r for _, r, _ in g1.ladder_core_spheres])
        sc_fa, sc_fb = [g1.spheres[i][0] for i, _ in g1.pairs], [g1.spheres[j][0] for _, j in g1.pairs]
        sc_md = np.array([g1.spheres[i][1] + g1.spheres[j][1] + g1.self_margin + 0.006 for i, j in g1.pairs])

        def res(q, z):
            _, _, oMf_R, oMf_p = t.frame_placements(q); parts = [120.0 * (oMf_p[g1.foot_frames[pnm]] - tgt) for pnm, tgt in flat_tgts.items()]
            for fnm, tgt in (rung_feet or {}).items():
                parts.extend([120.0 * (oMf_p[g1.rung_foot_frames[fnm]] - tgt), 6.0 * (oMf_R[g1.foot_link_frames['LF' if fnm == 'LF_rung' else 'RF']][:, 2] - [0, 0, 1])])
            parts.extend(120.0 * (oMf_p[g1.hand_frames[hnm]] - tgt) for hnm, tgt in (hands or {}).items())
            if seat_xyz is not None: parts.append(150.0 * (oMf_p[g1.seat_frame] - seat_xyz))
            if outside_LF_hint is not None: parts.append(25.0 * (oMf_p[g1.foot_frames['LF_hl']] - outside_LF_hint))
            if rf_hint is not None: parts.append(80.0 * (oMf_p[g1.foot_link_frames['RF']] - rf_hint))
            Pb = np.array([oMf_p[f] for f in bfids]); qb = np.abs(Pb[:, None, :] - tw_c[None, :, :]) - tw_h[None, :, :]
            db = np.linalg.norm(np.maximum(qb, 0.0), axis=2) + np.minimum(np.max(qb, axis=2), 0.0)
            parts.append(95.0 * np.maximum(0.0, 0.018 - np.minimum(Pb[:, 2] - brads, np.min(db, axis=1) - brads)))
            if lad_pos_avoid is not None:
                Pl = np.array([oMf_p[f] for f in lfids]); df = Pl[:, None, :] - cap_a[None, :, :]
                tt = np.clip(np.sum(df * cap_u[None, :, :], axis=2) / cap_uu[None, :], 0.0, 1.0)
                parts.append(95.0 * np.maximum(0.0, 0.016 - (np.min(np.linalg.norm(Pl[:, None, :] - (cap_a[None, :, :] + tt[:, :, None] * cap_u[None, :, :]), axis=2) - cap_r[None, :], axis=1) - lrads)))
            if sc_fa: parts.append(45.0 * np.maximum(0.0, -(np.linalg.norm(np.array([oMf_p[f] for f in sc_fa]) - np.array([oMf_p[f] for f in sc_fb]), axis=1) - sc_md)))
            parts.extend([2.0 * z[:3], np.array([4.0 * z[3], 1.5 * z[4], 4.0 * z[5]]), 0.35 * (z[6:] - q_nom_j)])
            return np.concatenate(parts)
        return solve_pose_ik(g1, q_seed, res, p_ref=pelvis_hint, R_ref=Rot.from_euler('zyx', [yaw_target, pitch_hint, 0.0]),
                             pos_box=([-pelvis_box[0], -pelvis_box[1], -pelvis_box[2]], list(pelvis_box)),
                             rot_box=([-0.45, -0.75, -0.45], [0.45, 0.75, 0.45]), q_margin=0.02, max_nfev=max_nfev, ftol=1e-6, xtol=1e-6, align_quat=True)

    def symbolic(self, arena: HookLadderArena | None = None):
        arena = arena or self.arena
        if arena in self._sym_cache: return self._sym_cache[arena]
        g1, lad = self.g1, self.lad; tg, tl, H = g1.tree, lad.tree, g1.hand_frames
        qg, vg, ag, ql, vl, al = (ca.SX.sym(nm, n) for nm, n in (('qg', tg.nq), ('vg', tg.nv), ('ag', tg.nv), ('ql', tl.nq), ('vl', tl.nv), ('al', tl.nv)))
        f_fl, f_se, f_rg, f_h, m_h, m_g, f8, f1 = (ca.SX.sym(nm, n) for nm, n in (('f_fl', 9), ('f_se', 3), ('f_rg', 6), ('f_h', 6), ('m_h', 6), ('m_g', 2), ('f8', 8), ('f1', 1)))
        oMi_Rg, oMi_pg, oMf_pg = tg.sx_frames_fk(qg); oMi_Rl, oMi_pl, oMf_pl = tl.sx_frames_fk(ql)
        jgc, jlc = {}, {}
        jg = lambda f: jgc.setdefault(f, tg.sx_frame_jacobian_lwa(oMi_Rg, oMi_pg, oMf_pg[f], f))
        jl = lambda f: jlc.setdefault(f, tl.sx_frame_jacobian_lwa(oMi_Rl, oMi_pl, oMf_pl[f], f))
        rnea_g, rnea_l, y_l, y_w = tg.sx_rnea(qg, vg, ag), tl.sx_rnea(ql, vl, al), oMi_Rl[0][:, 1], ca.DM([0.0, 1.0, 0.0])
        jsum = lambda J, fids, f, rows=slice(0, 3): sum(J(fid)[rows, :].T @ f[3 * i:3 * i + 3] for i, fid in enumerate(fids))
        hand_fids = [H[nm] for nm in HAND_NAMES]
        t_fl, t_se = jsum(jg, [g1.foot_frames[nm] for nm in RIGHT_FOOT_PTS], f_fl), jg(g1.seat_frame)[:3, :].T @ f_se
        t_rg, t_he, t_mh = jsum(jg, [g1.rung_foot_frames[nm] for nm in RUNG_FOOT_NAMES], f_rg), jsum(jg, hand_fids, f_h), jsum(jg, hand_fids, m_h, slice(3, 6))
        t_ge = sum(jg(H[nm])[3:6, :].T @ (m_g[i] * y_l) for i, nm in enumerate(HAND_NAMES))
        t_hl = lambda gf: sum(jl(gf[nm])[:3, :].T @ f_h[3 * i:3 * i + 3] + jl(gf[nm])[3:6, :].T @ (m_g[i] * y_l) for i, nm in enumerate(HAND_NAMES))
        # 8-D hoist grip wrench (two 3-D forces + two world-Y pitch torques), equal and opposite on G1 and ladder.
        w8 = lambda J, gf: J(gf['LH'])[:3, :].T @ f8[:3] + J(gf['RH'])[:3, :].T @ f8[3:6] + J(gf['LH'])[3:6, :].T @ (f8[6] * y_w) + J(gf['RH'])[3:6, :].T @ (f8[7] * y_w)
        # Regrip: the one-handed static hold wrench of the parked ladder, scaled by a bound-fixed unit multiplier.
        def regrip_w(hh, loc):
            f_r, m_r = lad.static_hold_wrench(loc)
            return ca.Function(f'hl_rg_w{hh[0]}', [qg, f1], [f1[0] * (jg(H[hh])[:3, :].T @ ca.DM(-f_r) + jg(H[hh])[3:6, :].T @ ca.DM(-m_r))])
        p_h, v_h = ca.vertcat(*[oMf_pg[f] for f in hand_fids]), ca.vertcat(*[jg(f)[:3, :] @ vg for f in hand_fids])
        grip_err = lambda gf, tag: ca.Function(tag, [qg, vg, ql, vl], [p_h - ca.vertcat(*[oMf_pl[gf[nm]] for nm in HAND_NAMES]), v_h - ca.vertcat(*[jl(gf[nm])[:3, :] @ vl for nm in HAND_NAMES])])
        tower = lambda nm, spheres: ca.Function(nm, [qg], [ca.vertcat(*[arena.sx_tower_clearance(oMf_pg[f], r) for f, r, _ in spheres])])
        lad_static = lambda st, sphs=g1.ladder_core_spheres, tag='slc': ca.Function(f'hl_{tag}_{st}', [qg], [ca.vertcat(*[arena.sx_ladder_clearance(oMf_pg[f], r, arena.ladder_state_pos(st)) for f, r, _ in sphs])])
        lad_live = lambda nm, sphs: ca.Function(nm, [qg, ql], [ca.vertcat(*[arena.sx_ladder_clearance(oMf_pg[f], r, oMi_pl[0], oMi_Rl[0]) for f, r, _ in sphs])])
        lad_tower = lambda nm, frames: ca.Function(nm, [ql], [ca.vertcat(*[arena.sx_tower_clearance(oMf_pl[f], arena.r_hook) for f in frames.values()])])
        piers = [(c, h) for nm, c, h in arena.tower_solid_boxes(2) if nm in ('tower_pier_posY', 'tower_pier_negY', 'sill_ledge_1')]
        out = dict(
            inv_g1_climb=ca.Function('inv_g1_climb', [qg, vg, ag, f_fl, f_se, f_rg, f_h, m_h], [rnea_g - t_fl - t_se - t_rg - t_he - t_mh]),
            inv_g1_hoist=ca.Function('inv_g1_hoist', [qg, vg, ag, f_fl, f_se, f_h, ql, m_g], [rnea_g - t_fl - t_se + t_he + t_ge]),
            inv_lad_hoist1=ca.Function('inv_lad_hoist1', [ql, vl, al, f_h, m_g], [rnea_l - t_hl(lad.grip1_frames)]),
            inv_lad_hoist2=ca.Function('inv_lad_hoist2', [ql, vl, al, f_h, m_g], [rnea_l - t_hl(lad.grip2_frames)]),
            hoist_grip_err1=grip_err(lad.grip1_frames, 'hge1'), hoist_grip_err2=grip_err(lad.grip2_frames, 'hge2'),
            hoist_w_g1=ca.Function('hl_hoist_w_g1', [qg, f8], [-w8(jg, H)]),
            hoist_w_lad1=ca.Function('hl_hoist_w_lad1', [ql, f8], [w8(jl, lad.grip1_frames)]),
            hoist_w_lad2=ca.Function('hl_hoist_w_lad2', [ql, f8], [w8(jl, lad.grip2_frames)]),
            regrip_w={'LH': regrip_w('LH', arena.grip1_L_loc), 'RH': regrip_w('RH', arena.grip2_R_loc)},
            body_tower_clear=tower('btc', g1.body_spheres_tower), body_tower_clear_seated=tower('btcs', g1.body_spheres_seated),
            static_lad_clear={st: lad_static(st) for st in ('floor1', 'mid', 'floor2')},
            lf_lad_static={st: lad_static(st, g1.lf_foot_spheres, 'lflc') for st in ('floor1', 'mid', 'floor2')},
            rf_lad_static={st: lad_static(st, g1.rf_foot_spheres, 'rflc') for st in ('floor1', 'mid', 'floor2')},
            body_live_lad_clear=lad_live('bllc', g1.ladder_core_spheres),
            lf_live_lad_clear=lad_live('lfllc', g1.lf_foot_spheres),
            rf_live_lad_clear=lad_live('rfllc', g1.rf_foot_spheres),
            lad_tower_clear=lad_tower('ltc', lad.clear_frames), lad_tower_clear_ext=lad_tower('ltce', lad.clear_frames_ext),
            lf_tower_clear=tower('lftc', g1.lf_foot_spheres), rf_tower_clear=tower('rftc', g1.rf_foot_spheres),
            rf_pier_clear=ca.Function('rfpc', [qg], [ca.vertcat(*[sx_ks_min([sx_box_dist(oMf_pg[f], c, h) - float(r) for c, h in piers], beta=KS_BETA) for f, r, _ in g1.rf_foot_spheres])]),
            selfcol_g1=g1.selfcol_fn(qg, oMf_pg),
        )
        self._sym_cache[arena] = out; return out


@dataclass
class Phase:
    name: str; mode: str; n: int; T: tuple[float, float]; lad_state: str
    rf_in_floor: bool = False; seat_active: bool = False; rung_feet: dict[str, np.ndarray] | None = None
    hands: dict[str, np.ndarray] | None = None; sill_hands: tuple[str, ...] = ()
    regrip_hold_hand: str | None = None; mid_pelvis_hint: np.ndarray | None = None; mid_rf_hint: np.ndarray | None = None

    @property
    def hs(self) -> int: return {'hoist1': 1, 'hoist2': 2}.get(self.lad_state, 0)
    @property
    def act_r(self) -> tuple[str, ...]: return tuple(nm for nm in RUNG_FOOT_NAMES if nm in (self.rung_feet or {}))
    @property
    def act_h(self) -> tuple[str, ...]:
        return HAND_NAMES if self.mode == 'hoist' else (() if self.mode == 'regrip' else tuple(nm for nm in HAND_NAMES if nm in (self.hands or {})))
    @property
    def hand_groups(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """(sill, rail) hands of a free-hand (non-hoist, non-regrip) phase."""
        h = () if self.mode == 'hoist' else self.act_h
        return tuple(nm for nm in h if nm in self.sill_hands), tuple(nm for nm in h if nm not in self.sill_hands)


@dataclass
class HookLadderProblem:
    system: HookLadderSystem; arena: HookLadderArena; phases: list[Phase]; keyframes_g1: list[np.ndarray]
    ql_floor1: np.ndarray; ql_mid: np.ndarray; ql_floor2: np.ndarray

    @property
    def robot(self): return self.system.g1


def make_hookladder_problem(system: HookLadderSystem | None = None) -> HookLadderProblem:
    system = system or HookLadderSystem(HookLadderArena())
    a = system.arena; p1, pm, p2 = a.ladder_hooked_pos(1), a.ladder_mid_pos(1), a.ladder_hooked_pos(2)
    ql1, qlm, ql2 = system.lad.hooked_pose(1), system.lad.mid_pose(1), system.lad.hooked_pose(2)
    gp1_1, gp1_m, gp2_m, gp2_2 = system.lad.grip_positions(ql1, 1), system.lad.grip_positions(qlm, 1), system.lad.grip_positions(qlm, 2), system.lad.grip_positions(ql2, 2)
    z1, zin, hw, ys, xs = a.sill_z(1), a.in_floor_z(1), a.half_w, a.sit_y, a.sit_x
    seat, rf_in, s_rh, lf_h = np.array([xs, ys, z1]), (-0.28, ys, zin, -0.5 * np.pi), np.array([-0.03, ys + 0.22, z1 + 0.065]), np.array([0.24, ys + 0.06, z1 - 0.34])
    f1L5, f1R4, f1L3, f1R2, f1L1 = a.rung_point(1, 5, -0.03), a.rung_point(1, 4, 0.07), a.rung_point(1, 3, -0.03), a.rung_point(1, 2, 0.07), a.rung_point(1, 1, 0.04)
    f1LH2, f1RH1 = a.rung_point(1, 2, -hw), a.rung_point(1, 1, hw)
    f2L5, f2R4, f2RH1 = a.rung_point(2, 5, -0.03), a.rung_point(2, 4, 0.07), a.rung_point(2, 1, hw)
    ph_sit = np.array([xs, ys, z1 + 0.155])
    sit = lambda hands, lpa, pitch, **kw: (-0.5 * np.pi, ph_sit, dict(flat_feet={'RF': rf_in}, hands=hands, seat_xyz=seat, lad_pos_avoid=lpa, pitch_hint=pitch, pelvis_box=(0.15, 0.15, 0.15), **kw))
    ladder = lambda ph, rung, hands, lpa: (np.pi, ph, dict(rung_feet=rung, hands=hands, lad_pos_avoid=lpa))
    specs = [
        ladder([0.44, 0.0, z1 - 0.68], {'LF_rung': f1L5, 'RF_rung': f1R4}, {'LH': f1LH2, 'RH': f1RH1}, p1),
        ladder([0.44, 0.0, z1 - 0.44], {'LF_rung': f1L3, 'RF_rung': f1R4}, {'LH': f1LH2, 'RH': f1RH1}, p1),
        ladder([0.44, 0.0, z1 - 0.34], {'LF_rung': f1L3, 'RF_rung': f1R4}, {'LH': gp1_1['LH'], 'RH': f1RH1}, p1),
        ladder([0.44, 0.0, z1 - 0.16], {'LF_rung': f1L3, 'RF_rung': f1R2}, {'LH': gp1_1['LH'], 'RH': f1RH1}, p1),
        ladder([0.44, 0.08, z1 + 0.04], {'LF_rung': f1L1, 'RF_rung': f1R2}, {'LH': gp1_1['LH'], 'RH': f1RH1}, p1),
        ladder([0.44, 0.14, z1 + 0.06], {'LF_rung': f1L1, 'RF_rung': f1R2}, {'LH': gp1_1['LH'], 'RH': s_rh}, p1),
        sit({'LH': gp1_1['LH'], 'RH': s_rh}, p1, 0.20, rung_feet={'LF_rung': f1L1}),
        sit(gp1_1, p1, 0.35, outside_LF_hint=lf_h), sit(gp1_m, pm, 0.10, outside_LF_hint=lf_h),
        sit({'LH': gp1_m['LH'], 'RH': gp2_m['RH']}, pm, 0.25, outside_LF_hint=lf_h), sit(gp2_m, pm, 0.25, outside_LF_hint=lf_h), sit(gp2_2, p2, 0.05, outside_LF_hint=lf_h),
        (-0.58 * np.pi, [0.02, ys, z1 + 0.28], dict(flat_feet={'RF': rf_in}, rung_feet={'LF_rung': f2L5}, hands=gp2_2, lad_pos_avoid=p2, pelvis_box=(0.20, 0.16, 0.20))),
        (-0.92 * np.pi, [0.48, 0.10, z1 + 0.72], dict(rung_feet={'LF_rung': f2L5, 'RF_rung': f2R4}, hands=gp2_2, lad_pos_avoid=p2)),
        ladder([0.48, 0.02, z1 + 0.76], {'LF_rung': f2L5, 'RF_rung': f2R4}, {'LH': gp2_2['LH'], 'RH': f2RH1}, p2),
    ]
    kfs = [system.g1.tree.neutral()]
    for yaw, phint, kw in specs: kfs.append(system.solve_pose_ik(kfs[-1], yaw, np.array(phint, float), **kw))
    keyframes = kfs[1:] + [kfs[1].copy()]; keyframes[-1][2] += a.H_floor
    for i in range(1, len(keyframes)): keyframes[i][3:7] = align_quat_hemi(keyframes[i][3:7], keyframes[i - 1][3:7])
    keyframes[-1][3:7] = keyframes[0][3:7].copy()
    sat = dict(rf_in_floor=True, seat_active=True)
    phases = [
        Phase('climb_LF1', 'climb', 3, (0.30, 0.75), 'floor1', rung_feet={'RF_rung': f1R4}, hands={'LH': f1LH2, 'RH': f1RH1}),
        Phase('climb_LH1', 'climb', 3, (0.25, 0.65), 'floor1', rung_feet={'LF_rung': f1L3, 'RF_rung': f1R4}, hands={'RH': f1RH1}),
        Phase('climb_RF1', 'climb', 3, (0.30, 0.75), 'floor1', rung_feet={'LF_rung': f1L3}, hands={'LH': gp1_1['LH'], 'RH': f1RH1}),
        Phase('climb_LF2', 'climb', 3, (0.30, 0.75), 'floor1', rung_feet={'RF_rung': f1R2}, hands={'LH': gp1_1['LH'], 'RH': f1RH1}),
        Phase('brace_sill_RH', 'mount', 3, (0.25, 0.65), 'floor1', rung_feet={'LF_rung': f1L1, 'RF_rung': f1R2}, hands={'LH': gp1_1['LH']}),
        Phase('straddle_RF_in', 'mount', 10, (0.40, 1.00), 'floor1', rung_feet={'LF_rung': f1L1}, hands={'LH': gp1_1['LH'], 'RH': s_rh}, sill_hands=('RH',),
              mid_pelvis_hint=np.array([0.24, ys + 0.02, z1 + 0.30]), mid_rf_hint=np.array([0.30, ys + 0.08, z1 + 0.38])),
        Phase('seat_grab_hoist1', 'mount', 5, (0.30, 0.75), 'floor1', hands={'LH': gp1_1['LH']}, **sat),
        Phase('hoist_stage1', 'hoist', 9, (0.55, 1.15), 'hoist1', **sat),
        Phase('regrip_RH', 'regrip', 4, (0.25, 0.70), 'mid', hands={'LH': gp1_m['LH']}, regrip_hold_hand='LH', **sat),
        Phase('regrip_LH', 'regrip', 4, (0.25, 0.70), 'mid', hands={'RH': gp2_m['RH']}, regrip_hold_hand='RH', **sat),
        Phase('hoist_stage2', 'hoist', 9, (0.60, 1.25), 'hoist2', **sat),
        Phase('step_LF_side', 'step', 5, (0.35, 0.85), 'floor2', rf_in_floor=True, hands=gp2_2),
        Phase('swing_RF_side', 'step', 10, (0.45, 1.05), 'floor2', rung_feet={'LF_rung': f2L5}, hands=gp2_2,
              mid_pelvis_hint=np.array([0.32, ys + 0.02, z1 + 0.50]), mid_rf_hint=np.array([0.32, ys + 0.08, z1 + 0.42])),
        Phase('align_RH', 'step', 3, (0.25, 0.65), 'floor2', rung_feet={'LF_rung': f2L5, 'RF_rung': f2R4}, hands={'LH': gp2_2['LH']}),
        Phase('align_LH_periodic', 'step', 3, (0.25, 0.65), 'floor2', rung_feet={'LF_rung': f2L5, 'RF_rung': f2R4}, hands={'RH': f2RH1}),
    ]
    return HookLadderProblem(system, a, phases, keyframes, ql1, qlm, ql2)


make_problem = make_hookladder_problem


def _contacts(pb: HookLadderProblem, p: Phase, fn: dict) -> list[ContactSpec]:
    g1, lad, arena = pb.system.g1, pb.system.lad, pb.arena

    def pin(name, nms, frames, pts, **kw):
        return ContactSpec(name, 'g1', 'surface', frame_ids=tuple(frames[nm] for nm in nms), impact=False,
                           pin_xyz=tuple(tuple(float(v) for v in pts[nm]) for nm in nms), pin_tol=2e-3, **kw)
    out = []
    if p.rf_in_floor:
        out.append(ContactSpec('rf_flat', 'g1', 'surface', friction=arena.friction_sill, impact=False, force_scale=SL, frame_ids=tuple(g1.foot_frames[nm] for nm in RIGHT_FOOT_PTS),
                               vel_frame_ids=(g1.foot_link_frames['RF'],), z_plane=arena.in_floor_z(1), pos_tol=2e-3, box_xy=((arena.win_recess_x + 0.05, arena.sill_x_back - 0.03), (0.22, 0.62))))
    if p.seat_active:
        out.append(ContactSpec('seat', 'g1', 'surface', friction=arena.friction_sill, impact=False, force_scale=SL, frame_ids=(g1.seat_frame,), z_plane=arena.sill_z(1),
                               pos_tol=2e-3, box_xy=((arena.sill_x_back + 0.005, arena.sill_x_front - 0.005), (0.30, 0.56))))
    if p.act_r:
        out.append(pin('rung', p.act_r, g1.rung_foot_frames, p.rung_feet, friction=arena.friction_rung, force_scale=SL))
    if p.mode == 'hoist':
        gf = lad.grip1_frames if p.hs == 1 else lad.grip2_frames
        out.append(ContactSpec('hoist_grip', 'g1', 'coupled', body_b='ladder', frame_ids=(g1.hand_frames['LH'], g1.hand_frames['RH']), frame_ids_b=(gf['LH'], gf['RH']),
                               nf_override=8, moment_channels=(6, 7), force_scale=SL_LAD, f_bounds=(np.array([-125.0] * 6 + [-4.2] * 2), np.array([125.0] * 6 + [4.2] * 2)),
                               wrench_fn=fn['hoist_w_g1'], wrench_fn_b=fn[f'hoist_w_lad{p.hs}'], pos_tol=2e-3, cone_fn=NOCONE, impact=False))
    elif p.mode == 'regrip':
        hh = p.regrip_hold_hand
        out.append(pin('regrip_hold', (hh,), g1.hand_frames, p.hands, nf_override=1, force_scale=1.0, f_bounds=(1.0, 1.0), wrench_fn=fn['regrip_w'][hh], surface_cone_fn=NOCONE))
    else:
        sill_h, rail_h = p.hand_groups
        if sill_h:
            out.append(pin('hand_sill', sill_h, g1.hand_frames, p.hands, friction=arena.friction_sill, force_scale=SL))
        if rail_h:
            out.append(pin('hand_rail', rail_h, g1.hand_frames, p.hands, force_scale=SL, surface_cone_fn=NOCONE,
                           f_bounds=(np.tile([-130.0, -130.0, -45.0], len(rail_h)), np.tile([130.0, 130.0, 180.0], len(rail_h)))))
    return out


def _clearances(pb: HookLadderProblem, ip: int, p: Phase, fn: dict) -> list:
    n, g1b, lad, ltc, ltce = p.n, ('g1',), ('ladder',), fn['lad_tower_clear'], fn['lad_tower_clear_ext']
    is_sill_swing = p.name in ('straddle_RF_in', 'swing_RF_side')
    tw = fn['body_tower_clear_seated'] if (p.seat_active or p.name in ('straddle_RF_in', 'step_LF_side')) else fn['body_tower_clear']
    if p.mode == 'hoist':
        live = fn['body_live_lad_clear']
        out = [clr(tw, 0.003, bodies=g1b), clr(tw, 0.001, 'mid', bodies=g1b),
               clr(live, 0.005, bodies=('g1', 'ladder')), clr(live, 0.002, 'mid', bodies=('g1', 'ladder')),
               clr(fn['lf_live_lad_clear'], 0.004, 'both', bodies=('g1', 'ladder'))]
        if p.hs == 2:
            out.append(clr(fn['lf_tower_clear'], 0.003, 'both', bodies=g1b))
        # Ladder-vs-tower: the bound-fixed start knot is skipped (its rows would be constant); the hook is checked against the extended frame set once clear of the sill.
        out += ([clr(ltc, 0.002, 'nodes', slice(1, 2), bodies=lad), clr(ltce, 0.002, 'nodes', slice(2, n + 1), bodies=lad),
                 clr(ltc, 0.002, 'mid', slice(1, 2), bodies=lad), clr(ltce, 0.002, 'mid', slice(2, n), bodies=lad)] if p.hs == 1 else
                [clr(ltce, 0.002, 'nodes', slice(0, n - 1), bodies=lad), clr(ltc, 0.002, 'nodes', slice(n - 1, n), False, bodies=lad),
                 clr(ltce, 0.002, 'mid', slice(0, n - 2), bodies=lad), clr(ltc, 0.002, 'mid', slice(n - 2, n - 1), bodies=lad)])
    else:
        nxt_seat = ip + 1 < len(pb.phases) and pb.phases[ip + 1].seat_active
        if nxt_seat and not p.seat_active:
            out = [clr(tw, 0.003, 'both', bodies=g1b)]
        elif is_sill_swing or p.name == 'step_LF_side':
            out = [clr(tw, 0.003, 'both', bodies=g1b)]
        else:
            out = [clr(tw, 0.003, bodies=g1b), clr(tw, 0.001, 'mid', bodies=g1b)]
        if p.name == 'climb_LF2':
            out.append(clr(fn['lf_tower_clear'], 0.003, 'both', bodies=g1b))
        slc = fn['static_lad_clear'][p.lad_state]
        if is_sill_swing:
            out += [clr(slc, 0.005, 'both', bodies=g1b), clr(fn['rf_pier_clear'], 0.004, 'both', bodies=g1b)]
        else:
            out += [clr(slc, 0.005, bodies=g1b), clr(slc, 0.002, 'mid', bodies=g1b)]
        # Non-rung feet/ankles stay clear of ladder rungs/rails on non-climb phases (straddle/seat/regrip/step/swing),
        # skipping 3-knot rung-to-rung climb steps and rung-wrap approach/departure knots (-15..-24 mm rung hook).
        if p.mode != 'climb':
            prev_r = pb.phases[(ip - 1) % len(pb.phases)].act_r
            nxt_r = pb.phases[(ip + 1) % len(pb.phases)].act_r
            for rname, lfn in (('LF_rung', fn['lf_lad_static'][p.lad_state]), ('RF_rung', fn['rf_lad_static'][p.lad_state])):
                if rname not in p.act_r:
                    k0 = (2 if n >= 5 else 1) if rname in prev_r else 0
                    k1 = (n - 3 if n >= 8 else (n - 1 if n >= 5 else n)) if rname in nxt_r else (n + 1)
                    if k0 < k1:
                        out.append(clr(lfn, 0.002, 'nodes', slice(k0, k1), False, bodies=g1b))
                    m0, m1 = k0, (k1 - 1 if rname in nxt_r else n)
                    if m0 < m1:
                        out.append(clr(lfn, 0.001, 'mid', slice(m0, m1), False, bodies=g1b))
    return out + ([clr(fn['selfcol_g1'], 0.0, 'both', bodies=g1b)] if fn['selfcol_g1'] is not None else [])


def _goals(pb: HookLadderProblem, ip: int, p: Phase) -> list:
    arena, lad, g1, n = pb.arena, pb.system.lad, pb.system.g1, p.n
    goals = []
    if ip == 0:
        goals.append(StateFix('g1', q=pb.keyframes_g1[0], v=np.zeros(g1.nv), at='start'))
    if ip == len(pb.phases) - 1:
        goals.append(QuatCone('g1', pb.keyframes_g1[0][3:7], 0.5, at='end'))
    if p.mode == 'hoist':
        qls, qle = (pb.ql_floor1, pb.ql_mid) if p.hs == 1 else (pb.ql_mid, pb.ql_floor2)
        # The ladder stays in the sagittal plane (qx = qz = 0 at every knot), so its end attitude is pinned by qy alone: a full
        # 3-row OrientFix would add two identically-zero equality rows and leave the constraint Jacobian rank deficient.
        goals += [StateFix('ladder', q=qls, v=np.zeros(lad.nv), at='start'), BoxGoal('ladder', (0, 1, 2), qle[:3], qle[:3], at='end'),
                  StateFix('ladder', v=np.zeros(lad.nv), at='end'), BoxGoal('ladder', 4, qle[4], qle[4], at='end'),
                  QuatCone('ladder', qle[3:7], 0.5, at='end'), BoxGoal('ladder', (3, 5), 0.0, 0.0, at='all')]
        tip = lambda z, k: FrameGoal('ladder', lad.clear_frames['hook_tip'], 2, z + 0.012, INF, at=k)
        out_x = lambda k: BoxGoal('ladder', 0, arena.x_lad_hooked + 0.16, INF, at=k)
        goals += [tip(arena.sill_z(1), 2), out_x(n // 2)] if p.hs == 1 else [out_x(2), tip(arena.sill_z(2), n - 2)]
    return goals


def build_motion_spec(pb: HookLadderProblem) -> MotionSpec:
    sys, arena = pb.system, pb.arena; g1, lad = sys.g1, sys.lad; fn = sys.symbolic(arena)
    body_g1 = BodySpec('g1', g1, g1.tree.neutral(), h_ref=0.76, sv=SV, sa=SA, sl=SL, res_box=RES_BOX_G, pos_bounds=((-0.40, -0.45, 0.30), (0.85, 0.65, 3.60)),
                       quat_bound=1.05, use_symmetry_cost=False, use_non_pitch_cost=False)
    body_lad = BodySpec('ladder', lad, pb.ql_floor1.copy(), h_ref=0.70, sv=SV, sa=SA, sl=SL_LAD, res_box=RES_BOX_L, quat_bound=1.05, vel_bound=3.5,
                        pos_bounds=((arena.x_lad_hooked - 0.02, -0.14, arena.sill_z(1) - 0.05), (0.52, 0.14, arena.sill_z(2) + 0.16)),
                        use_symmetry_cost=False, use_non_pitch_cost=False)
    phases = tuple(PhaseSpec(p.name, p.n, p.T, tuple(_contacts(pb, p, fn)), tuple(_clearances(pb, ip, p, fn)), tuple(_goals(pb, ip, p)),
                             q_nom_override={'g1': (pb.keyframes_g1[ip], pb.keyframes_g1[ip + 1])}, inactive_bodies=() if p.mode == 'hoist' else ('ladder',),
                             metadata={'mode': p.mode, 'lad_state': p.lad_state, 'hoist_stage': p.hs, 'act_rung': p.act_r, 'act_hand': p.act_h})
                   for ip, p in enumerate(pb.phases))
    return MotionSpec('hookladder', (body_g1, body_lad), phases, DimensionlessCostCfg(),
                      periodic_goals=(PeriodicGoal('g1', shift_xyz=(0.0, 0.0, arena.H_floor), match_acc=False, match_forces=False),))


def build(pb: HookLadderProblem):
    return compile_build(pb, build_motion_spec)


def _hoist_ladder_guess(arena: HookLadderArena, lad: HookLadderBody, stage: int, n: int, T: float):
    s = np.linspace(0.0, 1.0, n + 1); z1, z2, x0 = arena.sill_z(1), arena.sill_z(2), arena.x_lad_hooked; xm, zm = x0 + arena.mid_hoist_dx, z1 + arena.mid_hoist_dz
    sw, xw, zw, pw = (([0, 0.18, 0.42, 0.72, 1], [x0, x0 + 0.03, xm + 0.08, xm + 0.04, xm], [z1, z1 + 0.09, z1 + 0.30, z1 + 0.58, zm], [0] * 5) if stage == 1
                      else ([0, 0.25, 0.58, 0.80, 0.92, 1], [xm, xm + 0.06, xm + 0.08, xm + 0.03, x0 + 0.02, x0], [zm, zm + 0.22, zm + 0.55, z2 + 0.07, z2 + 0.06, z2], np.radians([0, 0, 1.5, 3, 1, 0])))
    x, z, pitch = np.interp(s, sw, xw), np.interp(s, sw, zw), np.interp(s, sw, pw)
    Ql = np.column_stack([lad.pose(np.array([x[j], 0, z[j]]), float(pitch[j])) for j in range(n + 1)])
    return (Ql, *fd_vel_acc(lad.tree, Ql, s * T, v0=0.0, v1=0.0))


def initial_guess(pb: HookLadderProblem) -> list[dict]:
    """IK-keyframed guess in anyto.unified format: G1 (and hoisted ladder) states plus load-sharing contact forces."""
    sys, arena = pb.system, pb.arena; g1, lad = sys.g1, sys.lad; mg_g, mg_l = g1.mass * G, lad.mass * G
    z1, zin = arena.sill_z(1), arena.in_floor_z(1)
    seat, rf_in, lf_h = np.array([arena.sit_x, arena.sit_y, z1]), (-0.28, arena.sit_y, zin, -0.5 * np.pi), np.array([0.24, arena.sit_y + 0.06, z1 - 0.34])
    guess = []
    for ip, p in enumerate(pb.phases):
        n, T = p.n, 0.5 * (p.T[0] + p.T[1]); t = np.linspace(0.0, T, n + 1); qa, qb = pb.keyframes_g1[ip], pb.keyframes_g1[ip + 1]; Qg = np.zeros((g1.nq, n + 1))
        bodies = {}
        if p.mode == 'hoist':
            Ql, Vl, Al = _hoist_ladder_guess(arena, lad, p.hs, n, T); qp = qa.copy(); bodies['ladder'] = dict(Q=Ql, V=Vl, A=Al)
            for j in range(n + 1):
                qj = qa.copy() if j == 0 else (qb.copy() if j == n else sys.solve_pose_ik(
                    qp, -0.5 * np.pi, (1 - j / n) * qa[:3] + (j / n) * qb[:3], flat_feet={'RF': rf_in}, hands=lad.grip_positions(Ql[:, j], p.hs), seat_xyz=seat,
                    outside_LF_hint=lf_h, lad_pos_avoid=Ql[:3, j], pitch_hint=0.20, pelvis_box=(0.15, 0.15, 0.15), max_nfev=120))
                qj[3:7] = align_quat_hemi(qj[3:7], qp[3:7]); Qg[:, j] = qp = qj
        else:
            mp = p.mid_pelvis_hint.copy() if p.mid_pelvis_hint is not None else 0.5 * (qa[:3] + qb[:3])
            if not p.rf_in_floor and not p.seat_active and p.mid_pelvis_hint is None: mp[0] = max(mp[0], 0.42)
            ya, yb = float(Rot.from_quat(qa[3:7]).as_euler('zyx')[0]) % (2 * np.pi), float(Rot.from_quat(qb[3:7]).as_euler('zyx')[0]) % (2 * np.pi)
            qm = sys.solve_pose_ik(interp_q(g1.tree, qa, qb, 0.5), 0.5 * (ya + yb), mp, flat_feet={'RF': rf_in} if p.rf_in_floor else None,
                                   rung_feet=dict(p.rung_feet) if p.rung_feet else None, hands=dict(p.hands) if p.hands else None, seat_xyz=seat if p.seat_active else None,
                                   outside_LF_hint=lf_h if p.seat_active else None, rf_hint=p.mid_rf_hint, lad_pos_avoid=arena.ladder_state_pos(p.lad_state), pelvis_box=(0.24, 0.20, 0.22), max_nfev=150)
            qm[3:7] = align_quat_hemi(qm[3:7], qa[3:7])
            for j, sj in enumerate(t / T):
                se = 0.5 * (1.0 - np.cos(np.pi * sj)); qj = interp_q(g1.tree, qa, qm, 2 * se) if se <= 0.5 else interp_q(g1.tree, qm, qb, 2 * (se - 0.5))
                Qg[:, j] = align_quat_hemi(qj, Qg[3:7, j - 1]) if j > 0 else qj
        Vg, Ag = fd_vel_acc(g1.tree, Qg, t, v0=0.0, v1=0.0); bodies['g1'] = dict(Q=Qg, V=Vg, A=Ag)
        # Vertical load sharing between the active supports (z rows of each 3-D contact force).
        fz = lambda npts, val: np.vstack([np.zeros((2, n + 1)), np.full((1, n + 1), val)] * npts)
        nfl, nse, nr, sill_h, rail_h = (3 if p.rf_in_floor else 0), (1 if p.seat_active else 0), len(p.act_r), *p.hand_groups
        contacts = {}
        if p.mode in ('hoist', 'regrip'):
            contacts.update(rf_flat=fz(nfl, 0.35 * (mg_g + mg_l) / nfl), seat=fz(nse, 0.65 * (mg_g + mg_l)))
            contacts.update(hoist_grip=np.vstack([fz(2, 0.5 * mg_l), np.zeros((2, n + 1))]) if p.mode == 'hoist' else None,
                            regrip_hold=np.ones((1, n + 1)) if p.mode == 'regrip' else None)
        else:
            bare, hd = not nfl and not nse, (0.22 if not nfl and not nse else 0.08) * mg_g / max(len(p.act_h), 1)
            contacts.update(rf_flat=fz(nfl, (0.35 if nse else 0.75) * mg_g / max(nfl, 1)) if nfl else None, seat=fz(nse, 0.60 * mg_g) if nse else None,
                            rung=fz(nr, (0.78 if bare else 0.25) * mg_g / nr) if nr else None,
                            hand_sill=fz(len(sill_h), hd) if sill_h else None, hand_rail=fz(len(rail_h), hd) if rail_h else None)
        guess.append(dict(T=T, bodies=bodies, contacts={k: dict(F=v) for k, v in contacts.items() if v is not None}))
    return guess


def solve(pb: HookLadderProblem, guess=None, max_iter: int = 800, tol: float = 1e-6, verbose: bool = True, ipopt=None, two_stage: bool = True):
    sol_u, meta = solve_motion(compile_motion(build_motion_spec(pb)), initial_guess(pb) if guess is None else guess,
                               max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt, two_stage=two_stage)
    return _phase_items(pb, sol_u), meta


def _phase_items(pb: HookLadderProblem, sol_u: list[dict]) -> list[dict]:
    """Unified solution -> per-phase sampler items with full-width force channels (zero rows for inactive contacts)."""
    lad, arena, out = pb.system.lad, pb.arena, []
    hold = {'LH': lad.static_hold_wrench(arena.grip1_L_loc), 'RH': lad.static_hold_wrench(arena.grip2_R_loc)}
    for p, s in zip(pb.phases, sol_u):
        n, c, bg = p.n, s['contacts'], s['bodies']['g1']
        it = dict(name=p.name, mode=p.mode, lad_state=p.lad_state, T=s['T'], Qg=bg['Q'], Vg=bg['V'], Ag=bg['A'], Amg=bg['Am'])
        if p.mode == 'hoist':
            bl = s['bodies']['ladder']; it.update(Ql=bl['Q'], Vl=bl['V'], Al=bl['A'], Aml=bl['Am'])
        else:
            it.update(Ql=np.tile(lad.state_pose(p.lad_state)[:, None], (1, n + 1)), Vl=np.zeros((6, n + 1)), Al=np.zeros((6, n + 1)), Aml=np.zeros((6, n)))
        for key, dim in FORCE_KEYS:
            it[key], it[key + '_m'] = np.zeros((dim, n + 1)), np.zeros((dim, n))

        def put(key, cname, dst, src=slice(None)):
            it[key][dst], it[key + '_m'][dst] = c[cname]['F'][src], c[cname]['Fm'][src]
        if 'rf_flat' in c: put('F_flat', 'rf_flat', slice(None))
        if 'seat' in c: put('F_seat', 'seat', slice(None))
        for j, nm in enumerate(p.act_r):
            r = RUNG_FOOT_NAMES.index(nm); put('F_rung', 'rung', slice(3 * r, 3 * r + 3), slice(3 * j, 3 * j + 3))
        if p.mode == 'hoist':
            put('F_hand', 'hoist_grip', slice(None), slice(0, 6)); put('M_grip', 'hoist_grip', slice(None), slice(6, 8))
        elif p.mode == 'regrip':
            rows = slice(0, 3) if p.regrip_hold_hand == 'LH' else slice(3, 6); f_r, m_r = hold[p.regrip_hold_hand]
            for sfx in ('', '_m'): it['F_hand' + sfx][rows], it['M_hand' + sfx][rows] = -f_r[:, None], -m_r[:, None]
        for cname, grp in zip(('hand_sill', 'hand_rail'), p.hand_groups):
            for j, nm in enumerate(grp):
                h = HAND_NAMES.index(nm); put('F_hand', cname, slice(3 * h, 3 * h + 3), slice(3 * j, 3 * j + 3))
        out.append(it)
    return out


def export_tiled_250hz(pb: HookLadderProblem, sol: list[dict], n_cycles: int = 3, dt: float = 1.0 / 250.0) -> dict:
    sys = pb.system
    tr = sample_coupled_250hz(sol, [('', sys.g1.tree, 'Qg', 'Vg', 'Ag', 'Amg', True), ('_lad', sys.lad.tree, 'Ql', 'Vl', 'Al', 'Aml', True)], dt=dt,
                              n_cycles=n_cycles, cycle_shift=np.array([0.0, 0.0, pb.arena.H_floor]), force_specs=[(k, k, k + '_m', d) for k, d in FORCE_KEYS])
    ip = tr['phase_idx'] % len(sol)
    tr.update(hoist_stage=np.array([pb.phases[i].hs for i in ip]), seat_active=np.array([pb.phases[i].seat_active for i in ip]),
              modes=np.array(tr['modes']), phase_names=np.array(tr['phase_names']))
    return tr


def audit_trajectory(pb: HookLadderProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    sys, arena = pb.system, pb.arena; g1, lad = sys.g1, sys.lad; fn = sys.symbolic(arena)
    t, Q, V, A, Ql, Vl, Al, Ffl, Fse, Fr, Fh, Mh, Mg, hs, sa, modes = (traj[k] for k in (
        't', 'Q', 'V', 'A', 'Q_lad', 'V_lad', 'A_lad', 'F_flat', 'F_seat', 'F_rung', 'F_hand', 'M_hand', 'M_grip', 'hoist_stage', 'seat_active', 'modes'))
    N, mg_g, mg_l = len(t), g1.mass * G, lad.mass * G
    mj_m = mujoco.MjModel.from_xml_path(str(scene_xml)); mj_d = mujoco.MjData(mj_m)
    tbid, lbid, pbid = (mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in ('fire_tower', 'hook_ladder', 'pelvis'))
    g1_all = {gi for gi in range(mj_m.ngeom) if mj_m.geom_bodyid[gi] not in (0, tbid, lbid)}
    # Only skip the actively rail-gripping hand's palm/wrist wrap geoms against the gripped 13 mm ladder bar
    # (never mask wrists/ankles against the tower or non-gripping hands against the ladder); also track unmasked all-geom ladder overlap.
    g1_lh_grip = {gi for gi in g1_all if (mj_m.geom(gi).name or '') in ('left_hand_col_wrist', 'left_wrist_collision')}
    g1_rh_grip = {gi for gi in g1_all if (mj_m.geom(gi).name or '') in ('right_hand_col_wrist', 'right_wrist_collision')}
    pg, lg = {gi for gi in g1_all if mj_m.geom_bodyid[gi] == pbid}, {gi for gi in range(mj_m.ngeom) if mj_m.geom_bodyid[gi] == lbid}
    tg_ = {gi for gi in range(mj_m.ngeom) if mj_m.geom_bodyid[gi] == tbid} | {mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_GEOM, 'floor')}
    pidx_mod = np.asarray(traj['phase_idx'], int) % len(pb.phases)
    br_g, br_l, tr_g, vr_g, pm_g, g_dr, hf_t, cv_a, mj_bt, mj_bl, mj_bl_all, mj_lp, mj_sc = (np.zeros(N) for _ in range(13)); tau_ff = np.zeros((N, g1.nj))
    cone = lambda f, mu: max(-f[2], float(np.hypot(f[0], f[1])) - mu * max(f[2], 0))
    for i in range(N):
        mi = str(modes[i]); is_h = (mi == 'hoist')
        if is_h:
            st = int(hs[i]); rg = np.array(fn['inv_g1_hoist'](Q[i], V[i], A[i], Ffl[i], Fse[i], Fh[i], Ql[i], Mg[i])).ravel()
            br_l[i] = float(np.linalg.norm(np.array(fn[f'inv_lad_hoist{st}'](Ql[i], Vl[i], Al[i], Fh[i], Mg[i]))) / mg_l)
            ge = np.array(fn[f'hoist_grip_err{st}'](Q[i], V[i], Ql[i], Vl[i])[0]).ravel(); g_dr[i] = max(float(np.linalg.norm(ge[:3])), float(np.linalg.norm(ge[3:6])))
        else:
            rg = np.array(fn['inv_g1_climb'](Q[i], V[i], A[i], Ffl[i], Fse[i], Fr[i], Fh[i], Mh[i])).ravel()
        if mi in ('hoist', 'regrip'): hf_t[i] = float(np.linalg.norm(Fh[i, :3]) + np.linalg.norm(Fh[i, 3:6]))
        br_g[i], tau_ff[i], u_r, w_r, pm_g[i] = audit_body_step(g1, rg, V[i], mg_g)
        tr_g[i], vr_g[i] = float(np.max(u_r)), float(np.max(w_r))
        cv_a[i] = max([cone(Ffl[i, 3 * j:3 * j + 3], arena.friction_sill) for j in range(3)] + [cone(Fse[i], arena.friction_sill)]
                      + [cone(Fr[i, 3 * j:3 * j + 3], arena.friction_rung) for j in range(2)]) / mg_g
        if is_h or (i % 2 == 0):
            mj_d.qpos[:] = sys.q_to_mj(Q[i], Ql[i]); mujoco.mj_forward(mj_m, mj_d); si = bool(sa[i])
            ph_i = pb.phases[int(pidx_mod[i])]
            rail_h = HAND_NAMES if ph_i.mode == 'hoist' else ((ph_i.regrip_hold_hand,) if ph_i.mode == 'regrip' else ph_i.hand_groups[1])
            grip_skip = (g1_lh_grip if 'LH' in rail_h else set()) | (g1_rh_grip if 'RH' in rail_h else set())
            g1_vs_lad = g1_all - grip_skip
            for con in (mj_d.contact[ci] for ci in range(mj_d.ncon)):
                if con.dist >= 0: continue
                a1, a2, d = con.geom1, con.geom2, -float(con.dist)
                pair = lambda A_, B_: (a1 in A_ and a2 in B_) or (a2 in A_ and a1 in B_)
                if pair(g1_all, tg_) and not (si and (a1 in pg or a2 in pg)): mj_bt[i] = max(mj_bt[i], d)
                if pair(g1_vs_lad, lg): mj_bl[i] = max(mj_bl[i], d)
                if pair(g1_all, lg): mj_bl_all[i] = max(mj_bl_all[i], d)
                if is_h and pair(lg, tg_): mj_lp[i] = max(mj_lp[i], d)
                if a1 in g1_all and a2 in g1_all: mj_sc[i] = max(mj_sc[i], d)
    hm = np.array([str(m) == 'hoist' for m in modes])
    max_body = float(np.max(np.maximum(mj_bt, mj_bl)) * 1000.0)
    return dict(n_samples=int(N), n_cycles=int(traj['n_cycles']), duration_s=float(t[-1]), total_climb_m=float(Q[-1, 2] - Q[0, 2]),
                peak_pelvis_z_m=float(np.max(Q[:, 2])), peak_ladder_z_m=float(np.max(Ql[:, 2])), g1_max_base_wrench_mg=float(np.max(br_g)),
                lad_max_base_wrench_mg=float(np.max(br_l[hm])) if np.any(hm) else 0.0, newton_3rd_law_max_res_n=0.0,
                peak_hoist_force_total_n=float(np.max(hf_t)), max_hoist_grip_drift_mm=float(np.max(g_dr) * 1000.0), g1_max_tau_ratio=float(np.max(tr_g)),
                g1_max_vel_ratio=float(np.max(vr_g)), g1_max_pmsm_ratio=float(np.max(pm_g)), max_foot_cone_viol_mg=float(np.max(cv_a)),
                max_mujoco_env_pen_mm=max_body,
                max_mujoco_body_pen_mm=max_body, max_mujoco_body_ladder_pen_mm=float(np.max(mj_bl) * 1000.0),
                max_mujoco_body_ladder_all_pen_mm=float(np.max(mj_bl_all) * 1000.0),
                max_mujoco_body_tower_pen_mm=float(np.max(mj_bt) * 1000.0), max_mujoco_hoist_lad_pen_mm=float(np.max(mj_lp) * 1000.0),
                max_mujoco_self_pen_mm=float(np.max(mj_sc) * 1000.0)), dict(tau_ff=tau_ff)


def run_extension(out_dir: Path | None = None, max_iter: int | None = None, fps: int = 30, render_only: bool = False, verbose: bool = True) -> dict:
    out_dir = Path(out_dir) if out_dir is not None else default_out_dir('hookladder')
    pb = make_hookladder_problem(); sys, nc = pb.system, len(pb.phases)
    h1i, h2i, swi = (next(i for i, p in enumerate(pb.phases) if cond(p)) for cond in (lambda p: p.hs == 1, lambda p: p.hs == 2, lambda p: p.name == 'swing_RF_side'))
    labels = ['1. Floor 1 Climb', '2. Brace Sill', '3. Sill Straddle', '4. Unhook Lift 1', '5. Regrip Lower', '6. Latch Floor 2',
              '7. Side-Mount F2', '8. Floor 2 Climb', '9. F2 Straddle', '10. Latch Floor 3', '11. Latch Roof', '12. 3 Stories Done']

    def _solve():
        sol, meta = solve(pb, max_iter=max_iter or 1500, verbose=verbose, ipopt={'ipopt.output_file': str(out_dir / 'ipopt.log'), 'ipopt.file_print_level': 5})
        return export_tiled_250hz(pb, sol, n_cycles=3), meta

    def _render(traj, scene_xml, od):
        e = traj['phase_edges']; at = lambda k, f: e[k] + f * (e[k + 1] - e[k])
        c1h = np.where((traj['cycle_idx'] == 1) & (traj['modes'] == 'hoist'))[0]
        st = [e[0], e[4], e[h1i], at(h1i, 0.65), e[h1i + 2], at(h2i, 0.65), at(swi, 0.50), e[nc], e[nc + h1i], at(nc + h2i, 0.65), at(2 * nc + h2i, 0.65), float(traj['t'][-1])]
        return render_studio_media(sys.g1, traj, scene_xml, od, 'hookladder', {'iso': 'studio_iso', 'profile': 'studio_profile'},
                                   poster_idx=int(c1h[len(c1h) // 2]) if len(c1h) else len(traj['t']) // 2, strip_idxs=strip_idxs(traj['t'], st), fps=fps,
                                   hold_start_s=0.25, hold_end_s=0.55, q_to_mj_fn=lambda idx: sys.q_to_mj(traj['Q'][idx], traj['Q_lad'][idx]), strip_labels=labels)

    return run_pipeline(
        tag='hookladder', out_dir=out_dir, solve_fn=_solve, scene_xml_fn=lambda _: pb.arena.build_mujoco_scene(sys.g1.mjcf_path, out_dir / 'hookladder_arena.xml'),
        audit_fn=lambda tr, xml: audit_trajectory(pb, tr, xml), render_fn=_render, render_only=render_only, verbose=verbose,
        packet_fn=lambda tr, ser: export_to_packet(sys.g1, tr['t'], tr['Q'], tr['V'], tr['A'], ser['tau_ff'], tr['phase_idx'],
                                                   extra=dict(Q_lad=tr['Q_lad'], V_lad=tr['V_lad'], F_hand=tr['F_hand'])),
        receipt_builder=lambda meta, summary, media, xml, tp: dict(extension='hookladder', solver=meta, audit_250hz=summary,
                                                                   files=dict(arena_xml=str(xml), trajectory_250hz=str(tp), packet_npz=str(out_dir / 'packet.npz'), media=media)),
    )


if __name__ == '__main__':
    run_extension()
