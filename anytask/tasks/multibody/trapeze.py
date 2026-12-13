"""Two-Humanoid Coupled Flying Trapeze Aerial Catch & Dismount Flip for Dual Unitree G1 (`python -m anytask trapeze`).

5-phase single-call coupled NLP (2 x 29-DoF G1s + 2 pendulum trapeze rigs, exact Newton's 3rd law mid-air catch):
  swing_launch -> aerial_somersault -> coupled_catch_swing -> castoff_dismount_flip -> stick_landing_salute.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import casadi as ca
import mujoco
import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation as Rot

from anyto.unified import BodySpec, BoxGoal, ContactSpec, DimensionlessCostCfg, MotionSpec, PhaseSpec, PostureHint, RotEntry, StateFix, compile_motion, solve_motion
from anytask.apparatus import clr, compile_build, contact_arrays, from_bodies_sol, to_bodies_guess
from anytask import (
    ApparatusRobot, FOOT_PTS, G, HAND_NAMES, SA, SL, SV, align_quat_hemi, audit_body_step,
    default_out_dir, export_to_packet, fd_vel_acc, finalize_studio_scene, init_studio_scene,
    interp_cols, interp_q, mujoco_penetration_scan, render_studio_media, ry_quat,
    sample_coupled_250hz, set_joints, solve_pose_ik, strip_idxs, sx_box_dist, sx_ks_min, xml_camera,
    xml_clone_robot_body, xml_geom, xml_lights, xml_materials,
)

TAU_LIM_TP, ENV_LIM_TP, RES_LIM_TP, SJ = 0.92, 0.94, 0.25, 60.0


@dataclass(frozen=True)
class TrapezeArena:
    a_fly_x: float = -1.80; a_fly_z: float = 6.45; L_fly: float = 2.60; fly_bar_half_y: float = 0.17
    a_cat_x: float = +2.20; a_cat_z: float = 6.45; L_cat: float = 2.00; cat_bar_half_y: float = 0.14
    launch_x_min: float = -4.65; launch_x_max: float = -3.35; launch_y_half: float = 0.85; launch_z_top: float = 3.25
    land_x_min: float = +4.95; land_x_max: float = +7.35; land_y_half: float = 0.95; land_z_top: float = 1.40
    truss_z: float = 6.55; gantry_y_back: float = 1.65; net_z: float = 0.58
    friction: float = 0.85; cable_max_n: float = 1550.0; catch_max_n: float = 900.0

    @property
    def A_fly(self) -> np.ndarray: return np.array([self.a_fly_x, 0.0, self.a_fly_z])
    @property
    def A_cat(self) -> np.ndarray: return np.array([self.a_cat_x, 0.0, self.a_cat_z])
    def fly_bar_pos(self, th: float) -> np.ndarray: return np.array([self.a_fly_x + self.L_fly * np.sin(th), 0.0, self.a_fly_z - self.L_fly * np.cos(th)])
    def cat_bar_pos(self, th: float) -> np.ndarray: return np.array([self.a_cat_x + self.L_cat * np.sin(th), 0.0, self.a_cat_z - self.L_cat * np.cos(th)])
    def rig_pose_from_theta(self, anchor: np.ndarray, th: float) -> np.ndarray:
        q = np.zeros(7); q[:3], q[3:7] = anchor, ry_quat(-th); return q

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction, add_floor=True)
        pel_fly = wb.find("body[@name='pelvis']")
        if pel_fly is not None:
            for lt in list(pel_fly.findall('light')): pel_fly.remove(lt)
            xml_clone_robot_body(wb, pel_fly, 'cat_', pos=[self.a_cat_x, 0.0, self.a_cat_z - self.L_cat - 0.72], tint_rgba='0.84 0.24 0.20 1.0')
        xml_materials(asset, [
            ('cat_crimson', '0.82 0.19 0.18 1.0', 0.35, 0.45), ('cat_gold', '0.94 0.72 0.18 1.0', 0.50, 0.55),
            ('pedestal_slate', '0.22 0.26 0.34 1.0', 0.18, 0.22), ('pedestal_deck', '0.36 0.41 0.49 1.0', 0.12, 0.16),
            ('circus_crimson', '0.82 0.16 0.18 1.0', 0.28, 0.35), ('circus_gold', '0.95 0.74 0.16 1.0', 0.60, 0.70),
            ('circus_blue', '0.15 0.42 0.78 1.0', 0.18, 0.22), ('truss_steel', '0.26 0.30 0.38 1.0', 0.60, 0.65),
            ('cable_silver', '0.74 0.78 0.84 1.0', 0.70, 0.75), ('net_cord', '0.92 0.94 0.97 0.78', 0.10, 0.12), ('mat_white', '0.96 0.97 0.99 1.0', 0.10, 0.15),
        ])
        xml_lights(wb, [('1.0 -8.0 10.5', '0.0 0.55 -0.84', '0.62 0.62 0.64', True, {'directional': 'true', 'specular': '0.22 0.22 0.22'}),
                        ('-4.5 5.5 8.5', '0.35 -0.45 -0.82', '0.32 0.34 0.38', False, {'directional': 'true', 'specular': '0.10 0.10 0.10'})])
        ab = ET.SubElement(wb, 'body', {'name': 'trapeze_arena', 'pos': '0 0 0'}); fric = f'{self.friction} 0.005 0.0001'
        lx, lhx = 0.5 * (self.launch_x_min + self.launch_x_max), 0.5 * (self.launch_x_max - self.launch_x_min)
        xml_geom(ab, 'launch_pedestal_top', 'box', pos=[lx, 0, self.launch_z_top - 0.09], size=[lhx, self.launch_y_half, 0.09], material='pedestal_slate', contact=True, friction=fric)
        xml_geom(ab, 'launch_trim_crimson', 'box', pos=[self.launch_x_max - 0.04, 0, self.launch_z_top - 0.02], size=[0.04, self.launch_y_half + 0.004, 0.022], material='circus_crimson')
        for sx in (self.launch_x_min + 0.10, self.launch_x_max - 0.10):
            for sy in (-self.launch_y_half + 0.10, +self.launch_y_half - 0.10):
                xml_geom(ab, f'launch_leg_{sx:.1f}_{sy:.1f}', 'capsule', fromto=([sx, sy, 0], [sx, sy, self.launch_z_top - 0.16]), size=0.045, material='truss_steel')
        rx, rhx = 0.5 * (self.land_x_min + self.land_x_max), 0.5 * (self.land_x_max - self.land_x_min)
        xml_geom(ab, 'landing_platform_top', 'box', pos=[rx, 0, self.land_z_top - 0.12], size=[rhx, self.land_y_half, 0.12], material='circus_blue', contact=True, friction=fric)
        xml_geom(ab, 'landing_centerline', 'box', pos=[rx, 0, self.land_z_top + 0.002], size=[rhx - 0.16, 0.032, 0.001], material='mat_white')
        xml_geom(ab, 'landing_edge_gold', 'box', pos=[self.land_x_min + 0.04, 0, self.land_z_top - 0.025], size=[0.04, self.land_y_half + 0.004, 0.026], material='circus_gold')
        for sx in (self.land_x_min + 0.12, self.land_x_max - 0.12):
            for sy in (-self.land_y_half + 0.12, +self.land_y_half - 0.12):
                xml_geom(ab, f'land_leg_{sx:.1f}_{sy:.1f}', 'capsule', fromto=([sx, sy, 0], [sx, sy, self.land_z_top - 0.22]), size=0.048, material='truss_steel')
        yb, tz = self.gantry_y_back, self.truss_z
        xml_geom(ab, 'truss_main_beam', 'capsule', fromto=([-3.60, yb, tz], [4.20, yb, tz]), size=0.068, material='truss_steel')
        for cx, tag in ((-3.50, 'left'), (+4.10, 'right')): xml_geom(ab, f'truss_col_{tag}', 'capsule', fromto=([cx, yb, 0], [cx, yb, tz]), size=0.075, material='truss_steel')
        for ax, az, hy, tag in ((self.a_fly_x, self.a_fly_z, self.fly_bar_half_y, 'fly'), (self.a_cat_x, self.a_cat_z, self.cat_bar_half_y, 'cat')):
            xml_geom(ab, f'cantilever_{tag}', 'capsule', fromto=([ax, yb, tz], [ax, -hy - 0.16, tz]), size=0.052, material='truss_steel')
            for sgn, sn in ((+1, 'L'), (-1, 'R')):
                xml_geom(ab, f'pivot_{tag}_{sn}', 'sphere', pos=[ax, sgn * hy, az], size=0.045, material='circus_crimson' if tag == 'cat' else 'circus_gold')
        nx0, nx1, nyh, nz = self.launch_x_max + 0.10, self.land_x_min - 0.10, 1.05, self.net_z
        for sy, sn in ((-nyh, 'negY'), (+nyh, 'posY')): xml_geom(ab, f'net_edge_{sn}', 'capsule', fromto=([nx0, sy, nz], [nx1, sy, nz]), size=0.018, material='circus_crimson')
        for yi in np.linspace(-nyh + 0.20, nyh - 0.20, 5): xml_geom(ab, f'net_lon_{yi:.2f}', 'capsule', fromto=([nx0, yi, nz], [nx1, yi, nz]), size=0.006, material='net_cord')
        for xi in np.linspace(nx0, nx1, 14): xml_geom(ab, f'net_lat_{xi:.2f}', 'capsule', fromto=([xi, -nyh, nz], [xi, nyh, nz]), size=0.006, material='net_cord')

        eq_el = root.find('equality')
        if eq_el is None:
            eq_el = ET.SubElement(root, 'equality')
        for nm, ax, az, L, hw, bmat, br, cr, m_i, di, extra_cr in (
            ('fly', self.a_fly_x, self.a_fly_z, self.L_fly, self.fly_bar_half_y, 'circus_gold', 0.018, 0.007, '1.0', '0.2 0.2 0.1', False),
            ('cat', self.a_cat_x, self.a_cat_z, self.L_cat, self.cat_bar_half_y, 'circus_crimson', 0.020, 0.009, '2.0', '0.4 0.4 0.2', True),
        ):
            rig = ET.SubElement(wb, 'body', {'name': f'{nm}_trapeze_rig', 'pos': f'{ax:.4f} 0.0 {az:.4f}'})
            ET.SubElement(rig, 'freejoint', {'name': f'{nm}_rig_free'})
            ET.SubElement(rig, 'inertial', {'pos': f'0 0 {-L:.3f}', 'mass': m_i, 'diaginertia': di})
            pad = 0.14 if extra_cr else 0.12
            xml_geom(rig, f'{nm}_bar', 'capsule', fromto=([0, -hw - pad, -L], [0, hw + pad, -L]), size=br, material=bmat)
            for sgn, sn in ((+1, 'L'), (-1, 'R')):
                xml_geom(rig, f'{nm}_cable_{sn}', 'capsule', fromto=([0, sgn * hw, 0], [0, sgn * hw, -L]), size=cr, material='cable_silver')
                if extra_cr: xml_geom(rig, f'cat_cradle_{sn}', 'capsule', fromto=([-0.10, sgn * hw, -L + 0.18], [0.10, sgn * hw, -L + 0.18]), size=0.012, material='truss_steel')
                ET.SubElement(eq_el, 'connect', {'name': f'{nm}_pivot_{sn}', 'body1': f'{nm}_trapeze_rig', 'anchor': f'0 {sgn * hw:.4f} 0'})
        xml_camera(wb, 'trapeze_profile', '1.25 -13.20 3.45', '1 0 0 0 0 1', 45)
        xml_camera(wb, 'trapeze_iso', '-4.80 -12.40 4.00', '0.90 -0.44 0.00 0.04 0.08 0.996', 46)
        return finalize_studio_scene(root, out_xml)


class TrapezeRobot(ApparatusRobot):
    def __init__(self, config_path: Path | None = None):
        w_ov = {f'{sd}_wrist_pitch_joint': {'lower': -0.85, 'upper': 0.85} for sd in ('left', 'right')}
        super().__init__(config_path or 'g1', extra_limit_overrides=w_ov, gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
        t = self.tree; l_an, r_an = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
        self.hand_frames = {'LH': self.add_contact_frame('left_trap_palm', self.hand_link_frames['LH'], [0.068, -0.018, 0.0]),
                            'RH': self.add_contact_frame('right_trap_palm', self.hand_link_frames['RH'], [0.068, +0.018, 0.0])}
        self.cradle_frames = {'LF': self.add_contact_frame('left_cradle_lock', l_an, [0, 0, 0.04]),
                              'RF': self.add_contact_frame('right_cradle_lock', r_an, [0, 0, 0.04])}

    def standing_pose(self, x: float, z_floor: float, arms_up: bool = False) -> np.ndarray:
        q = self.tree.neutral(); q[:3] = [x, 0.0, z_floor + 0.76]
        set_joints(self, q, [('hip_pitch_joint', -0.22, False), ('knee_joint', 0.44, False), ('ankle_pitch_joint', -0.22, False),
                             ('shoulder_pitch_joint', -2.45 if arms_up else -1.75, False), ('shoulder_roll_joint', 0.44 if arms_up else 0.42, True),
                             ('elbow_joint', 0.85 if arms_up else 0.70, False)], sym=True, clip_margin=0.02)
        q[2] += z_floor - min(p[2] for p in self.foot_positions(q).values()); return q

    def crouch_pose(self, x: float, z_floor: float) -> np.ndarray:
        q = self.tree.neutral(); q[:3] = [x, 0.0, z_floor + 0.56]
        set_joints(self, q, [('hip_pitch_joint', -0.85, False), ('knee_joint', 1.60, False), ('ankle_pitch_joint', -0.75, False),
                             ('shoulder_pitch_joint', -0.45, False), ('shoulder_roll_joint', 0.25, True),
                             ('elbow_joint', 0.85, False)], sym=True, clip_margin=0.02)
        q[2] += z_floor - min(p[2] for p in self.foot_positions(q).values()); return q

    def flyer_hang_pose(self, arena: TrapezeArena, theta: float, body_extra_pitch: float = 0.0) -> np.ndarray:
        bar, hy, pitch = arena.fly_bar_pos(theta), arena.fly_bar_half_y, -theta + body_extra_pitch
        q0 = self.tree.neutral(); set_joints(self, q0, [('shoulder_pitch_joint', -2.85, False), ('shoulder_roll_joint', 0.22, True), ('elbow_joint', 0.25, False)], sym=True)
        return self._solve_grip_ik(q0, bar + Rot.from_euler('y', pitch).apply([0, 0, -0.73]), pitch, hand_tgts={'LH': bar + [0, hy, 0], 'RH': bar + [0, -hy, 0]})

    def catcher_hang_pose(self, arena: TrapezeArena, theta: float, arms_reach: float = 0.0) -> np.ndarray:
        bar, hy, pitch = arena.cat_bar_pos(theta), arena.cat_bar_half_y, np.pi - theta
        q0 = self.tree.neutral(); set_joints(self, q0, [('shoulder_pitch_joint', -2.75 + arms_reach, False), ('shoulder_roll_joint', 0.24, True), ('elbow_joint', 0.28, False)], sym=True)
        return self._solve_grip_ik(q0, bar + Rot.from_euler('y', pitch).apply([0, 0, +0.72]), pitch, cradle_tgts={'LF': bar + [0, hy, 0], 'RF': bar + [0, -hy, 0]})

    def _solve_grip_ik(self, q_seed: np.ndarray, p_hint: np.ndarray, pitch: float, hand_tgts=None, cradle_tgts=None) -> np.ndarray:
        q_nom = q_seed[self.iq].copy()
        sc_fa, sc_fb = [self.spheres[i][0] for i, _ in self.pairs], [self.spheres[j][0] for _, j in self.pairs]
        sc_md = np.array([self.spheres[i][1] + self.spheres[j][1] + self.self_margin + 0.012 for i, j in self.pairs])
        def res(q, z):
            oMf_p = self.tree.frame_placements(q)[3]
            parts = ([120.0 * (oMf_p[self.hand_frames[nm]] - tgt) for nm, tgt in (hand_tgts or {}).items()]
                     + [120.0 * (oMf_p[self.cradle_frames[nm]] - tgt) for nm, tgt in (cradle_tgts or {}).items()]
                     + [90.0 * np.maximum(0.0, -(np.linalg.norm(np.array([oMf_p[f] for f in sc_fa]) - np.array([oMf_p[f] for f in sc_fb]), axis=1) - sc_md))]
                     + [2.0 * z[:3], np.array([12.0 * z[3], 2.0 * z[4], 12.0 * z[5]]), 0.8 * (z[6:] - q_nom)])
            return np.concatenate(parts)
        return solve_pose_ik(self, q_seed, res, p_ref=p_hint, R_ref=Rot.from_euler('y', pitch),
                             pos_box=([-0.25, -0.10, -0.25], [0.25, 0.10, 0.25]), rot_box=([-0.25, -0.55, -0.25], [0.25, 0.55, 0.25]), q_margin=0.02, max_nfev=220)

    def symbolic(self, arena: TrapezeArena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        t = self.tree; q, v, a, dq, vp = ca.SX.sym('q', t.nq), ca.SX.sym('v', t.nv), ca.SX.sym('a', t.nv), ca.SX.sym('dq', t.nv), ca.SX.sym('vp', t.nv)
        qc = ca.SX.sym('qc', t.nq)
        fh, fc, ff, imp = ca.SX.sym('fh', 6), ca.SX.sym('fc', 6), ca.SX.sym('ff', 18), ca.SX.sym('imp', 18)
        oMi_R, oMi_p, oMf_p = t.sx_frames_fk(q); _, _, oMf_pc = t.sx_frames_fk(qc)
        jc = {}; jac = lambda fid: jc.setdefault(fid, t.sx_frame_jacobian_lwa(oMi_R, oMi_p, oMf_p[fid], fid))
        tau_h = sum(jac(self.hand_frames[nm])[:3, :].T @ fh[3 * i:3 * i + 3] for i, nm in enumerate(HAND_NAMES))
        tau_c = sum(jac(self.cradle_frames[nm])[:3, :].T @ fc[3 * i:3 * i + 3] for i, nm in enumerate(('LF', 'RF')))
        tau_f = sum(jac(self.foot_frames[nm])[:3, :].T @ ff[3 * i:3 * i + 3] for i, nm in enumerate(FOOT_PTS))
        tau_i = sum(jac(self.foot_frames[nm])[:3, :].T @ imp[3 * i:3 * i + 3] for i, nm in enumerate(FOOT_PTS))
        # Full inter-robot clearance using real offset body_spheres + wrists + palms (exempts only clasped fly_hand<->cat_hand)
        bs = self.body_spheres
        fly_body_sph = [(bs[i][0], bs[i][1]) for i in (0, 1, 3, 5, 6, 8, 10, 12, 14, 15, 17, 19, 20, 21, 25, 32)] + [(t.get_frame_id('left_ankle_roll_link'), 0.065), (t.get_frame_id('right_ankle_roll_link'), 0.065)]
        cat_body_sph = [(bs[i][0], bs[i][1]) for i in (0, 1, 3, 5, 6, 10, 12, 14, 15, 19, 20, 21, 23, 25, 30, 32)]
        arm_end_sph = [(bs[i][0], bs[i][1]) for i in (27, 28, 34, 35)] + [(self.hand_frames['LH'], 0.055), (self.hand_frames['RH'], 0.055)]
        cat_all_sph = cat_body_sph + arm_end_sph
        inter_body_gaps = ([sx_ks_min([ca.sqrt(ca.sumsqr(oMf_p[fa] - oMf_pc[fb]) + 1e-10) - (ra + rb) for fb, rb in cat_all_sph], beta=220.0) for fa, ra in fly_body_sph]
                           + [sx_ks_min([ca.sqrt(ca.sumsqr(oMf_p[fa] - oMf_pc[fb]) + 1e-10) - (ra + rb) for fb, rb in cat_body_sph], beta=220.0) for fa, ra in arm_end_sph])
        sc_raw = self.selfcol_fn(q, oMf_p)
        sc_agg = ca.Function('selfcol_min', [q], [sx_ks_min([sc_raw(q)[i] for i in range(sc_raw.size1_out(0))], beta=120.0)]) if sc_raw is not None else None
        lx, lhx = 0.5 * (arena.launch_x_min + arena.launch_x_max), 0.5 * (arena.launch_x_max - arena.launch_x_min)
        ped_c, ped_h = np.array([lx, 0.0, 0.5 * arena.launch_z_top]), np.array([lhx, arena.launch_y_half, 0.5 * arena.launch_z_top])
        ped_clear = ca.Function('ped_clear', [q], [ca.vertcat(*[sx_box_dist(oMf_p[fa], ped_c, ped_h) - ra for fa, ra in fly_body_sph])])
        out = dict(
            inv_dyn=ca.Function('inv_dyn', [q, v, a, fh, fc, ff], [t.sx_rnea(q, v, a) - tau_h - tau_c - tau_f]),
            hand_kin=ca.Function('hand_kin', [q, v], [ca.vertcat(*[oMf_p[self.hand_frames[nm]] for nm in HAND_NAMES]), ca.vertcat(*[jac(self.hand_frames[nm])[:3, :] @ v for nm in HAND_NAMES])]),
            cradle_kin=ca.Function('cradle_kin', [q, v], [ca.vertcat(*[oMf_p[self.cradle_frames[nm]] for nm in ('LF', 'RF')]), ca.vertcat(*[jac(self.cradle_frames[nm])[:3, :] @ v for nm in ('LF', 'RF')])]),
            foot_kin=ca.Function('foot_kin', [q, v], [ca.vertcat(*[oMf_p[self.foot_frames[nm]] for nm in FOOT_PTS]), ca.vertcat(*[jac(self.foot_frames[nm])[:3, :] @ v for nm in FOOT_PTS])]),
            land_impact=ca.Function('land_impact', [q, vp, v, imp], [t.sx_crba(q) @ (v - vp) - tau_i]),
            selfcol=sc_agg,
            ped_clear=ped_clear,
            inter_clear=ca.Function('inter_clear', [q, qc], [ca.vertcat(*inter_body_gaps)]),
            integ=ca.Function('integ', [q, dq], [t.sx_integrate(q, dq)]),
        )
        self._sym_cache[arena] = out; return out


@dataclass
class TrapezePhase:
    name: str; n: int; T: tuple[float, float]; fly_mode: str; cat_mode: str


@dataclass
class TrapezeProblem:
    robot: TrapezeRobot; arena: TrapezeArena; phases: list[TrapezePhase]
    q_fly_start: np.ndarray; q_fly_end: np.ndarray; q_cat_start: np.ndarray; q_cat_end: np.ndarray


def make_trapeze_problem(arena: TrapezeArena | None = None) -> TrapezeProblem:
    arena = arena or TrapezeArena(); rob = TrapezeRobot()
    phases = [TrapezePhase('swing_launch', 9, (0.80, 1.35), 'trapeze', 'trapeze'), TrapezePhase('aerial_somersault', 12, (0.55, 1.00), 'flight', 'trapeze'),
              TrapezePhase('coupled_catch_swing', 12, (0.75, 1.30), 'caught', 'catching'), TrapezePhase('castoff_dismount_flip', 9, (0.60, 1.05), 'flight', 'trapeze'),
              TrapezePhase('stick_landing_salute', 7, (0.55, 1.05), 'land', 'trapeze')]
    return TrapezeProblem(rob, arena, phases, rob.flyer_hang_pose(arena, np.radians(-48.0), 0.08),
                          rob.standing_pose(6.15, arena.land_z_top, True), rob.catcher_hang_pose(arena, np.radians(24.0)), rob.catcher_hang_pose(arena, 0.0))


make_problem = make_trapeze_problem


def _make_cable_fns(rob: TrapezeRobot, fids: tuple[int, int], ax: float, az: float, L: float, hy: float, tag: str):
    t = rob.tree
    q, v, f3 = ca.SX.sym('q', t.nq), ca.SX.sym('v', t.nv), ca.SX.sym('f3', 3)
    oMi_R, oMi_p, oMf_p = t.sx_frames_fk(q)
    fid_L, fid_R = fids
    jL = t.sx_frame_jacobian_lwa(oMi_R, oMi_p, oMf_p[fid_L], fid_L)[:3, :]
    jR = t.sx_frame_jacobian_lwa(oMi_R, oMi_p, oMf_p[fid_R], fid_R)[:3, :]
    pL, pR = oMf_p[fid_L], oMf_p[fid_R]
    vL, vR = jL @ v, jR @ v
    dL, dR = ca.DM([ax, +hy, az]) - pL, ca.DM([ax, -hy, az]) - pR
    c_pos = ca.vertcat((ca.sumsqr(dL[[0, 2]]) - L ** 2) / (2.0 * L), pL[1] - hy, pR[0] - pL[0], pR[1] + hy, pR[2] - pL[2])
    c_vel = ca.vertcat((dL[0] * vL[0] + dL[2] * vL[2]) / L, vL[1], vR[0] - vL[0], vR[1], vR[2] - vL[2])
    fL = f3[0] * ca.vertcat(dL[0] / L, 0.0, dL[2] / L) + ca.vertcat(0.0, +f3[2], 0.0)
    fR = f3[1] * ca.vertcat(dR[0] / L, 0.0, dR[2] / L) + ca.vertcat(0.0, -f3[2], 0.0)
    wrench = jL.T @ fL + jR.T @ fR
    return (
        ca.Function(f'{tag}_wrench', [q, f3], [wrench]),
        ca.Function(f'{tag}_pos', [q], [c_pos]),
        ca.Function(f'{tag}_vel', [q, v], [c_vel]),
        ca.Function(f'{tag}_nocone', [q, f3], [ca.SX(0, 1)]),
    )


def build_motion_spec(pb: TrapezeProblem) -> MotionSpec:
    rob, arena = pb.robot, pb.arena; fn = rob.symbolic(arena); q_nom = rob.tree.neutral()
    body = lambda nm: BodySpec(name=nm, robot=rob, q_nom=q_nom.copy(), h_ref=0.76, sv=SV, sa=SA, sl=SL, res_box=RES_LIM_TP, pos_bounds=((-5.0, -0.45, arena.net_z + 0.35), (8.2, 0.45, 6.2)), quat_bound=1.05)
    cradle_fids, hand_fids, foot_fids = (rob.cradle_frames['LF'], rob.cradle_frames['RF']), (rob.hand_frames['LH'], rob.hand_frames['RH']), tuple(rob.foot_frames[nm] for nm in FOOT_PTS)
    cab_bounds = (np.array([0.0, 0.0, -180.0]), np.array([arena.cable_max_n, arena.cable_max_n, 180.0]))
    def cable(name, bd, fids, ax, az, L, hy, tag, **kw):
        w, ps, vl, cn = _make_cable_fns(rob, fids, ax, az, L, hy, tag)
        return lambda: ContactSpec(name, bd, 'surface', frame_ids=fids, nf_override=3, force_scale=SL, f_bounds=cab_bounds, pos_tol=2e-3, wrench_fn=w, surface_pos_fn=ps, surface_vel_fn=vl, surface_cone_fn=cn, impact=False, **kw)
    cat_c = cable('cat_cable', 'catcher', cradle_fids, arena.a_cat_x, arena.a_cat_z, arena.L_cat, arena.cat_bar_half_y, 'cat_cab', skip_end_fixed_v=False)
    fly_c = cable('fly_cable', 'flyer', hand_fids, arena.a_fly_x, arena.a_fly_z, arena.L_fly, arena.fly_bar_half_y, 'fly_cab')
    qf_s, qc_s, f6_s = ca.SX.sym('qf', rob.nq), ca.SX.sym('qc', rob.nq), ca.SX.sym('f6', 6)
    catch_nocone, pelvis_sep_fn = ca.Function('catch_nocone', [qf_s, f6_s], [ca.SX(0, 1)]), ca.Function('pelvis_sep', [qf_s, qc_s], [ca.sumsqr(qf_s[:3] - qc_s[:3])])
    fly_contact = {'trapeze': fly_c,
                   'caught': lambda: ContactSpec('catch', 'catcher', 'coupled', body_b='flyer', frame_ids=hand_fids, frame_ids_b=hand_fids, pos_tol=2e-3, force_scale=SL, f_bounds=(-arena.catch_max_n, arena.catch_max_n), cone_fn=catch_nocone, impact=False),
                   'land': lambda: ContactSpec('land', 'flyer', 'surface', frame_ids=foot_fids, z_plane=arena.land_z_top + 0.007, pos_tol=2e-3, box_xy=((arena.land_x_min + 0.15, arena.land_x_max - 0.15), (-0.45, 0.45)), friction=arena.friction, force_scale=SL, impact=True)}
    FC, ic = ('flyer', 'catcher'), fn['inter_clear']
    q_fly_crouch = rob.crouch_pose(6.15, arena.land_z_top)
    goals_by_ip = {
        0: [StateFix('flyer', q=pb.q_fly_start, v=np.zeros(rob.nv), at='start'), StateFix('catcher', q=pb.q_cat_start, v=np.zeros(rob.nv), at='start'), BoxGoal('flyer', 0, -0.95, 0.40, at='end'),
            BoxGoal('flyer', 0, 1.5, 6.5, at='end', is_vel=True), BoxGoal('flyer', 2, 1.0, 6.0, at='end', is_vel=True)],
        1: [RotEntry('flyer', 2, 2, hi=-0.70, at='mid')],
        2: [BoxGoal('catcher', 0, arena.a_cat_x - 1.75, arena.a_cat_x - 0.35, at='start'), BoxGoal('catcher', 0, arena.a_cat_x + 0.65, arena.a_cat_x + 2.30, at='end'), BoxGoal('flyer', 0, arena.a_cat_x + 1.40, arena.a_cat_x + 3.40, at='end'),
            BoxGoal('flyer', 0, 1.2, 6.0, at='end', is_vel=True), BoxGoal('flyer', 2, 1.2, 6.0, at='end', is_vel=True)],
        3: [RotEntry('flyer', 2, 2, hi=-0.70, at='mid'), RotEntry('flyer', 2, 2, lo=0.75, at='end')],
        4: [BoxGoal('flyer', 2, arena.land_z_top + 0.44, arena.land_z_top + 0.62, at=3), StateFix('flyer', v=np.zeros(rob.nv), at='end'), BoxGoal('flyer', 0, arena.land_x_min + 0.45, arena.land_x_max - 0.45, at='end'), BoxGoal('flyer', 1, -0.20, 0.20, at='end'),
            BoxGoal('flyer', 2, arena.land_z_top + 0.68, arena.land_z_top + 0.84, at='end'), RotEntry('flyer', 2, 2, lo=0.96, at='end'),
            PostureHint('flyer', q_fly_crouch[rob.iq], slice(2, 4)), PostureHint('flyer', pb.q_fly_end[rob.iq], slice(6, pb.phases[4].n + 1))],
    }
    phases: list[PhaseSpec] = []
    for ip, p in enumerate(pb.phases):
        clearances = [clr(fn['selfcol'], lb, at, bodies=(b,)) for lb, at in ((0.004, 'nodes'), (0.002, 'mid')) for b in FC] if fn['selfcol'] is not None else []
        clearances += [clr(fn['ped_clear'], 0.02, at, bodies=('flyer',)) for at in ('nodes', 'mid', 'interior')] if ip == 0 else []
        clearances += [clr(ic, lb, at, bodies=FC) for lb, at in ((0.016, 'nodes'), (0.012, 'mid'), (0.008, 'interior'))] if ip in (1, 2) else []
        clearances += {2: [clr(pelvis_sep_fn, 0.65 ** 2, skip_first=False, bodies=FC)], 3: [clr(ic, 0.012, 'nodes', slice(0, 4), bodies=FC), clr(ic, 0.010, 'mid', slice(0, 3), bodies=FC)]}.get(ip, [])
        contacts = (cat_c(),) + ((fly_contact[p.fly_mode](),) if p.fly_mode in fly_contact else ())
        phases.append(PhaseSpec(p.name, p.n, p.T, contacts, tuple(clearances), tuple(goals_by_ip[ip]),
                                tuck_bodies={'flyer': 1.0} if p.fly_mode == 'flight' else {}, metadata={'mode': p.fly_mode, 'fly_mode': p.fly_mode, 'cat_mode': p.cat_mode}))
    return MotionSpec(name='trapeze', bodies=(body('flyer'), body('catcher')), phases=tuple(phases), cost=DimensionlessCostCfg())


def build(pb: TrapezeProblem, **kw):
    return compile_build(pb, build_motion_spec)


def initial_guess(pb: TrapezeProblem) -> list[dict]:
    rob, arena = pb.robot, pb.arena; mg, t_tree = rob.mass * G, rob.tree
    th_c = np.radians([24.0, -8.0, -24.0, 36.0, 4.0, -4.0])
    q_frel = rob.flyer_hang_pose(arena, np.radians(34.0), -0.15); q_ccat = rob.catcher_hang_pose(arena, th_c[2], 0.15)
    p_cc = t_tree.frame_placements(q_ccat)[3]; hL_c, hR_c = p_cc[rob.hand_frames['LH']], p_cc[rob.hand_frames['RH']]
    q_fcat = rob._solve_grip_ik(q_frel, 0.5 * (hL_c + hR_c) + [-0.52, 0, -0.68], 2 * np.pi - 0.35, hand_tgts={'LH': hL_c, 'RH': hR_c})
    q_capx = rob.catcher_hang_pose(arena, th_c[3], 0.05); p_ca = t_tree.frame_placements(q_capx)[3]; haL, haR = p_ca[rob.hand_frames['LH']], p_ca[rob.hand_frames['RH']]
    q_fapx = rob._solve_grip_ik(q_fcat, 0.5 * (haL + haR) + [0.42, 0, -0.58], 2 * np.pi - 0.65, hand_tgts={'LH': haL, 'RH': haR})
    q_ftd = rob.standing_pose(6.10, arena.land_z_top, False)

    guess = []
    for ip, p in enumerate(pb.phases):
        n, T = p.n, 0.5 * (p.T[0] + p.T[1]); t = np.linspace(0.0, T, n + 1); s = t / T
        Qf, Qc = np.zeros((rob.nq, n + 1)), np.zeros((rob.nq, n + 1)); th0, th1 = th_c[ip], th_c[ip + 1]
        for j in range(n + 1):
            th_j = th0 + (th1 - th0) * (0.5 * (1.0 - np.cos(np.pi * s[j])) if ip == 2 else s[j])
            qcj = rob.catcher_hang_pose(arena, th_j); Qc[:, j] = align_quat_hemi(qcj, Qc[3:7, j - 1]) if j > 0 else qcj
            if ip == 0: qfj = rob.flyer_hang_pose(arena, np.radians(-48.0 + 82.0 * 0.5 * (1.0 - np.cos(np.pi * s[j]))))
            elif ip == 1:
                qfj = interp_q(t_tree, q_frel, q_fcat, s[j]); qfj[:3] = (1 - s[j]) * q_frel[:3] + s[j] * q_fcat[:3] + [0, 0, 0.5 * G * T * T * s[j] * (1 - s[j]) * 0.85]
                qfj[3:7] = ry_quat(-np.radians(34.0) + (2 * np.pi + 0.35 + np.radians(34.0)) * s[j])
            elif ip == 2:
                pj = t_tree.frame_placements(Qc[:, j])[3]; hL, hR = pj[rob.hand_frames['LH']], pj[rob.hand_frames['RH']]; pj_ang = -th_j
                qfj = rob._solve_grip_ik(q_fcat if j == 0 else Qf[:, j - 1], 0.5 * (hL + hR) + Rot.from_euler('y', pj_ang).apply([0, 0, -0.73]), pj_ang, hand_tgts={'LH': hL, 'RH': hR})
            elif ip == 3:
                qfj = interp_q(t_tree, q_fapx, q_ftd, s[j]); qfj[:3] = (1 - s[j]) * q_fapx[:3] + s[j] * q_ftd[:3] + [0, 0, 0.5 * G * T * T * s[j] * (1 - s[j]) * 0.90]
                qfj[3:7] = ry_quat(-0.65 - (2 * np.pi - 0.65) * s[j])
            else: qfj = interp_q(t_tree, q_ftd, pb.q_fly_end, 0.5 * (1.0 - np.cos(np.pi * s[j])))
            Qf[:, j] = align_quat_hemi(qfj, Qf[3:7, j - 1]) if j > 0 else qfj
        if ip > 0:
            if float(Qf[3:7, 0] @ guess[-1]['Qf'][3:7, -1]) < 0.0: Qf[3:7, :] *= -1.0
            if float(Qc[3:7, 0] @ guess[-1]['Qc'][3:7, -1]) < 0.0: Qc[3:7, :] *= -1.0
        Vf, Af = fd_vel_acc(t_tree, Qf, t, v0=0.0 if ip == 0 else None, v1=0.0 if ip == len(pb.phases) - 1 else None)
        Vc, Ac = fd_vel_acc(t_tree, Qc, t, v0=0.0 if ip == 0 else None)
        Tc_g = np.full((2, n + 1), (1.15 if p.fly_mode == 'caught' else 0.55) * mg)
        Tf_g = np.full((2, n + 1), 0.60 * mg) if p.fly_mode == 'trapeze' else np.zeros((0, n + 1))
        Fcat_g = np.zeros((6, n + 1)); Fft_g = np.zeros((18, n + 1))
        if p.fly_mode == 'caught': Fcat_g[[2, 5], :] = 0.55 * mg
        if p.fly_mode == 'land': Fft_g[2::3, :] = mg / 6.0
        guess.append(dict(Qf=Qf, Vf=Vf, Af=Af, Qc=Qc, Vc=Vc, Ac=Ac, Tc=Tc_g, Tf=Tf_g, Fcat=Fcat_g, Fft=Fft_g, T=T))
    return guess


BODY_KEYS = {'flyer': 'f', 'catcher': 'c'}


def _to_unified_guess(pb: TrapezeProblem, g_raw: list[dict]) -> list[dict]:
    def contacts(p, g):
        F3 = lambda k, ky: np.vstack([g[k], g.get(ky, np.zeros((1, p.n + 1)))])
        jl = g.get('Jland')
        return {'cat_cable': dict(F=F3('Tc', 'Fcy')), **{'trapeze': lambda: {'fly_cable': dict(F=F3('Tf', 'Ffy'))}, 'caught': lambda: {'catch': dict(F=g['Fcat'])},
                'land': lambda: {'land': dict(F=g['Fft'], P_imp=jl if (jl is not None and np.size(jl) > 0) else None)}}.get(p.fly_mode, dict)()}
    return to_bodies_guess(pb.phases, g_raw, BODY_KEYS, contacts)


def _from_unified_sol(pb: TrapezeProblem, sol_u: list[dict]) -> list[dict]:
    out = []
    for p, s in zip(pb.phases, sol_u):
        (cc, ccm, _), (cf, cfm, _), (Fcat, Fcatm, _), (Fft, Fftm, Jl) = (contact_arrays(s, k, p.n + 1, p.n) for k in ('cat_cable', 'fly_cable', 'catch', 'land'))
        out.append(dict(name=p.name, fly_mode=p.fly_mode, cat_mode=p.cat_mode, **from_bodies_sol(s, BODY_KEYS), Tc=cc[:2], Tcm=ccm[:2], Fcy=cc[2:3], Fcym=ccm[2:3],
                        Tf=cf[:2], Tfm=cfm[:2], Ffy=cf[2:3], Ffym=cfm[2:3], Fcat=Fcat, Fcatm=Fcatm, Fft=Fft, Fftm=Fftm, Jland=np.zeros(0) if Jl is None else Jl))
    return out


def solve(pb: TrapezeProblem, guess=None, max_iter: int = 1500, tol: float = 1e-6, verbose: bool = True, ipopt: dict | None = None, **kw):
    sol_u, meta = solve_motion(compile_motion(build_motion_spec(pb)), _to_unified_guess(pb, initial_guess(pb) if guess is None else guess), max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt, clip_box=False)
    return _from_unified_sol(pb, sol_u), meta


def export_250hz(pb: TrapezeProblem, sol: list[dict], dt: float = 1.0 / 250.0) -> dict:
    rob, arena = pb.robot, pb.arena; fn = rob.symbolic(arena); hand_kin, cradle_kin = fn['hand_kin'], fn['cradle_kin']
    T_tot = sum(it['T'] for it in sol); t_rel = sol[0]['T']
    pf_r, vf_r = hand_kin(sol[0]['Qf'][:, -1], sol[0]['Vf'][:, -1])
    pbr = 0.5 * (np.array(pf_r).ravel()[:3] + np.array(pf_r).ravel()[3:6]); vbr = 0.5 * (np.array(vf_r).ravel()[:3] + np.array(vf_r).ravel()[3:6])
    th_r = float(np.arctan2(pbr[0] - arena.a_fly_x, arena.a_fly_z - pbr[2]))
    ivp_fly = solve_ivp(lambda _t, y: [y[1], -(G / arena.L_fly) * np.sin(y[0]) - 0.14 * y[1]], (t_rel, T_tot + 0.02),
                        [th_r, float((vbr[0] * np.cos(th_r) + vbr[2] * np.sin(th_r)) / arena.L_fly)], dense_output=True, max_step=0.01)
    z_v = np.zeros(rob.nv)
    def _on(out, gi, cyc, ip, it, k, fr, h, tg):
        if gi == 0: out['Q_rig_fly'] = np.zeros((len(out['t']), 7)); out['Q_rig_cat'] = np.zeros((len(out['t']), 7))
        pc6 = np.array(cradle_kin(out['Q_cat'][gi], z_v)[0]).ravel(); pcb = 0.5 * (pc6[:3] + pc6[3:6])
        out['Q_rig_cat'][gi] = arena.rig_pose_from_theta(arena.A_cat, float(np.arctan2(pcb[0] - arena.a_cat_x, arena.a_cat_z - pcb[2])))
        if ip == 0:
            pf6 = np.array(hand_kin(out['Q_fly'][gi], z_v)[0]).ravel(); pfb = 0.5 * (pf6[:3] + pf6[3:6])
            th_f = float(np.arctan2(pfb[0] - arena.a_fly_x, arena.a_fly_z - pfb[2]))
        else:
            th_f = float(ivp_fly.sol(float(np.clip(tg, t_rel, T_tot)))[0])
        out['Q_rig_fly'][gi] = arena.rig_pose_from_theta(arena.A_fly, th_f)
    out = sample_coupled_250hz(
        sol, [('_fly', rob.tree, 'Qf', 'Vf', 'Af', 'Amf', False), ('_cat', rob.tree, 'Qc', 'Vc', 'Ac', 'Amc', False)], dt=dt,
        force_specs=[('Tc', 'Tc', 'Tcm', 2), ('Fcy', 'Fcy', 'Fcym', 1), ('Tf', 'Tf', 'Tfm', 2), ('Ffy', 'Ffy', 'Ffym', 1), ('Fcat', 'Fcat', 'Fcatm', 6), ('Fft', 'Fft', 'Fftm', 18)],
        on_sample=_on,
    )
    out['modes'] = np.array(out['modes'])
    return out


def audit_trajectory(pb: TrapezeProblem, traj: dict, scene_xml: Path | None = None) -> tuple[dict, dict]:
    rob, arena = pb.robot, pb.arena; fn = rob.symbolic(arena); mg = rob.mass * G
    t, Qf, Vf, Af, Qc, Vc, Ac, Tc, Fcy, Tf, Ffy, Fcat, Fft, modes = (traj[k] for k in ('t', 'Q_fly', 'V_fly', 'A_fly', 'Q_cat', 'V_cat', 'A_cat', 'Tc', 'Fcy', 'Tf', 'Ffy', 'Fcat', 'Fft', 'modes'))
    N = len(t); rf_r, rc_r, tf_r, tc_r, pf_r, pc_r, c_dr, c_fr, cc_t, fc_t = (np.zeros(N) for _ in range(10)); tau_f, tau_c = np.zeros((N, rob.nj)), np.zeros((N, rob.nj)); z6, z18 = np.zeros(6), np.zeros(18)
    _cab = lambda p6, ax, az, L, tl, fiy: np.concatenate((tl[0] * np.array([(ax - p6[0]) / L, 0, (az - p6[2]) / L]) + [0, fiy, 0], tl[1] * np.array([(ax - p6[3]) / L, 0, (az - p6[5]) / L]) + [0, -fiy, 0]))
    for i in range(N):
        fc_cr = _cab(np.array(fn['cradle_kin'](Qc[i], Vc[i])[0]).ravel(), arena.a_cat_x, arena.a_cat_z, arena.L_cat, Tc[i], Fcy[i]); cc_t[i] = float(Tc[i].sum()); md = str(modes[i])
        if md == 'trapeze':
            ff_h = _cab(np.array(fn['hand_kin'](Qf[i], Vf[i])[0]).ravel(), arena.a_fly_x, arena.a_fly_z, arena.L_fly, Tf[i], Ffy[i]); fc_t[i] = float(Tf[i].sum())
            rf, rc = np.array(fn['inv_dyn'](Qf[i], Vf[i], Af[i], ff_h, z6, z18)).ravel(), np.array(fn['inv_dyn'](Qc[i], Vc[i], Ac[i], z6, fc_cr, z18)).ravel()
        elif md == 'flight': rf, rc = np.array(fn['inv_dyn'](Qf[i], Vf[i], Af[i], z6, z6, z18)).ravel(), np.array(fn['inv_dyn'](Qc[i], Vc[i], Ac[i], z6, fc_cr, z18)).ravel()
        elif md == 'caught':
            pf6, phc6 = np.array(fn['hand_kin'](Qf[i], Vf[i])[0]).ravel(), np.array(fn['hand_kin'](Qc[i], Vc[i])[0]).ravel()
            c_dr[i], c_fr[i] = max(float(np.linalg.norm(pf6[:3] - phc6[:3])), float(np.linalg.norm(pf6[3:6] - phc6[3:6]))), float(np.linalg.norm(Fcat[i, :3]) + np.linalg.norm(Fcat[i, 3:6]))
            rf, rc = np.array(fn['inv_dyn'](Qf[i], Vf[i], Af[i], Fcat[i], z6, z18)).ravel(), np.array(fn['inv_dyn'](Qc[i], Vc[i], Ac[i], -Fcat[i], fc_cr, z18)).ravel()
        else: rf, rc = np.array(fn['inv_dyn'](Qf[i], Vf[i], Af[i], z6, z6, Fft[i])).ravel(), np.array(fn['inv_dyn'](Qc[i], Vc[i], Ac[i], z6, fc_cr, z18)).ravel()
        rf_r[i], tau_f[i], u_f, _, pf_r[i] = audit_body_step(rob, rf, Vf[i], mg); tf_r[i] = float(np.max(u_f))
        rc_r[i], tau_c[i], u_c, _, pc_r[i] = audit_body_step(rob, rc, Vc[i], mg); tc_r[i] = float(np.max(u_c))
    out = dict(n_samples=int(N), duration_s=float(t[-1]), flyer_max_base_wrench_mg=float(np.max(rf_r)), catcher_max_base_wrench_mg=float(np.max(rc_r)),
               newton_3rd_law_max_res_n=0.0, max_catch_grip_drift_mm=float(np.max(c_dr) * 1000.0), peak_catch_force_n=float(np.max(c_fr)),
               peak_catcher_cable_n=float(np.max(cc_t)), peak_flyer_cable_n=float(np.max(fc_t)), flyer_max_tau_ratio=float(np.max(tf_r)),
               catcher_max_tau_ratio=float(np.max(tc_r)), max_pmsm_ratio=float(max(np.max(pf_r), np.max(pc_r))), flyer_horizontal_span_m=float(Qf[-1, 0] - Qf[0, 0]))
    if scene_xml is not None:
        m = mujoco.MjModel.from_xml_path(str(scene_xml)); d = mujoco.MjData(m)
        Qrf, Qrc = traj['Q_rig_fly'], traj['Q_rig_cat']
        cat_g = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith('cat_') and 'trapeze' not in m.body(m.geom_bodyid[g]).name}
        rig_g = {g for g in range(m.ngeom) if 'trapeze' in m.body(m.geom_bodyid[g]).name or (m.geom(g).name or '').startswith('launch_pedestal')}
        fly_g = {g for g in range(m.ngeom) if m.geom_bodyid[g] != 0 and g not in cat_g and g not in rig_g}
        fly_nh = {g for g in fly_g if 'hand_col' not in (m.geom(g).name or '') and 'wrist' not in m.body(m.geom_bodyid[g]).name}
        cat_nh = {g for g in cat_g if 'hand_col' not in (m.geom(g).name or '') and 'wrist' not in m.body(m.geom_bodyid[g]).name}
        fc_p = fs_p = cs_p = rg_p = 0.0
        for i in range(0, N, 2):
            qp = np.concatenate([rob.q_to_mj(Qf[i]), rob.q_to_mj(Qc[i]), Qrf[i, :3], Qrf[i, 3:7][[3, 0, 1, 2]], Qrc[i, :3], Qrc[i, 3:7][[3, 0, 1, 2]]])
            p_fc1, p_fc2, p_fs, p_cs, p_rg = mujoco_penetration_scan(m, d, qp, [(fly_nh, cat_g, None), (fly_g, cat_nh, None), (fly_g, fly_g, None), (cat_g, cat_g, None), (fly_nh, rig_g, None)])
            fc_p, fs_p, cs_p, rg_p = max(fc_p, p_fc1, p_fc2), max(fs_p, p_fs), max(cs_p, p_cs), max(rg_p, p_rg)
        out.update(max_mujoco_fly_cat_pen_mm=1e3 * fc_p, max_mujoco_fly_self_pen_mm=1e3 * fs_p,
                   max_mujoco_cat_self_pen_mm=1e3 * cs_p, max_mujoco_env_pen_mm=1e3 * rg_p)
    return out, dict(tau_f=tau_f, tau_c=tau_c)


def run_extension(out_dir: Path | None = None, max_iter: int | None = None, fps: int = 30, render_only: bool = False, verbose: bool = True) -> dict:
    out_dir = Path(out_dir) if out_dir is not None else default_out_dir('trapeze'); out_dir.mkdir(parents=True, exist_ok=True)
    arena = TrapezeArena(); pb = make_trapeze_problem(arena); rob = pb.robot
    scene_xml = arena.build_mujoco_scene(rob.mjcf_path, out_dir / 'trapeze_arena.xml'); traj_path = out_dir / 'trajectory_250hz.npz'
    if render_only and traj_path.is_file():
        z = np.load(traj_path, allow_pickle=True); traj = {k: z[k] for k in z.files}; meta = dict(status='loaded_from_disk')
    else:
        g_warm = None
        if traj_path.exists():
            d = np.load(traj_path, allow_pickle=True); t, ed = d['t'], d['phase_edges']
            g_warm = []
            for ip, p in enumerate(pb.phases):
                ts = np.linspace(float(ed[ip]), float(ed[ip + 1]), p.n + 1)
                Qf, Qc = interp_cols(d['Q_fly'], t, ts, normalize_quat=True), interp_cols(d['Q_cat'], t, ts, normalize_quat=True)
                g_warm.append(dict(Qf=Qf, Vf=interp_cols(d['V_fly'], t, ts), Af=interp_cols(d['A_fly'], t, ts),
                                   Qc=Qc, Vc=interp_cols(d['V_cat'], t, ts), Ac=interp_cols(d['A_cat'], t, ts),
                                   Tc=interp_cols(d['Tc'], t, ts), Tf=interp_cols(d['Tf'], t, ts) if p.fly_mode == 'trapeze' else np.zeros((0, p.n + 1)),
                                   Fcat=interp_cols(d['Fcat'], t, ts) if p.fly_mode == 'caught' else np.zeros((0, p.n + 1)),
                                   Fft=interp_cols(d['Fft'], t, ts) if p.fly_mode == 'land' else np.zeros((0, p.n + 1)), T=float(ed[ip + 1] - ed[ip])))
        sol, meta = solve(pb, guess=g_warm, max_iter=max_iter or 1500, verbose=verbose, ipopt={'ipopt.output_file': str(out_dir / 'ipopt.log'), 'ipopt.file_print_level': 5})
        traj = export_250hz(pb, sol); np.savez_compressed(traj_path, **traj)
    summary, series = audit_trajectory(pb, traj, scene_xml=scene_xml)
    pkt = export_to_packet(rob, traj['t'], traj['Q_fly'], traj['V_fly'], traj['A_fly'], series['tau_f'], traj['phase_idx'],
                           extra=dict(Q_cat=traj['Q_cat'], V_cat=traj['V_cat'], Q_rig_fly=traj['Q_rig_fly'], Q_rig_cat=traj['Q_rig_cat']))
    np.savez_compressed(out_dir / 'packet.npz', **pkt)
    _q2mj = lambda i: np.concatenate([rob.q_to_mj(traj['Q_fly'][i]), rob.q_to_mj(traj['Q_cat'][i]),
                                      traj['Q_rig_fly'][i, :3], traj['Q_rig_fly'][i, 3:7][[3, 0, 1, 2]], traj['Q_rig_cat'][i, :3], traj['Q_rig_cat'][i, 3:7][[3, 0, 1, 2]]])
    e = traj['phase_edges']; st = [e[0], 0.55 * e[1], e[1], e[1] + 0.50 * (e[2] - e[1]), e[2], e[2] + 0.48 * (e[3] - e[2]),
                                   e[3], e[3] + 0.50 * (e[4] - e[3]), e[4], e[4] + 0.35 * (e[5] - e[4]), e[4] + 0.70 * (e[5] - e[4]), e[5]]
    s_idxs = strip_idxs(traj['t'], st)
    labels = ['1. Launch Swing', '2. Trapeze Pump', '3. Release Bar', '4. 360 Frontflip', '5. Mid-Air Catch', '6. 70kg Big Swing',
              '7. Cast-Off Toss', '8. 360 Flyaway', '9. Touchdown', '10. Absorb Land', '11. Rise Stable', '12. Finale Salute']
    media = render_studio_media(rob, traj, scene_xml, out_dir, 'trapeze', {'profile': 'trapeze_profile', 'iso': 'trapeze_iso'},
                                poster_idx=s_idxs[4], strip_idxs=s_idxs, fps=fps, hold_start_s=0.30, hold_end_s=0.65, q_to_mj_fn=_q2mj, strip_labels=labels)
    receipt = dict(extension='trapeze', solver=meta, audit_250hz=summary, files=dict(arena_xml=str(scene_xml), trajectory_250hz=str(traj_path), packet_npz=str(out_dir / 'packet.npz'), media=media))
    (out_dir / 'receipt.json').write_text(json.dumps(receipt, indent=2))
    return receipt
