"""Unitree G1 Olympic 10 m Platform Fancy Diving (`python -m anytask diving`)."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from anytask import (
    ApparatusRobot, Box, FOOT_PTS, G, HAND_NAMES, INF, Scene,
    align_quat_hemi, audit_single_body_250hz, ballistic_flight_guess, default_out_dir, fd_vel_acc,
    finalize_studio_scene, init_studio_scene, jac_wrench, np_box_dist, pyramid_cone_viol,
    ry_rz_quat, set_joints, xml_camera, xml_geom, xml_materials,
)
from anytask.tasks._g1 import G1TaskRobot
from anytask.apparatus import compile_build, run_single_body_task, solve_unified, standard_studio_lights
from anyto.unified import (
    BodySpec, BoxGoal, ClearanceSpec, ContactSpec, DimensionlessCostCfg, FrameGoal, JointBox,
    MotionSpec, PhaseSpec, PostureHint, QuatCone, RotEntry, StateFix,
)

DEFAULT_OUT_DIR = default_out_dir('diving')
_CMAP = {'platform': 'platform'}


@dataclass(frozen=True)
class DivingArena:
    z_plat: float = 10.0; plat_len: float = 2.40; plat_half_w: float = 0.95; plat_thick: float = 0.22
    tower_x_back: float = -3.40; tower_x_front: float = -1.65; tower_half_w: float = 0.75
    pool_x_min: float = -0.30; pool_x_max: float = 9.50; pool_half_w: float = 5.0; pool_depth: float = 4.20; friction: float = 0.92

    def solid_boxes(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        px = -0.5 * self.plat_len
        return [
            ('plat_10m', np.array([px, 0.0, self.z_plat - 0.5 * self.plat_thick]), np.array([0.5 * self.plat_len, self.plat_half_w, 0.5 * self.plat_thick])),
            ('tower_column', np.array([0.5 * (self.tower_x_back + self.tower_x_front), 0.0, 0.5 * (self.z_plat + 0.4)]), np.array([0.5 * (self.tower_x_front - self.tower_x_back), self.tower_half_w, 0.5 * (self.z_plat + 0.4)])),
            *(('plat_' + tag, np.array([-0.85, 0.0, zp - 0.11]), np.array([0.95, 0.85, 0.11])) for tag, zp in (('7m5', 7.5), ('5m', 5.0), ('3m', 3.0))),
            ('pool_deck', np.array([-2.2, 0.0, -0.35]), np.array([1.9, self.pool_half_w, 0.35])),
        ]

    def scene(self) -> Scene:
        return Scene([Box(nm, tuple(c), tuple(h), material=('concrete_tower' if nm != 'pool_deck' else 'pool_wall'), friction=self.friction)
                      for nm, c, h in self.solid_boxes()])

    def sx_tower_clearance(self, p: ca.SX, radius: float, exclude_top: bool = False, ks_beta: float = 350.0) -> ca.SX:
        return self.scene().sx_min_clearance(p, radius, exclude=('plat_10m',) if exclude_top else (), beta=ks_beta)

    def np_tower_clearance(self, p: np.ndarray, radius: float, exclude_top: bool = False) -> tuple[float, str]:
        return min(((np_box_dist(p, c, h) - float(radius), nm) for nm, c, h in self.solid_boxes() if not (exclude_top and nm == 'plat_10m')), default=(np.inf, 'none'))

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction, add_floor=False, sky_rgb=('0.78 0.90 0.99', '0.94 0.97 1.00'), strip_body_lights=True)
        xml_materials(asset, [('concrete_tower', '0.88 0.89 0.91 1.0', 0.12, 0.15), ('plat_mat', '0.18 0.42 0.72 1.0', 0.15, 0.18), ('edge_stripe', '0.95 0.68 0.12 1.0', 0.25, 0.30),
                              ('rail_steel', '0.78 0.82 0.86 1.0', 0.65, 0.70), ('pool_water', '0.08 0.64 0.82 0.44', 0.55, 0.75, {'reflectance': '0.18'}),
                              ('pool_tile', '0.10 0.34 0.56 1.0', 0.15, 0.20), ('pool_wall', '0.82 0.86 0.90 1.0', 0.10, 0.12), ('lane_white', '0.96 0.98 1.00 0.95', 0.10, 0.10), ('target_ring', '0.98 0.98 1.00 0.62', 0.10, 0.10)])
        standard_studio_lights(wb, '8.0 -10.0 18.0', '-0.35 0.45 -0.82', '-4.0 8.0 14.0', '0.35 -0.45 -0.82', fill_diff='0.42 0.46 0.52', key_spec='0.28 0.28 0.28', fill_spec='0.12 0.12 0.12')
        tb = ET.SubElement(wb, 'body', {'name': 'diving_tower', 'pos': '0 0 0'})
        self.scene().emit_xml(tb)
        xml_geom(tb, 'plat_10m_grip', 'box', pos=[-0.5 * self.plat_len, 0.0, self.z_plat - 0.001], size=[0.5 * self.plat_len - 0.02, self.plat_half_w - 0.04, 0.003], material='plat_mat')
        xml_geom(tb, 'plat_10m_edge', 'box', pos=[-0.06, 0.0, self.z_plat + 0.001], size=[0.055, self.plat_half_w - 0.04, 0.002], material='edge_stripe')
        for s, sn in ((-1.0, 'negY'), (+1.0, 'posY')):
            yr = s * (self.plat_half_w - 0.05)
            xml_geom(tb, f'rail_top_{sn}', 'capsule', fromto=([-self.plat_len + 0.05, yr, self.z_plat + 0.92], [-0.95, yr, self.z_plat + 0.92]), size=0.018, material='rail_steel')
            for idx, xp in enumerate((-self.plat_len + 0.10, -1.65, -0.95)):
                xml_geom(tb, f'rail_post_{sn}_{idx}', 'capsule', fromto=([xp, yr, self.z_plat], [xp, yr, self.z_plat + 0.92]), size=0.016, material='rail_steel')
        pcx, phx = 0.5 * (self.pool_x_min + self.pool_x_max), 0.5 * (self.pool_x_max - self.pool_x_min)
        xml_geom(wb, 'pool_bottom', 'box', pos=[pcx, 0.0, -self.pool_depth], size=[phx, self.pool_half_w, 0.15], material='pool_tile')
        xml_geom(wb, 'pool_far_wall', 'box', pos=[self.pool_x_max + 0.2, 0.0, -0.5 * self.pool_depth], size=[0.2, self.pool_half_w, 0.5 * self.pool_depth], material='pool_wall')
        for y_ln in (-2.0, 0.0, 2.0): xml_geom(wb, f'lane_{y_ln:+.0f}', 'box', pos=[pcx, y_ln, -self.pool_depth + 0.16], size=[phx - 0.4, 0.08, 0.01], material='lane_white')
        xml_geom(wb, 'water_surface', 'box', pos=[pcx, 0.0, -0.02], size=[phx, self.pool_half_w, 0.02], material='pool_water')
        xml_geom(wb, 'entry_ring_inner', 'cylinder', pos=[2.55, 0.0, 0.002], size=[0.32, 0.002], material='target_ring')
        if (pel := wb.find("body[@name='pelvis']")) is not None:
            ET.SubElement(pel, 'camera', {'name': 'studio_follow', 'mode': 'track', 'pos': '0.35 -3.60 0.25', 'xyaxes': '0.995 0.098 0.000 -0.007 0.070 0.998', 'fovy': '46'})
        xml_camera(wb, 'studio_iso', '7.60 -13.20 6.40', '0.880 0.475 0.000 -0.048 0.089 0.995', 52)
        xml_camera(wb, 'studio_profile', '1.40 -14.80 5.30', '1 0 0 0 0 1', 50)
        return finalize_studio_scene(root, out_xml)


class DivingRobot(G1TaskRobot):
    def __init__(self, config_path: str | Path | None = None):
        super().__init__(config_path or 'g1', gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
        self.hand_frames = {'LH': self.add_contact_frame('left_dive_tip', self.hand_link_frames['LH'], [0.155, -0.024, 0.0]), 'RH': self.add_contact_frame('right_dive_tip', self.hand_link_frames['RH'], [0.155, +0.024, 0.0])}
        self.head_frame = self.add_contact_frame('head_crown', self.tree.get_frame_id('torso_link'), [0.0, 0.0, 0.46])
    def compactness_fn(self): return super().compactness_fn(list(self.hand_frames.values()) + list(self.foot_frames.values()))
    def standing_pose(self, arena: DivingArena, x_edge: float = -0.18) -> np.ndarray:
        return self.g1_stand_pose(x_edge, arena.z_plat, hip=-0.14, sh_p=-0.30, sh_r=0.16, elb=0.45)
    def tuck_joint_target(self) -> np.ndarray:
        return self.g1_tuck_joints(hip=-1.85, knee=2.10, sh_p=-0.75, sh_r=0.38, elb=1.10, waist_p=0.25)
    def rip_entry_pose(self, x_entry: float = 2.55, z_pelvis: float = 1.02) -> np.ndarray:
        q = self.tree.neutral(); q[:3], q[3:7] = [x_entry, 0.0, z_pelvis], ry_rz_quat(-5.0 * np.pi, 5.0 * np.pi)
        set_joints(self, q, [('hip_pitch_joint', -0.02, False), ('knee_joint', 0.03, False), ('ankle_pitch_joint', 0.42, False), ('shoulder_pitch_joint', -2.95, False), ('shoulder_roll_joint', 0.44, True), ('shoulder_yaw_joint', 0.0, True), ('elbow_joint', 1.50, False)], sym=True, clip_margin=0.03)
        oMf_p = self.tree.frame_placements(q)[3]; q[2] -= min(float(oMf_p[self.hand_frames['LH']][2]), float(oMf_p[self.hand_frames['RH']][2])) + 0.04; return q

    def symbolic(self, arena: DivingArena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        f_foot = ca.SX.sym('f_foot', 18)
        all_clr = list(self.body_spheres) + [(fid, rad, 'hand') for nm in HAND_NAMES for fid, rad in self.hand_mesh_spheres[nm]]
        out = {**base, 'inv_dyn_plat': ca.Function('inv_dyn_plat', [q, v, a, f_foot], [rnea - jac_wrench(jac, self.foot_frames, FOOT_PTS, f_foot)]),
               'hand_tips': ca.Function('hand_tips', [q], [ca.vertcat(oMf_p[self.hand_frames['LH']], oMf_p[self.hand_frames['RH']])]),
               'tower_clear_flight': self.clear_fn('tcf', q, oMf_p, all_clr + list(self.foot_spheres), lambda p, rad: arena.sx_tower_clearance(p, rad, False)),
               'tower_clear_plat': self.clear_fn('tcp', q, oMf_p, all_clr, lambda p, rad: arena.sx_tower_clearance(p, rad, True))}
        self._sym_cache[arena] = out; return out


@dataclass
class Phase: name: str; mode: str; n: int; T: tuple[float, float]
@dataclass
class DivingProblem: robot: DivingRobot; arena: DivingArena; phases: list[Phase]; q_start: np.ndarray; q_entry: np.ndarray; q_tuck_j: np.ndarray


def make_problem() -> DivingProblem:
    r, a = DivingRobot('g1'), DivingArena()
    return DivingProblem(r, a, [Phase('platform_takeoff', 'platform', 10, (0.35, 0.75)), Phase('aerial_5355b', 'flight', 26, (0.95, 1.55)), Phase('rip_entry', 'flight', 12, (0.28, 0.58))],
                         r.standing_pose(a, -0.18), r.rip_entry_pose(2.55), r.tuck_joint_target())


def build_motion_spec(pb: DivingProblem) -> MotionSpec:
    r, arena = pb.robot, pb.arena; fn, t = r.symbolic(arena), r.tree
    foot_fids = tuple(r.foot_frames[nm] for nm in FOOT_PTS)
    vel_fids = (t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link'))
    q_wp = [ry_rz_quat(th * np.pi, ps * np.pi) for th, ps in ((-0.85, 0.35), (-1.75, 1.45), (-2.65, 2.85), (-3.45, 4.10), (-4.15, 4.85), (-4.60, 4.98), (-5.00, 5.00))]
    body = BodySpec(name='g1', robot=r, q_nom=pb.q_start.copy(), h_ref=0.78)
    phases = []
    for ip, p in enumerate(pb.phases):
        n, contacts, goals = p.n, (), []
        clearances = [ClearanceSpec(('g1',), fn['selfcol'], 0.002, 'both')] if fn['selfcol'] is not None else []
        if p.mode == 'platform':
            contacts = (ContactSpec('platform', 'g1', 'surface', frame_ids=foot_fids, vel_frame_ids=vel_fids, z_plane=arena.z_plat, pos_tol=3e-3, friction=arena.friction, skip_start_fixed=True, skip_end_fixed_v=False),)
            clearances.append(ClearanceSpec(('g1',), fn['tower_clear_plat'], 0.025, 'both'))
            goals = [StateFix('g1', q=pb.q_start, v=np.zeros(r.nv), at='start'), BoxGoal('g1', 0, 1.10, 2.80, at='end', is_vel=True), BoxGoal('g1', 2, 1.60, 4.40, at='end', is_vel=True), BoxGoal('g1', 4, -9.0, -2.5, at='end', is_vel=True)]
        elif ip == 1:
            clearances += [ClearanceSpec(('g1',), fn['tower_clear_flight'], 0.030, 'nodes', slice(2, n + 1), skip_first=False), ClearanceSpec(('g1',), fn['tower_clear_flight'], 0.030, 'mid', slice(2, n))]
            goals = [g for idx, qref in ((5, q_wp[0]), (10, q_wp[1]), (15, q_wp[2]), (20, q_wp[3]), (26, q_wp[4])) for g in (QuatCone('g1', qref, 0.35, at=idx), BoxGoal('g1', 0, 0.20, 4.80, at=idx), BoxGoal('g1', 2, 1.50, INF, at=idx))]
            goals += [RotEntry('g1', 2, 2, -INF, -0.45, at=5), RotEntry('g1', 1, 1, -INF, -0.45, at=15), PostureHint('g1', pb.q_tuck_j, slice(6, 21))]
        else:
            clearances += [ClearanceSpec(('g1',), fn['tower_clear_flight'], 0.030, 'both'), ClearanceSpec(('g1',), fn['tower_clear_flight'], 0.015, 'interior')]
            goals = [QuatCone('g1', q_wp[5], 0.45, at=5), QuatCone('g1', q_wp[6], 0.992, at='end'), RotEntry('g1', 2, 2, -INF, -0.994, at='end'),
                     FrameGoal('g1', r.hand_frames['LH'], 2, -0.10, 0.02, at='end'), FrameGoal('g1', r.hand_frames['RH'], 2, -0.10, 0.02, at='end'),
                     BoxGoal('g1', 0, 1.60, 4.60, at='end'), BoxGoal('g1', 1, -0.35, 0.35, at='end'), JointBox('g1', pb.q_entry[r.iq], tol=0.35, at='end'), PostureHint('g1', pb.q_entry[r.iq], slice(4, n + 1))]
        phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clearances), tuple(goals), q_nom_override={'g1': pb.q_entry if ip == 2 else pb.q_start},
                                tuck_bodies={'g1': 1.0} if ip == 1 else {}, sym_scale={'g1': 0.0 if ip == 1 else 1.0}, metadata={'mode': p.mode}))
    return MotionSpec('diving', (body,), tuple(phases), DimensionlessCostCfg())


def build(pb: DivingProblem): return compile_build(pb, build_motion_spec)


def initial_guess(pb: DivingProblem) -> list[dict]:
    r, a, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena); p0, p1, p2 = pb.phases; T0, T1, T2 = 0.50, 1.28, 0.40
    t0 = np.linspace(0.0, T0, p0.n + 1); q_cr, q_to = pb.q_start.copy(), pb.q_start.copy()
    set_joints(r, q_cr, [('hip_pitch_joint', -1.05, False), ('knee_joint', 1.65, False), ('ankle_pitch_joint', -0.60, False), ('shoulder_pitch_joint', 0.45, False), ('elbow_joint', 0.50, False)], sym=True, clip_margin=0.03)
    set_joints(r, q_to, [('hip_pitch_joint', -0.05, False), ('knee_joint', 0.08, False), ('ankle_pitch_joint', 0.25, False), ('shoulder_pitch_joint', -2.35, False), ('shoulder_roll_joint', 0.44, True), ('elbow_joint', 0.90, False)], sym=True, clip_margin=0.03)
    q_cr, q_to = r.place_soles_on(q_cr, np.array([-0.18, 0.0, a.z_plat])), r.place_soles_on(q_to, np.array([-0.16, 0.0, a.z_plat]))
    Q0 = np.zeros((r.nq, p0.n + 1))
    for k, sk in enumerate(t0 / T0):
        Q0[:, k] = (1.0 - sk) * pb.q_start + sk * q_to + 0.65 * (np.sin(np.pi * sk) ** 2) * (q_cr - 0.5 * (pb.q_start + q_to))
        Q0[3:7, k] = align_quat_hemi(ry_rz_quat(-0.12 * sk, 0.0), Q0[3:7, k - 1] if k > 0 else pb.q_start[3:7])
        Q0[:, k] = r.place_soles_on(Q0[:, k], np.array([-0.18 + 0.02 * sk, 0.0, a.z_plat]))
    Q0[:, 0] = pb.q_start; V0, A0 = fd_vel_acc(r.tree, Q0, t0, v0=0.0); L0 = np.zeros((18, p0.n + 1)); L0[2::3, :] = r.mass * G / 6
    T_air = T1 + T2; c0, c_end = np.array(fn['com'](Q0[:, -1])).ravel(), np.array(fn['com'](pb.q_entry)).ravel()
    vx, vz = (c_end[0] - c0[0]) / T_air, (c_end[2] - c0[2] + 0.5 * G * T_air ** 2) / T_air
    c_mid = np.array([c0[0] + vx * T1, 0.0, c0[2] + vz * T1 - 0.5 * G * T1 ** 2])
    q_mid = pb.q_entry.copy(); q_mid[:3], q_mid[3:7] = c_mid, ry_rz_quat(-4.15 * np.pi, 4.85 * np.pi)
    q_mid[r.iq] = 0.55 * pb.q_tuck_j + 0.45 * pb.q_entry[r.iq]; q_mid[:3] += c_mid - np.array(fn['com'](q_mid)).ravel()
    Q1, V1, A1 = ballistic_flight_guess(r, fn['com'], Q0[:, -1], q_mid, p1.n, T1, -0.12, -4.15 * np.pi, 0.0, 4.85 * np.pi, q_tuck=pb.q_tuck_j, amp=0.90, twist_win=(0.08, 0.95))
    Q2, V2, A2 = ballistic_flight_guess(r, fn['com'], Q1[:, -1], pb.q_entry, p2.n, T2, -4.15 * np.pi, -5.0 * np.pi, 4.85 * np.pi, 5.0 * np.pi, q_tuck=None, amp=0.0)
    return [dict(Q=Q0, V=V0, A=A0, L=L0, T=T0), dict(Q=Q1, V=V1, A=A1, L=np.zeros((0, p1.n + 1)), T=T1), dict(Q=Q2, V=V2, A=A2, L=np.zeros((0, p2.n + 1)), T=T2)]


def solve(pb: DivingProblem, guess=None, max_iter: int = 1200, tol: float = 1e-6, verbose: bool = True, ipopt=None):
    return solve_unified(pb, build_motion_spec, initial_guess, 'g1', _CMAP, guess=guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt)


def audit_trajectory(pb: DivingProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena); mg = r.mass * G
    def _extra(tr, _ser, s):
        t, Q, V, modes = tr['t'], tr['Q'], tr['V'], tr['modes']
        entry_tilt_deg = float(np.degrees(np.arccos(np.clip(-Rot.from_quat(Q[-1, 3:7]).as_matrix()[2, 2], -1.0, 1.0))))
        ht_end = np.array(fn['hand_tips'](Q[-1])).ravel(); air_idx = np.where(np.array([str(m) == 'flight' for m in modes])[:-1])[0]; dt_air = np.diff(t)[air_idx]
        om_b, om_w = V[air_idx, 3:6], np.array([Rot.from_quat(Q[i, 3:7]).apply(V[i, 3:6]) for i in air_idx])
        return dict(platform_height_m=float(arena.z_plat), apex_pelvis_z_m=float(np.max(Q[:, 2])), entry_x_m=float(Q[-1, 0]), entry_hand_z_m=float(min(ht_end[2], ht_end[5])),
                    entry_vertical_tilt_deg=entry_tilt_deg, somersault_revolutions=float(abs(np.sum(om_w[:, 1] * dt_air)) / (2.0 * np.pi)),
                    twist_revolutions=float(abs(np.sum(om_b[:, 2] * dt_air)) / (2.0 * np.pi)), total_3d_revolutions=float(np.sum(np.linalg.norm(om_b, axis=1) * dt_air) / (2.0 * np.pi)),
                    min_tower_clear_mm=s['min_env_clear_mm'], max_mujoco_tower_pen_mm=s['max_mujoco_env_pen_mm'])
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: fn['inv_dyn_plat'] if m == 'platform' else fn['inv_dyn_flight'],
        force_for_mode=lambda m, tr, idx: tr['F_foot'][idx] if m == 'platform' else None, env_body_names=('diving_tower',), nonfoot_modes=('platform',),
        cone_viol_fn=lambda i, m, tr: pyramid_cone_viol(tr['F_foot'][i], arena.friction, len(FOOT_PTS)) / mg if m == 'platform' else 0.0,
        env_clear_fn={'platform': fn['tower_clear_plat'], 'flight': fn['tower_clear_flight']}, selfcol_fn=fn['selfcol'], extra_summary_fn=_extra,
    )


def run_extension(out_dir: Path | None = None, max_iter: int | None = None, fps: int = 30, render_only: bool = False, verbose: bool = True) -> dict:
    return run_single_body_task(
        'diving', make_problem(), solve, audit_trajectory, {'F_foot': 18}, lambda o, gi, m, v: o['F_foot'].__setitem__(gi, v) if m == 'platform' else None,
        out_dir=out_dir or DEFAULT_OUT_DIR, max_iter=max_iter, cams={'iso': 'studio_iso', 'follow': 'studio_follow', 'profile': 'studio_profile'},
        poster_t_fn=lambda tr: tr['phase_edges'][1] + 0.55 * (tr['phase_edges'][2] - tr['phase_edges'][1]),
        strip_t_fn=lambda tr: [0.0, 0.5 * tr['phase_edges'][1], tr['phase_edges'][1]] + [tr['phase_edges'][1] + f * (tr['phase_edges'][2] - tr['phase_edges'][1]) for f in (0.14, 0.28, 0.44, 0.60, 0.76, 0.92)] + [tr['phase_edges'][2] + 0.35 * (tr['phase_edges'][3] - tr['phase_edges'][2]), tr['phase_edges'][2] + 0.75 * (tr['phase_edges'][3] - tr['phase_edges'][2]), float(tr['t'][-1])],
        strip_labels=['1. 10m Edge', '2. Press & Load', '3. Reverse Launch', '4. Somersault 0.5', '5. Twist Kick-In', '6. 1.25 Somersault', '7. Peak Spin', '8. 2.0 + Twist', '9. Spot Pool', '10. Open Out', '11. Pencil Line', '12. Rip Entry'],
        save_keys=['t', 'Q', 'V', 'A', 'F_foot', 'modes', 'phase_names', 'phase_idx', 'phase_edges'], fps=fps, hold_start_s=0.30, render_only=render_only, verbose=verbose,
    )


if __name__ == '__main__':
    run_extension()
