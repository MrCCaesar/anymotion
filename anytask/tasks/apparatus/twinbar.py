"""Unitree G1 Olympic Twin High-Bar Acrobatics (`python -m anytask twinbar`)."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import casadi as ca
import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation as Rot
from anytask import (
    ApparatusRobot, Capsule, FOOT_PTS, G, HAND_NAMES, INF, Plane, Scene,
    align_quat_hemi, audit_single_body_250hz, ballistic_flight_guess, default_out_dir, fd_vel_acc,
    finalize_studio_scene, init_studio_scene, interp_q, jac_wrench, kin_fn, np_capsule_dist,
    pyramid_cone_viol, ry_rz_quat, set_joints, solve_pose_ik, xml_camera, xml_geom, xml_lights, xml_materials,
)
from anytask.apparatus import compile_build, run_single_body_task, solve_unified
from anyto.unified import (
    BodySpec, BoxGoal, ClearanceSpec, ContactSpec, DimensionlessCostCfg, JointBox, MotionSpec,
    PhaseSpec, PostureHint, QuatCone, RotEntry, StateFix,
)

DEFAULT_OUT_DIR = default_out_dir('twinbar')


@dataclass(frozen=True)
class TwinBarArena:
    x_bar1: float = 0.0; x_bar2: float = 2.30; z_bar1: float = 2.60; z_bar2: float = 2.60
    width: float = 1.50; bar_radius: float = 0.016; post_radius: float = 0.032; friction: float = 0.90; grip_max_n: float = 1050.0; mat_x_min: float = 2.95; mat_x_max: float = 6.20

    def bar_center(self, bar_id: int) -> np.ndarray:
        return np.array([self.x_bar1 if bar_id == 1 else self.x_bar2, 0.0, self.z_bar1 if bar_id == 1 else self.z_bar2], float)

    def all_capsules(self) -> list[tuple[str, np.ndarray, np.ndarray, float]]:
        caps, hw = [], 0.5 * self.width
        for bid in (1, 2):
            c = self.bar_center(bid); caps.append((f'high_bar_{bid}', np.array([c[0], -hw, c[2]]), np.array([c[0], hw, c[2]]), self.bar_radius))
            caps += [(f'post_{bid}_{nm}', np.array([c[0], s * hw, 0.0]), np.array([c[0], s * hw, c[2] + 0.08]), self.post_radius) for s, nm in ((+1, 'posY'), (-1, 'negY'))]
        return caps

    def scene(self) -> Scene:
        prims, hw = [Plane('floor')], 0.5 * self.width
        for bid, bmat, pmat in ((1, 'steel_bar1', 'post_mat1'), (2, 'steel_bar2', 'post_mat2')):
            c = self.bar_center(bid)
            prims.append(Capsule(f'high_bar_{bid}', (c[0], -hw, c[2]), (c[0], hw, c[2]), self.bar_radius, material=bmat, friction=self.friction))
            prims += [Capsule(f'post_{bid}_{nm}', (c[0], s * hw, 0.0), (c[0], s * hw, c[2] + 0.08), self.post_radius, material=pmat, friction=self.friction) for s, nm in ((+1, 'posY'), (-1, 'negY'))]
        return Scene(prims)

    def sx_min_clearance(self, p: ca.SX, sphere_radius: float, exclude_bar: int | None = None, include_floor: bool = True, ks_beta: float = 400.0) -> ca.SX:
        return self.scene().sx_min_clearance(p, sphere_radius, exclude=([] if include_floor else ['floor']) + ([f'high_bar_{exclude_bar}'] if exclude_bar is not None else []), beta=ks_beta)

    def min_clearance_np(self, p: np.ndarray, sphere_radius: float, exclude_bar: int | None = None, include_floor: bool = True) -> tuple[float, str]:
        cand = ([(float(p[2] - sphere_radius), 'floor')] if include_floor else []) + [(np_capsule_dist(p, a, b, rad) - float(sphere_radius), tag) for tag, a, b, rad in self.all_capsules() if tag != f'high_bar_{exclude_bar}']
        return min(cand, default=(np.inf, 'none'))

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction, add_floor=True)
        xml_materials(asset, [('steel_bar1', '0.52 0.56 0.62 1.0', 0.85, 0.8), ('steel_bar2', '0.90 0.66 0.16 1.0', 0.85, 0.8), ('post_mat1', '0.20 0.25 0.34 1.0', 0.35, 0.4), ('post_mat2', '0.58 0.26 0.18 1.0', 0.35, 0.4),
                              ('cable_mat', '0.42 0.46 0.52 0.55', 0.2, 0.2), ('landing_mat', '0.16 0.40 0.74 1.0', 0.12, 0.1), ('mat_stripe', '0.96 0.97 0.99 1.0', 0.1, 0.1), ('safety_mat', '0.32 0.37 0.45 1.0', 0.08, 0.1)])
        xml_lights(wb, [('1.0 -4.5 6.0', '0.2 0.6 -1.0', '0.80 0.80 0.80', True), ('5.5 3.0 5.5', '-0.4 -0.4 -1.0', '0.45 0.45 0.45', False)])
        mx, mhx = 0.5 * (self.mat_x_min + self.mat_x_max), 0.5 * (self.mat_x_max - self.mat_x_min)
        xml_geom(wb, 'bar_zone_carpet', 'box', pos=[0.5 * (self.x_bar1 + self.x_bar2), 0, -0.009], size=[0.5 * (self.x_bar2 - self.x_bar1) + 0.55, 1.05, 0.010], material='safety_mat')
        xml_geom(wb, 'gym_landing_mat', 'box', pos=[mx, 0, -0.009], size=[mhx, 1.15, 0.010], material='landing_mat')
        xml_geom(wb, 'gym_mat_centerline', 'box', pos=[mx, 0, 0.0015], size=[mhx - 0.14, 0.028, 0.0008], material='mat_stripe')
        ab, hw = ET.SubElement(wb, 'body', {'name': 'twinbar_apparatus', 'pos': '0 0 0'}), 0.5 * self.width
        self.scene().emit_xml(ab)
        for bid in (1, 2):
            c = self.bar_center(bid)
            for s, sn in ((+1, 'posY'), (-1, 'negY')):
                xml_geom(ab, f'guy_{bid}_{sn}', 'capsule', fromto=([c[0], s * hw, c[2] + 0.08], [c[0] + (-1.25 if bid == 1 else +1.25), s * (hw + 0.95), 0.0]), size=0.006, material='cable_mat')
        xml_camera(wb, 'side_profile', '1.95 -6.60 2.05', '1 0 0 0 0 1'); xml_camera(wb, 'side_iso', '-1.15 -5.60 2.40', '0.86 -0.51 0.00 0.06 0.09 0.994'); xml_camera(wb, 'front_iso', '5.85 -4.60 2.30', '0.67 0.74 0.00 -0.07 0.06 0.996')
        return finalize_studio_scene(root, out_xml)


class TwinBarRobot(ApparatusRobot):
    def __init__(self, config_path: str | Path | None = None):
        super().__init__(config_path or 'g1', gym_limits=True, add_spec_frames=True)
        self.hand_frames = {'LH': self.add_contact_frame('left_bar_grip_seat', self.hand_link_frames['LH'], [0.112, -0.039, 0.0]), 'RH': self.add_contact_frame('right_bar_grip_seat', self.hand_link_frames['RH'], [0.112, +0.039, 0.0])}
    def compactness_fn(self): return super().compactness_fn(list(self.hand_frames.values()) + list(self.foot_frames.values()))

    def hanging_pose(self, arena: TwinBarArena, bar_id: int = 1, pitch_rad: float = 0.0, grip_half_width: float = 0.14) -> np.ndarray:
        bar_c, R_p = arena.bar_center(bar_id), Rot.from_euler('y', pitch_rad); q0 = self.q_from(bar_c + R_p.apply(np.array([-0.03, 0.0, -0.71])), R_p.as_quat(), np.zeros(self.nj))
        set_joints(self, q0, [('shoulder_pitch_joint', -2.95, False), ('shoulder_roll_joint', 0.45, True), ('elbow_joint', 1.52, False), ('wrist_roll_joint', 1.40, True), ('knee_joint', 0.05, False), ('ankle_pitch_joint', 0.25, False)], sym=True)
        fn, f_test, des_x = self.symbolic(arena), np.tile(800.0 * R_p.apply([0, 0, 1.0]), 2), R_p.apply([0, 0, 1.0])
        all_hs = [(fid, rad) for nm in HAND_NAMES for fid, rad in self.hand_mesh_spheres[nm]]
        def res(q, z):
            _, _, oMf_R, oMf_p = self.tree.frame_placements(q); p_lh, p_rh = oMf_p[self.hand_frames['LH']], oMf_p[self.hand_frames['RH']]
            tau = np.array(fn['inv_dyn_bar'](q, np.zeros(self.nv), np.zeros(self.nv), f_test)).ravel()[self.iv]
            return np.concatenate([60.0 * np.array([p_lh[0] - bar_c[0], p_lh[2] - bar_c[2], p_rh[0] - bar_c[0], p_rh[2] - bar_c[2]]),
                10.0 * np.array([p_lh[1] - grip_half_width, p_rh[1] + grip_half_width]), 15.0 * (tau / self.tau_max), 30.0 * np.maximum(0.0, 0.94 - np.array(fn['hand_ori'](q)).ravel()),
                8.0 * (oMf_R[self.hand_link_frames['LH']][:, 0] - des_x), 8.0 * (oMf_R[self.hand_link_frames['RH']][:, 0] - des_x), 12.0 * np.array([q[1], z[3], z[5]]), 2.0 * np.array([z[4]]),
                np.asarray([12.0 * (q[self.iq[i]] - s * q[self.iq[j]]) for i, j, s in self.mirror if i < j]),
                np.asarray([50.0 * max(0.0, 0.020 - arena.min_clearance_np(oMf_p[fid], rad)[0]) for fid, rad, _ in self.body_spheres]),
                np.asarray([60.0 * max(0.0, 0.002 - arena.min_clearance_np(oMf_p[fid], rad)[0]) for fid, rad in all_hs])])
        q_out = solve_pose_ik(self, q0, res, pos_box=([-0.30, -0.08, -0.30], [0.30, 0.08, 0.30]), rot_box=([-0.35] * 3, [0.35] * 3), q_margin=5e-3, max_nfev=300)
        q_out[3:7] = align_quat_hemi(q_out[3:7], np.array([0.0, np.sin(0.5 * pitch_rad), 0.0, np.cos(0.5 * pitch_rad)])); return q_out

    def crouch_pose(self, x_land: float = 4.20) -> np.ndarray:
        return self.make_pose([x_land, 0.0, 0.0], 0.56, 0.0, 0.22, [('hip_pitch_joint', -1.12, False), ('knee_joint', 1.65, False), ('ankle_pitch_joint', -0.75, False), ('shoulder_pitch_joint', -0.75, False), ('shoulder_roll_joint', 0.35, True), ('elbow_joint', 0.85, False)], extra_specs=[('waist_pitch_joint', 0.15)])
    def standing_pose(self, x_land: float = 4.20) -> np.ndarray:
        return self.make_pose([x_land, 0.0, 0.0], 0.78, 0.0, 0.0, [('hip_pitch_joint', -0.18, False), ('knee_joint', 0.36, False), ('ankle_pitch_joint', -0.18, False), ('shoulder_pitch_joint', -2.25, False), ('shoulder_roll_joint', 0.48, True), ('elbow_joint', 1.40, False)])

    def symbolic(self, arena: TwinBarArena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        t, f_bar, f_land = self.tree, ca.SX.sym('f_bar', 6), ca.SX.sym('f_land', 18)
        ori_rows = [sgn * ca.mtimes(oMi_R[t.frames[self.hand_link_frames[nm]].parent_joint], ca.DM(t.frames[self.hand_link_frames[nm]].R))[1, 2] for nm, sgn in (('LH', -1.0), ('RH', +1.0))]
        hs_all = [(fid, rad) for nm in HAND_NAMES for fid, rad in self.hand_mesh_spheres[nm]]
        hclr = lambda ex: self.clear_fn(f'hclr_{ex}', q, oMf_p, hs_all, lambda p, rad: arena.sx_min_clearance(p, rad, ex, True, 500.0))
        out = {**base, 'inv_dyn_bar': ca.Function('inv_dyn_bar', [q, v, a, f_bar], [rnea - jac_wrench(jac, self.hand_frames, HAND_NAMES, f_bar)]),
               'inv_dyn_land': ca.Function('inv_dyn_land', [q, v, a, f_land], [rnea - jac_wrench(jac, self.foot_frames, FOOT_PTS, f_land)]),
               'hand_kin': kin_fn('hand_kin', q, v, oMf_p, jac, self.hand_frames, HAND_NAMES), 'hand_ori': ca.Function('hand_ori', [q], [ca.vertcat(*ori_rows)]),
               'body_clear': ca.Function('body_clear', [q], [ca.vertcat(*[arena.sx_min_clearance(oMf_p[fid], rad, None, True) for fid, rad, _ in self.body_spheres], *[arena.sx_min_clearance(oMf_p[fid], rad, None, False) for fid, rad, _ in self.foot_spheres])]),
               'foot_floor': ca.Function('foot_floor', [q], [ca.vertcat(*[oMf_p[self.foot_frames[nm]][2] for nm in FOOT_PTS])]),
               'hand_clear_all': hclr(None), 'hand_clear_nb1': hclr(1), 'hand_clear_nb2': hclr(2)}
        self._sym_cache[arena] = out; return out


@dataclass
class Phase: name: str; mode: str; n: int; T: tuple[float, float]
@dataclass
class TwinBarProblem: robot: TwinBarRobot; arena: TwinBarArena; phases: list[Phase]; q_hang1: np.ndarray; q_top1: np.ndarray; q_hang2: np.ndarray; q_crouch: np.ndarray; q_land: np.ndarray; grip_half_width: float = 0.14


def make_problem(x_land_nom: float = 4.95) -> TwinBarProblem:
    r, a = TwinBarRobot('g1'), TwinBarArena(); qh1, qt1 = r.hanging_pose(a, 1, 0.0, 0.14), r.hanging_pose(a, 1, -np.pi - 0.16, 0.14)
    qh2 = qh1.copy(); qh2[0] += a.x_bar2 - a.x_bar1; qh2[2] += a.z_bar2 - a.z_bar1
    phases = [Phase('bar1_giant_whip', 'bar1', 14, (0.80, 2.20)), Phase('kovacs_transfer', 'flight', 18, (0.55, 1.40)), Phase('bar2_giant_whip', 'bar2', 14, (0.30, 1.40)),
              Phase('double_backflip_twist', 'flight', 22, (0.85, 1.65)), Phase('deep_crouch_salute', 'land', 14, (0.75, 1.50))]
    return TwinBarProblem(r, a, phases, qh1, qt1, qh2, r.crouch_pose(x_land_nom), r.standing_pose(x_land_nom), 0.14)


def build_motion_spec(pb: TwinBarProblem) -> MotionSpec:
    r, arena = pb.robot, pb.arena; fn, t = r.symbolic(arena), r.tree
    hand_fids, foot_fids = tuple(r.hand_frames[nm] for nm in HAND_NAMES), tuple(r.foot_frames[nm] for nm in FOOT_PTS)
    vel_fids = (t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link'))
    q_kov_inv1, q_kov_full, q_kov_inv2 = (ry_rz_quat(th, 0.0) for th in (-3 * np.pi, -4 * np.pi, -5 * np.pi))
    q_tw_inv1, q_tw_mid, q_tw_spin, q_tw_inv2, q_tw_end = (ry_rz_quat(th, ps) for th, ps in ((-7.20 * np.pi, 0.05 * np.pi), (-8.15 * np.pi, 0.35 * np.pi), (-8.85 * np.pi, 1.05 * np.pi), (-9.15 * np.pi, 1.35 * np.pi), (-10.0 * np.pi, 2.00 * np.pi)))
    body = BodySpec(name='g1', robot=r, q_nom=pb.q_land.copy(), h_ref=float(pb.q_land[2]))
    phases: list[PhaseSpec] = []
    for ip, p in enumerate(pb.phases):
        n, is_bar = p.n, p.mode in ('bar1', 'bar2'); bar_id = 1 if p.mode == 'bar1' else (2 if p.mode == 'bar2' else None)
        contacts, clr = (), [ClearanceSpec(('g1',), fn['body_clear'], 0.015, at='both'), ClearanceSpec(('g1',), fn['selfcol'], 0.0, at='both'), ClearanceSpec(('g1',), fn['body_clear'], 0.010, at='interior')]
        if is_bar:
            contacts = (ContactSpec(p.mode, 'g1', 'bar_grip', frame_ids=hand_fids, bar_center=tuple(float(x) for x in arena.bar_center(bar_id)), y_bounds=((0.10, 0.28), (-0.28, -0.10)), grip_max_n=arena.grip_max_n, friction=arena.friction, pos_tol=4e-3, ori_fn=fn['hand_ori'], ori_min=0.88),)
            clr += [ClearanceSpec(('g1',), fn[f'hand_clear_nb{bar_id}'], 0.010, at='both', skip_first=False), ClearanceSpec(('g1',), fn['foot_floor'], 0.020, at='both', skip_first=False)]
        elif p.mode == 'land':
            contacts = (ContactSpec('land', 'g1', 'surface', frame_ids=foot_fids, vel_frame_ids=vel_fids, z_plane=0.0, pos_tol=3e-3, box_xy=((arena.mat_x_min, arena.mat_x_max), (-0.75, 0.75)), friction=arena.friction, skip_start_fixed=False),)
            clr.append(ClearanceSpec(('g1',), fn['hand_clear_all'], 0.015, at='both'))
        elif ip == 1:
            clr += [ClearanceSpec(('g1',), fn[k], lb, at=at, knot_slice=sl, skip_first=False) for k, lb, at, sl in [
                ('hand_clear_nb1', 0.010, 'nodes', slice(0, 1)), ('hand_clear_all', 0.002, 'nodes', slice(1, 2)), ('hand_clear_all', 0.012, 'nodes', slice(2, n - 1)),
                ('hand_clear_all', 0.002, 'nodes', slice(n - 1, n)), ('hand_clear_nb2', 0.010, 'nodes', slice(n, n + 1)), ('hand_clear_nb1', 0.010, 'mid', slice(0, 1)),
                ('hand_clear_all', 0.010, 'mid', slice(1, n - 1)), ('hand_clear_nb2', 0.010, 'mid', slice(n - 1, n)), ('foot_floor', 0.018, 'both', None)]]
        else:
            clr += [ClearanceSpec(('g1',), fn[k], lb, at=at, knot_slice=sl, skip_first=False) for k, lb, at, sl in [
                ('hand_clear_nb2', 0.010, 'nodes', slice(0, 1)), ('hand_clear_all', 0.002, 'nodes', slice(1, 2)), ('hand_clear_all', 0.012, 'nodes', slice(2, n)),
                ('hand_clear_nb2', 0.010, 'mid', slice(0, 1)), ('hand_clear_all', 0.010, 'mid', slice(1, n)), ('foot_floor', 0.018, 'nodes', slice(0, n)), ('foot_floor', 0.018, 'mid', None)]]
        goals = {
            0: [StateFix('g1', q=pb.q_top1, v=np.zeros(r.nv), at='start'), BoxGoal('g1', 2, -INF, arena.z_bar1 - 0.25, at=10), BoxGoal('g1', 0, arena.x_bar1 + 0.35, arena.x_bar1 + 1.05, at='end'),
                BoxGoal('g1', 0, 1.15, 4.50, at='end', is_vel=True), BoxGoal('g1', 2, 2.90, 7.50, at='end', is_vel=True), BoxGoal('g1', 4, -9.50, -3.50, at='end', is_vel=True)],
            1: [QuatCone('g1', q_kov_inv1, 0.55, at=4), BoxGoal('g1', 2, arena.z_bar1 - 0.15, INF, at=4), QuatCone('g1', q_kov_full, 0.55, at=9), BoxGoal('g1', 2, arena.z_bar1 + 0.15, INF, at=9),
                BoxGoal('g1', 0, arena.x_bar1 + 0.70, arena.x_bar2 - 0.40, at=9), QuatCone('g1', q_kov_inv2, 0.55, at=13), BoxGoal('g1', 2, arena.z_bar2 - 0.25, INF, at=13)],
            2: [BoxGoal('g1', 0, arena.x_bar2 - 1.00, arena.x_bar2 - 0.10, at=0), BoxGoal('g1', 2, arena.z_bar2 - 1.00, arena.z_bar2 + 0.05, at=0), BoxGoal('g1', 2, -INF, arena.z_bar2 - 0.45, at=6),
                BoxGoal('g1', 0, arena.x_bar2 + 0.30, arena.x_bar2 + 1.05, at='end'), BoxGoal('g1', 0, 0.90, 4.00, at='end', is_vel=True), BoxGoal('g1', 2, 3.20, 7.80, at='end', is_vel=True), BoxGoal('g1', 4, -10.50, -3.80, at='end', is_vel=True)],
            3: [RotEntry('g1', 2, 2, -INF, -0.45, at=5), QuatCone('g1', q_tw_inv1, 0.40, at=5), BoxGoal('g1', 2, arena.z_bar2 + 0.25, INF, at=5),
                QuatCone('g1', q_tw_mid, 0.35, at=10), BoxGoal('g1', 2, arena.z_bar2 + 0.15, INF, at=10), RotEntry('g1', 1, 1, -INF, -0.55, at=14), QuatCone('g1', q_tw_spin, 0.35, at=14),
                RotEntry('g1', 2, 2, -INF, -0.35, at=16), QuatCone('g1', q_tw_inv2, 0.35, at=16), QuatCone('g1', q_tw_end, 0.85, at='end'),
                RotEntry('g1', 0, 0, 0.85, INF, at='end'), RotEntry('g1', 1, 1, 0.85, INF, at='end'), RotEntry('g1', 2, 2, 0.78, INF, at='end')],
            4: [BoxGoal('g1', 2, 0.40, float(pb.q_land[2]) - 0.10, at=slice(4, 6)), StateFix('g1', v=np.zeros(r.nv), at='end'),
                BoxGoal('g1', 0, arena.mat_x_min + 0.35, arena.mat_x_max - 0.35, at='end'), BoxGoal('g1', 1, -0.20, 0.20, at='end'),
                BoxGoal('g1', 2, float(pb.q_land[2]) - 0.05, float(pb.q_land[2]) + 0.05, at='end'), QuatCone('g1', q_tw_end, 0.992, at='end'),
                JointBox('g1', pb.q_land[r.iq], tol=0.18, at='end'), PostureHint('g1', pb.q_crouch[r.iq], slice(2, 7)), PostureHint('g1', pb.q_land[r.iq], slice(9, n + 1))],
        }[ip]
        tuck_b = ({'g1': 1.0} if ip == 1 else {'g1': lambda s: (ca.sin(np.pi * s) ** 2) * (1.0 - s)}) if p.mode == 'flight' else {}
        phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clr), tuple(goals), q_nom_override={'g1': pb.q_hang1 if is_bar else pb.q_land},
                                tuck_bodies=tuck_b, sym_scale={'g1': 0.0 if ip == 3 else 1.0}, posture_scale={'g1': 0.0 if p.mode == 'land' else 1.0}, metadata={'mode': p.mode}))
    return MotionSpec(name='twinbar', bodies=(body,), phases=tuple(phases), cost=DimensionlessCostCfg())


def build(pb: TwinBarProblem):
    return compile_build(pb, build_motion_spec, set_has_impact='g1')


def solve(pb: TwinBarProblem, guess=None, max_iter: int = 3500, tol: float = 1e-6, verbose: bool = True, ipopt=None):
    return solve_unified(pb, build_motion_spec, initial_guess, cmap={'bar1': 'bar1', 'bar2': 'bar2', 'land': 'land'}, guess=guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt)


def _bar_pose_at(pb: TwinBarProblem, bar_id: int, theta: float, prev_quat: np.ndarray | None = None) -> np.ndarray:
    bar_c, qh = pb.arena.bar_center(bar_id), (pb.q_hang1 if bar_id == 1 else pb.q_hang2); q, R_th = qh.copy(), Rot.from_euler('y', theta)
    q[:3] = bar_c + R_th.apply(qh[:3] - bar_c); q[3:7] = align_quat_hemi((R_th * Rot.from_quat(qh[3:7])).as_quat(), prev_quat if prev_quat is not None else ry_rz_quat(theta, 0.0)); return q


def initial_guess(pb: TwinBarProblem) -> list[dict]:
    r, arena = pb.robot, pb.arena; mg, fn = r.mass * G, r.symbolic(arena); inv_flt, bar1_c = fn['inv_dyn_flight'], arena.bar_center(1)
    L_com, r_pb = float(bar1_c[2] - np.array(fn['com'](pb.q_hang1)).ravel()[2]), pb.q_hang1[:3] - bar1_c
    a_unit = np.zeros(r.nv); a_unit[4], a_unit[:3] = 1.0, np.cross([0, 1, 0], r_pb)
    tau_a = np.array(inv_flt(pb.q_hang1, np.zeros(r.nv), a_unit)).ravel() - np.array(inv_flt(pb.q_hang1, np.zeros(r.nv), np.zeros(r.nv))).ravel()
    L_eff = float(tau_a[4] + np.cross(r_pb, tau_a[:3])[1]) / (r.mass * L_com)
    def eval_pend(bar_id, sol_ode, t_arr, prev_q):
        bar_c, m_n = arena.bar_center(bar_id), len(t_arr); Q, V, A, F = np.zeros((r.nq, m_n)), np.zeros((r.nv, m_n)), np.zeros((r.nv, m_n)), np.zeros((6, m_n))
        for k, tk in enumerate(t_arr):
            th, om = sol_ode.sol(tk); al = -(G / L_eff) * np.sin(th); q = _bar_pose_at(pb, bar_id, float(th), prev_q); prev_q = q[3:7].copy(); r_p = q[:3] - bar_c
            v, a = np.zeros(r.nv), np.zeros(r.nv); v[4], a[4] = om, al; v[:3] = np.cross([0, om, 0], r_p); a[:3] = np.cross([0, al, 0], r_p) + np.cross([0, om, 0], v[:3])
            Q[:, k], V[:, k], A[:, k], F[:, k] = q, v, a, np.tile(0.5 * np.array(inv_flt(q, v, a)).ravel()[:3], 2)
        return Q, V, A, F, prev_q
    p0, p1, p2, p3, p4 = pb.phases
    sol0 = solve_ivp(lambda t, y: [y[1], -(G / L_eff) * np.sin(y[0])], [0.0, 3.5], [-np.pi - 0.16, -0.55], dense_output=True, max_step=0.015)
    ts0 = np.linspace(0.0, 3.5, 1501); T0 = float(np.clip(np.interp(-2.38 * np.pi, sol0.sol(ts0)[0][::-1], ts0[::-1]), 0.90, 2.20))
    Q0, V0, A0, F0, _ = eval_pend(1, sol0, np.linspace(0.0, T0, p0.n + 1), pb.q_top1[3:7].copy()); Q0[:, 0], V0[:, 0] = pb.q_top1, 0.0
    th_c2 = -5.78 * np.pi; q_c2, q_tuck = _bar_pose_at(pb, 2, th_c2, ry_rz_quat(th_c2, 0.0)), pb.q_hang1.copy()
    set_joints(r, q_tuck, [('hip_pitch_joint', -1.55, False), ('hip_roll_joint', 0.12, True), ('knee_joint', 2.05, False), ('ankle_pitch_joint', 0.25, False), ('shoulder_pitch_joint', -0.60, False), ('shoulder_roll_joint', 0.45, True), ('elbow_joint', 0.65, False)], sym=True, clip_margin=0.02)
    set_joints(r, q_tuck, [('waist_pitch_joint', 0.16)], clip_margin=0.02); q_tuck_j = q_tuck[r.iq]; T1 = 0.92; v1_0 = np.zeros(r.nv); v1_0[:6] = V0[:6, -1]
    Q1, V1, A1 = ballistic_flight_guess(r, fn['com'], Q0[:, -1], q_c2, p1.n, T1, float(sol0.sol(T0)[0]), th_c2, q_tuck=q_tuck_j, I_params=(4.8, 3.0), v0=v1_0)
    sol2 = solve_ivp(lambda t, y: [y[1], -(G / L_eff) * np.sin(y[0])], [0.0, 1.4], [th_c2, -4.60], dense_output=True, max_step=0.010)
    ts2 = np.linspace(0.0, 1.4, 1401); hit2 = np.where(sol2.sol(ts2)[0] <= -6.42 * np.pi)[0]; T2 = float(np.clip(ts2[hit2[0]] if len(hit2) else 0.40, p2.T[0] + 0.02, p2.T[1] - 0.10))
    Q2, V2, A2, F2, _ = eval_pend(2, sol2, np.linspace(0.0, T2, p2.n + 1), Q1[3:7, -1].copy()); Q2[:, 0] = Q1[:, -1]; p_bar2_imp = np.tile(0.5 * r.mass * (V2[:3, 0] - V1[:3, -1]), 2)
    com_rel2, q_td = np.array(fn['com'](Q2[:, -1])).ravel(), pb.q_crouch.copy()
    q_td[r.iq], q_td[3:7] = 0.55 * pb.q_land[r.iq] + 0.45 * pb.q_crouch[r.iq], [0, 0, 0, 1]; q_td[2] -= min(p[2] for p in r.foot_positions(q_td).values())
    com_td_z, vz2 = float(np.array(fn['com'](q_td)).ravel()[2]), max(float(V2[2, -1]), 4.35)
    T3 = float(np.clip((vz2 + np.sqrt(max(vz2 ** 2 + 2 * G * (com_rel2[2] - com_td_z), 0.5))) / G, 0.98, 1.55))
    x_td = float(np.clip(com_rel2[0] + float(np.clip(V2[0, -1], 1.25, 2.00)) * T3, arena.mat_x_min + 0.55, arena.mat_x_max - 0.55))
    q_td[0], q_td[3:7] = x_td, ry_rz_quat(-10.0 * np.pi, 2.0 * np.pi); v3_0 = np.zeros(r.nv); v3_0[:6] = V2[:6, -1]
    wt3_fn = lambda s: (lambda w: w / max(float(w.max()), 1e-6))((np.sin(np.pi * s) ** 2) * (1.0 - s))
    Q3, V3, A3 = ballistic_flight_guess(r, fn['com'], Q2[:, -1], q_td, p3.n, T3, float(sol2.sol(T2)[0]), -10.0 * np.pi, 0.0, 2.0 * np.pi, q_tuck=q_tuck_j, twist_win=(0.22, 0.94), wt_shape=wt3_fn, I_params=(4.4, 2.6), v0=v3_0)
    T4 = 1.05; t4 = np.linspace(0.0, T4, p4.n + 1); s4, qc, ql = t4 / T4, pb.q_crouch.copy(), pb.q_land.copy(); qc[0] = ql[0] = x_td
    qc[3:7], ql[3:7], Q4 = align_quat_hemi(qc[3:7], Q3[3:7, -1]), align_quat_hemi(ql[3:7], Q3[3:7, -1]), np.zeros((r.nq, p4.n + 1))
    for k, sk in enumerate(s4):
        qk = interp_q(r.tree, Q3[:, -1], qc, np.sin(0.5 * np.pi * sk / 0.35)) if sk <= 0.35 else interp_q(r.tree, qc, ql, 3 * ((sk - 0.35) / 0.65) ** 2 - 2 * ((sk - 0.35) / 0.65) ** 3)
        qk[2] -= min(p[2] for p in r.foot_positions(qk).values()); Q4[:, k] = qk
    Q4[:, 0] = Q3[:, -1]; V4, A4 = fd_vel_acc(r.tree, Q4, t4, v1=0.0); F4, p_land_imp = np.zeros((18, p4.n + 1)), np.zeros(18)
    F4[2::3, :], p_land_imp[2::3] = (mg / 6) * (1.0 + 1.4 * np.exp(-((s4 - 0.18) / 0.16) ** 2)), max(0.0, -0.25 * r.mass * V3[2, -1] / 6)
    return [dict(Q=Q0, V=V0, A=A0, T=T0, F=F0, P_imp=None), dict(Q=Q1, V=V1, A=A1, T=T1, F=None, P_imp=None), dict(Q=Q2, V=V2, A=A2, T=T2, F=F2, P_imp=p_bar2_imp), dict(Q=Q3, V=V3, A=A3, T=T3, F=None, P_imp=None), dict(Q=Q4, V=V4, A=A4, T=T4, F=F4, P_imp=p_land_imp)]


def audit_trajectory(pb: TwinBarProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena); mg = r.mass * G
    bar_names = {'high_bar_1', 'high_bar_2', 'post_1_posY', 'post_1_negY', 'post_2_posY', 'post_2_negY'}
    inv_map = {'bar1': fn['inv_dyn_bar'], 'bar2': fn['inv_dyn_bar'], 'land': fn['inv_dyn_land'], 'flight': fn['inv_dyn_flight']}
    f_ch = {'bar1': 'F_bar1', 'bar2': 'F_bar2', 'land': 'F_land'}
    def _extra(tr, _ser, s):
        t, Q, V, modes, pidx = tr['t'], tr['Q'], tr['V'], tr['modes'], tr['phase_idx']; N = len(t)
        hp_all = np.array(fn['hand_kin'].map(N)(Q.T, V.T)[0]).T; bar1_c, bar2_c = arena.bar_center(1), arena.bar_center(2)
        g_err, g_frc, h_clr = np.zeros(N), np.zeros(N), np.zeros(N)
        for i in range(N):
            m = str(modes[i])
            if m in ('bar1', 'bar2'):
                F_b, bc, hfn = (tr['F_bar1'][i], bar1_c, fn['hand_clear_nb1']) if m == 'bar1' else (tr['F_bar2'][i], bar2_c, fn['hand_clear_nb2'])
                hp = hp_all[i]; g_err[i], g_frc[i], h_clr[i] = max(np.hypot(hp[0] - bc[0], hp[2] - bc[2]), np.hypot(hp[3] - bc[0], hp[5] - bc[2])), max(np.hypot(F_b[0], F_b[2]), np.hypot(F_b[3], F_b[5])), float(np.min(np.array(hfn(Q[i]))))
            elif m == 'land': h_clr[i] = float(np.min(np.array(fn['hand_clear_all'](Q[i]))))
            else:
                e_lo, e_hi = tr['phase_edges'][pidx[i]], tr['phase_edges'][pidx[i] + 1]
                hfn = fn['hand_clear_nb1'] if (pidx[i] == 1 and t[i] - e_lo < 0.06) else (fn['hand_clear_nb2'] if ((pidx[i] == 1 and e_hi - t[i] < 0.06) or (pidx[i] == 3 and t[i] - e_lo < 0.06)) else fn['hand_clear_all'])
                h_clr[i] = float(np.min(np.array(hfn(Q[i]))))
        fwd_d = np.array([float(np.array(fn['base_rot'](Q[i]))[1, 1]) for i in range(N)])
        idx_lk, idx_rk = r.iq[r.names.index('left_knee_joint')], r.iq[r.names.index('right_knee_joint')]; lm, p3m = (pidx == 4), (pidx == 3)
        return dict(max_pelvis_z_m=float(np.max(Q[:, 2])), landing_x_m=float(Q[-1, 0]), max_grip_force_n=float(np.max(g_frc)), max_grip_pos_err_mm=float(np.max(g_err) * 1000.0),
                    min_body_clear_mm=s['min_env_clear_mm'], min_hand_clear_mm=float(np.min(h_clr) * 1000.0), max_mujoco_bar_pen_mm=s['max_mujoco_env_pen_mm'],
                    min_p3_twist_fwd_dot=float(np.min(fwd_d[p3m])) if np.any(p3m) else 1.0, max_landing_knee_deg=float(np.max(np.degrees(0.5 * (Q[lm, idx_lk] + Q[lm, idx_rk])))) if np.any(lm) else 0.0,
                    landing_pelvis_dip_cm=float((Q[-1, 2] - np.min(Q[lm, 2])) * 100.0) if np.any(lm) else 0.0)
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: inv_map[m], force_for_mode=lambda m, tr, idx: tr[f_ch[m]][idx] if m in f_ch else None,
        env_geom_filter=lambda mm, gi: (mm.geom(gi).name or '') in bar_names,
        cone_viol_fn=lambda i, m, tr: pyramid_cone_viol(tr['F_land'][i], arena.friction, len(FOOT_PTS)) / mg if m == 'land' else 0.0,
        env_clear_fn={'*': fn['body_clear']}, selfcol_fn=fn['selfcol'], extra_summary_fn=_extra)


def run_extension(out_dir: Path | None = None, max_iter: int | None = None, fps: int = 30, render_only: bool = False, verbose: bool = True):
    def _pt(e, i, f): return e[i] + f * (e[i + 1] - e[i])
    return run_single_body_task(
        'twinbar', make_problem(), solve, audit_trajectory, {'F_bar1': 6, 'F_bar2': 6, 'F_land': 18},
        lambda c, gi, m, fk: c[f'F_{m}'].__setitem__(gi, fk) if m in ('bar1', 'bar2', 'land') else None,
        out_dir=out_dir or DEFAULT_OUT_DIR, max_iter=max_iter, default_max_iter=3500, ipopt_log=False,
        cams={'iso': 'side_iso', 'profile': 'side_profile'}, poster_t_fn=lambda tr: 0.5 * (tr['phase_edges'][3] + tr['phase_edges'][4]),
        strip_t_fn=lambda tr: [0.0, 0.55 * tr['phase_edges'][1], tr['phase_edges'][1], *(_pt(tr['phase_edges'], i, f) for i, f in [(1, 0.35), (1, 0.72), (2, 0.0), (2, 0.55), (3, 0.25), (3, 0.52), (3, 0.78), (4, 0.30)]), tr['phase_edges'][5]],
        save_keys=('t', 'Q', 'V', 'A', 'F_bar1', 'F_bar2', 'F_land', 'modes', 'phase_idx', 'phase_edges'), fps=fps, render_only=render_only, verbose=verbose)


if __name__ == '__main__':
    run_extension()
