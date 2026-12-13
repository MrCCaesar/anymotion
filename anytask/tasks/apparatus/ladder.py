"""Unitree G1 4-Limb Inverted Facing-Ladder Climbing (`python -m anytask ladder`)."""
from dataclasses import dataclass
import json, xml.etree.ElementTree as ET
from pathlib import Path
import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from anytask import (
    ApparatusRobot, Capsule, G, INF, Plane, SL, Scene, align_quat_hemi, default_out_dir,
    eval_hermite_interval, fd_vel_acc, finalize_studio_scene, init_studio_scene, interp_q,
    jac_wrench, kin_fn, mujoco_penetration_scan, np_capsule_dist, render_studio_media,
    set_joints, solve_pose_ik, xml_camera, xml_geom, xml_materials,
)
from anytask.apparatus import compile_build
from anyto.unified import (
    BodySpec, BoxGoal, ClearanceSpec, ContactSpec, DimensionlessCostCfg, FrameGoal, JointBox,
    MotionSpec, OrientFix, PhaseSpec, QuatCone, StateFix, compile_motion, solve_motion,
)

LIMB_NAMES = ('LF', 'RF', 'LH', 'RH')
DEFAULT_OUT_DIR = default_out_dir('ladder')
LADDER_LIMIT_OVERRIDES = {
    'left_hip_roll_joint': {'lower': -0.35, 'upper': 0.65}, 'right_hip_roll_joint': {'lower': -0.65, 'upper': 0.35},
    'waist_roll_joint': {'lower': -0.45, 'upper': 0.45}, 'left_elbow_joint': {'lower': -0.60, 'upper': 1.85}, 'right_elbow_joint': {'lower': -0.60, 'upper': 1.85},
    **{f'{sd}_wrist_{ax}_joint': {'lower': -lim, 'upper': lim} for sd in ('left', 'right') for ax, lim in (('roll', 1.92), ('pitch', 1.40), ('yaw', 1.40))},
}


@dataclass(frozen=True)
class Ladder:
    n_rungs: int = 11; x0: float = 0.0; z0: float = 0.22; rung_dx: float = 0.04; rung_dz: float = 0.22
    width: float = 0.52; rung_radius: float = 0.018; rail_radius: float = 0.022; friction: float = 0.85; rail_top_ext: float = 0.24; rail_margin: float = 0.055

    @property
    def step_vec(self) -> np.ndarray: return np.array([self.rung_dx, 0.0, self.rung_dz], float)
    @property
    def slope_rad(self) -> float: return float(np.arctan2(self.rung_dz, self.rung_dx))
    def rung_center(self, idx: int) -> np.ndarray: return np.array([self.x0 + idx * self.rung_dx, 0.0, self.z0 + idx * self.rung_dz], float)
    def foot_hook_target(self, idx: int) -> tuple[float, float]: rc = self.rung_center(idx); return float(rc[0]), float(rc[2])
    heel_hook_target = hand_hook_target = foot_hook_target
    def rung_endpoints(self, idx: int): c, hw = self.rung_center(idx), 0.5 * self.width; return np.array([c[0], -hw, c[2]]), np.array([c[0], hw, c[2]])
    def rail_endpoints(self, side: int):
        y, u = side * 0.5 * self.width, self.step_vec / np.linalg.norm(self.step_vec)
        return np.array([self.x0 - (self.z0 / self.rung_dz) * self.rung_dx, y, 0.0]), self.rung_center(self.n_rungs - 1) + [0.0, y, 0.0] + self.rail_top_ext * u
    def y_bounds_inverted(self, limb: str): hw = 0.5 * self.width - self.rail_margin; return (-hw, -0.04) if limb in ('LF', 'LH') else ((0.04, hw) if limb in ('RF', 'RH') else (-hw, hw))
    def all_capsules(self): return [(f'rung_{k}', *self.rung_endpoints(k), self.rung_radius) for k in range(self.n_rungs)] + [(nm, *self.rail_endpoints(side), self.rail_radius) for side, nm in ((+1, 'rail_posY'), (-1, 'rail_negY'))]

    def scene(self) -> Scene:
        prims = [Plane('floor')] + [Capsule(f'ladder_rung_{k}', tuple(a), tuple(b), self.rung_radius, material='rung_mat', friction=self.friction) for k in range(self.n_rungs) for a, b in [self.rung_endpoints(k)]]
        prims += [Capsule(f'ladder_rail_{sn}', tuple(a), tuple(b), self.rail_radius, material='rail_mat', friction=self.friction) for side, sn in ((+1, 'posY'), (-1, 'negY')) for a, b in [self.rail_endpoints(side)]]
        return Scene(prims)

    def sx_min_clearance(self, p: ca.SX, sphere_radius: float, exempt_rungs: tuple[int, ...] = (), include_floor: bool = True, ks_beta: float = 300.0) -> ca.SX:
        return self.scene().sx_min_clearance(p, sphere_radius, exclude=([] if include_floor else ['floor']) + [f'ladder_rung_{k}' for k in exempt_rungs], beta=ks_beta)

    def min_clearance_np(self, p: np.ndarray, sphere_radius: float, exempt_rungs: tuple[int, ...] = (), include_floor: bool = True):
        ex = set(exempt_rungs)
        cand = ([(float(p[2] - sphere_radius), 'floor')] if include_floor else []) + [(np_capsule_dist(p, a, b, rad) - float(sphere_radius), tag) for tag, a, b, rad in self.all_capsules() if not (tag.startswith('rung_') and int(tag.split('_')[1]) in ex)]
        return min(cand, default=(np.inf, 'none'))

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction, add_floor=True)
        xml_materials(asset, [('rail_mat', '0.20 0.24 0.30 1.0', 0.4, 0.5), ('rung_mat', '0.88 0.58 0.22 1.0', 0.25, 0.3), ('brace_mat', '0.30 0.34 0.40 0.85')])
        lb = ET.SubElement(wb, 'body', {'name': 'ladder', 'pos': '0 0 0'})
        self.scene().emit_xml(lb)
        for side, sn in ((+1, 'posY'), (-1, 'negY')):
            _, b = self.rail_endpoints(side)
            xml_geom(lb, f'ladder_brace_{sn}', 'capsule', fromto=(b, [b[0] + 0.85, b[1], 0.0]), size=0.016, material='brace_mat')
        _, top_L = self.rail_endpoints(+1); _, top_R = self.rail_endpoints(-1)
        xml_geom(lb, 'ladder_back_tie', 'capsule', fromto=([top_L[0] + 0.80, top_L[1], 0.14], [top_R[0] + 0.80, top_R[1], 0.14]), size=0.014, material='brace_mat')
        mid = self.rung_center(self.n_rungs // 2); cx, cz = mid[0], mid[2] + 0.10
        xml_camera(wb, 'side_iso', f'{cx - 2.15:.3f} -2.35 {cz + 0.25:.3f}', '0.74 -0.67 0.00 0.04 0.04 0.998')
        xml_camera(wb, 'side_profile', f'{cx - 0.10:.3f} -3.10 {cz + 0.05:.3f}', '1 0 0 0 0 1')
        xml_camera(wb, 'back_iso', f'{cx + 1.85:.3f} -2.25 {cz + 0.35:.3f}', '0.77 0.64 0.00 -0.05 0.06 0.997')
        return finalize_studio_scene(root, out_xml)


class LadderRobot(ApparatusRobot):
    def __init__(self, config_path: str | Path | None = None):
        super().__init__(config_path or 'g1', gym_limits=False, extra_limit_overrides=LADDER_LIMIT_OVERRIDES, add_spec_frames=True, symmetrize_inertia=True)
        t = self.tree; l_an, r_an = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
        l_wy, r_wy = self.hand_link_frames['LH'], self.hand_link_frames['RH']; self.limb_link_frames = {'LF': l_an, 'RF': r_an, 'LH': l_wy, 'RH': r_wy}
        self.limb_frames = {'LF': self.add_contact_frame('left_foot_hook_seat', l_an, [0.070, 0.0, 0.034]), 'RF': self.add_contact_frame('right_foot_hook_seat', r_an, [0.070, 0.0, 0.034]),
                            'LH': self.add_contact_frame('left_hand_hook_seat', l_wy, [0.112, -0.043, 0.0]), 'RH': self.add_contact_frame('right_hand_hook_seat', r_wy, [0.112, +0.043, 0.0])}
        f_specs = [([-0.042, 0, -0.010], 0.026), ([0.010, 0, -0.009], 0.026), ([0.046, 0, -0.010], 0.025), ([0.088, 0, -0.015], 0.023), ([0.124, 0, -0.020], 0.018)]
        self.limb_mesh_spheres = {
            'LF': [(self.add_contact_frame(f'meshcol_LF_{i}', l_an, c), float(r)) for i, (c, r) in enumerate(f_specs)] + [(f, r) for f, r, lk in self.foot_spheres if lk == 'left_ankle_roll_link'],
            'RF': [(self.add_contact_frame(f'meshcol_RF_{i}', r_an, c), float(r)) for i, (c, r) in enumerate(f_specs)] + [(f, r) for f, r, lk in self.foot_spheres if lk == 'right_ankle_roll_link'],
            'LH': list(self.hand_mesh_spheres['LH']), 'RH': list(self.hand_mesh_spheres['RH']),
        }
        self.body_spheres = [(fid, rad, lk) for (fid, rad, _), lk in zip(self.spheres, self.sphere_links) if lk not in ('left_ankle_roll_link', 'right_ankle_roll_link') and 'wrist' not in lk and 'hand' not in lk]

    def limb_positions(self, q: np.ndarray): oMf_p = self.tree.frame_placements(q)[3]; return {nm: oMf_p[fid].copy() for nm, fid in self.limb_frames.items()}

    def _ori_res(self, oMf_R, limbs, w: float):
        ref = {'LF': ([0.75, 0.0, -0.66], [0.0, -1.0, 0.0]), 'RF': ([0.75, 0.0, -0.66], [0.0, -1.0, 0.0]),
               'LH': ([0.92, 0.0, -0.39], [0.39, 0.0, +0.92]), 'RH': ([0.92, 0.0, -0.39], [-0.39, 0.0, -0.92])}
        return [w * (oMf_R[self.limb_link_frames[nm]][:, ax] - ref[nm][ax]) for nm in limbs for ax in (0, 1)]

    def inverted_anchor_pose(self, ladder: Ladder, rung_hand: int = 1, rung_foot: int = 5) -> np.ndarray:
        xf, zf = ladder.foot_hook_target(rung_foot); xh, zh = ladder.hand_hook_target(rung_hand)
        targets = {'LF': np.array([xf, -0.125, zf]), 'RF': np.array([xf, +0.125, zf]), 'LH': np.array([xh, -0.155, zh]), 'RH': np.array([xh, +0.155, zh])}
        mid_x, mid_z = 0.5 * (xf + xh) - 0.36, 0.5 * (zf + zh) + 0.02; q0 = self.q_from([mid_x, 0.0, mid_z], Rot.from_euler('x', np.pi).as_quat(), np.zeros(self.nj))
        set_joints(self, q0, [('hip_pitch_joint', -0.95, False), ('knee_joint', 0.35, False), ('ankle_pitch_joint', -0.10, False), ('shoulder_pitch_joint', -1.20, False), ('elbow_joint', 0.60, False), ('wrist_roll_joint', -1.60, True)], sym=True)
        all_ms = [(fid, rad) for nm in LIMB_NAMES for fid, rad in self.limb_mesh_spheres[nm]]
        def res(q, z):
            _, _, oMf_R, oMf_p = self.tree.frame_placements(q)
            return np.concatenate([60.0 * (oMf_p[self.limb_frames[nm]] - targets[nm]) for nm in LIMB_NAMES] + self._ori_res(oMf_R, LIMB_NAMES, 12.0) + [
                8.0 * z[3:6], 10.0 * np.array([q[1]]), 2.0 * np.array([q[0] - mid_x]), 0.35 * (z[6:] - q0[self.iq]),
                np.asarray([10.0 * (q[self.iq[i]] - s * q[self.iq[j]]) for i, j, s in self.mirror if i < j]),
                np.asarray([50.0 * max(0.0, 0.026 - ladder.min_clearance_np(oMf_p[fid], rad)[0]) for fid, rad, _ in self.body_spheres]),
                np.asarray([50.0 * max(0.0, 0.006 - ladder.min_clearance_np(oMf_p[fid], rad)[0]) for fid, rad in all_ms])])
        return solve_pose_ik(self, q0, res, pos_box=([-0.40, -0.1, -0.3], [0.20, 0.1, 0.3]), rot_box=([-0.35] * 3, [0.35] * 3), q_margin=5e-3, max_nfev=300)

    def symbolic(self, ladder: Ladder):
        if ladder in self._sym_cache: return self._sym_cache[ladder]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        t, f4 = self.tree, ca.SX.sym('f4', 12)
        limb_clear = {nm: self.clear_fn(f'limb_clear_{nm}', q, oMf_p, self.limb_mesh_spheres[nm], lambda p, rad: ladder.sx_min_clearance(p, rad, ks_beta=500.0)) for nm in LIMB_NAMES}
        limb_ori = {}
        for nm in LIMB_NAMES:
            fr = t.frames[self.limb_link_frames[nm]]; Rl = ca.mtimes(oMi_R[fr.parent_joint], ca.DM(fr.R))
            ov = ca.vertcat(-Rl[1, 1], Rl[0, 0], -Rl[2, 2]) if nm in ('LF', 'RF') else (ca.vertcat(-Rl[1, 2], Rl[0, 0], Rl[2, 1]) if nm == 'LH' else ca.vertcat(Rl[1, 2], Rl[0, 0], -Rl[2, 1]))
            limb_ori[nm] = ca.Function(f'limb_ori_{nm}', [q], [ov])
        out = {**base, 'inv_dyn': ca.Function('inv_dyn', [q, v, a, f4], [rnea - jac_wrench(jac, self.limb_frames, LIMB_NAMES, f4)]),
               'limb_kin': kin_fn('limb_kin', q, v, oMf_p, jac, self.limb_frames, LIMB_NAMES),
               'body_clear': self.clear_fn('body_clear', q, oMf_p, self.body_spheres, ladder.sx_min_clearance), 'limb_clear': limb_clear, 'limb_ori': limb_ori}
        self._sym_cache[ladder] = out; return out


@dataclass
class Phase: name: str; contacts: dict[str, int]; n: int; T: tuple[float, float]; swing_from: dict[str, int] | None = None; swing_to: dict[str, int] | None = None
@dataclass
class ClimbProblem: robot: LadderRobot; ladder: Ladder; phases: list[Phase]; q_start: np.ndarray; q_end: np.ndarray; rung_hand_start: int; rung_foot_start: int; n_steps: int = 1


def heel_hook_cone(f_scaled):
    sa, ca_ = np.sin(np.radians(30.0)), np.cos(np.radians(30.0)); fx, fy, fz = f_scaled[0], f_scaled[1], f_scaled[2]; fn, ft, c = sa * fx + ca_ * fz, ca_ * fx - sa * fz, 1.0 / np.sqrt(2.0)
    return ca.vertcat(fz, fn, c * fn - ft, c * fn + ft, c * fn - fy, c * fn + fy)
def hand_hook_cone(f_scaled):
    fx, fy, fz = f_scaled[0], f_scaled[1], f_scaled[2]; return ca.vertcat(fz, 0.60 * fz + 45.0 / SL - fx, fx + 1.80 * fz + 120.0 / SL, 0.75 * fz + 0.35 - fy, 0.75 * fz + 0.35 + fy)


def make_problem(robot: LadderRobot | None = None, ladder: Ladder | None = None, rung_hand_start: int = 1, rung_span: int = 4, n_steps: int = 1) -> ClimbProblem:
    ladder = ladder or Ladder(n_rungs=rung_hand_start + rung_span + n_steps * 4 + 2)
    robot = robot or LadderRobot()
    rung_foot_start = rung_hand_start + rung_span; assert rung_foot_start + n_steps < ladder.n_rungs
    q_start = robot.inverted_anchor_pose(ladder, rung_hand=rung_hand_start, rung_foot=rung_foot_start); q_end = q_start.copy(); q_end[:3] += n_steps * ladder.step_vec
    phases = []
    for s in range(n_steps):
        kh, kf = rung_hand_start + s, rung_foot_start + s
        cur = {'LF': kf, 'RF': kf, 'LH': kh, 'RH': kh}
        for i, (limb, r0, T_h) in enumerate([('LF', kf, (0.12, 0.45)), ('RH', kh, (0.12, 0.45)), ('RF', kf, (0.14, 0.50)), ('LH', kh, (0.12, 0.45))]):
            phases.append(Phase(f'hold{i}_{s}', dict(cur), 4, T_h))
            sw_c = {k: v for k, v in cur.items() if k != limb}
            phases.append(Phase(f'swing_{limb}_{r0}_{r0 + 1}', sw_c, 8, (0.24, 0.75), {limb: r0}, {limb: r0 + 1}))
            cur[limb] = r0 + 1
    return ClimbProblem(robot, ladder, phases, q_start, q_end, rung_hand_start, rung_foot_start, n_steps)


def build_motion_spec(pb: ClimbProblem, rung_box: float = 4e-3, body_margin: float = 0.018, swing_apex_clear: float = 0.030) -> MotionSpec:
    r, lad = pb.robot, pb.ladder; fn = r.symbolic(lad)
    q_s, f_s = ca.SX.sym('q', r.nq), ca.SX.sym('f', 3); _, _, oMf_p = r.tree.sx_frames_fk(q_s)
    foot_cone_fn, hand_cone_fn = ca.Function('lad_foot_cone', [q_s, f_s], [heel_hook_cone(f_s)]), ca.Function('lad_hand_cone', [q_s, f_s], [hand_hook_cone(f_s)])
    pos_cache: dict[tuple[str, int], ca.Function] = {}
    def _rung_pos(nm: str, ri: int):
        if (nm, ri) not in pos_cache:
            tx, tz = lad.foot_hook_target(ri); fid = r.limb_frames[nm]
            pos_cache[(nm, ri)] = ca.Function(f'lad_pos_{nm}_{ri}', [q_s], [ca.vertcat(oMf_p[fid][0] - tx, oMf_p[fid][2] - tz)])
        return pos_cache[(nm, ri)]

    body = BodySpec(name='g1', robot=r, q_nom=pb.q_start.copy(), h_ref=0.85, use_symmetry_cost=False, use_non_pitch_cost=False)
    phases: list[PhaseSpec] = []
    for ip, p in enumerate(pb.phases):
        n, last_p = p.n, (ip == len(pb.phases) - 1); end_k = n if last_p else n + 1
        prev_c, swing_to = pb.phases[ip - 1].contacts if ip > 0 else None, p.swing_to or {}
        contacts: list[ContactSpec] = []
        clearances: list[ClearanceSpec] = [
            ClearanceSpec(('g1',), fn['body_clear'], body_margin, at='nodes', knot_slice=slice(0, end_k)),
            ClearanceSpec(('g1',), fn['body_clear'], body_margin, at='mid'),
            ClearanceSpec(('g1',), fn['body_clear'], body_margin - 0.004, at='interior'),
        ] + ([ClearanceSpec(('g1',), fn['selfcol'], 0.0, at='both')] if fn['selfcol'] is not None else [])
        goals = [QuatCone('g1', pb.q_start[3:7], float(np.cos(0.55 / 2.0)), at=slice(1, end_k))]
        for nm in LIMB_NAMES:
            fid, (y_lo, y_hi), is_foot = r.limb_frames[nm], lad.y_bounds_inverted(nm), nm in ('LF', 'RF')
            if nm in p.contacts:
                r_idx = p.contacts[nm]; same_p = prev_c is not None and prev_c.get(nm) == r_idx
                contacts.append(ContactSpec(
                    nm, 'g1', 'surface', frame_ids=(fid,), pos_tol=rung_box, friction=lad.friction, surface_pos_fn=_rung_pos(nm, r_idx),
                    surface_cone_fn=foot_cone_fn if is_foot else hand_cone_fn, ori_fn=fn['limb_ori'][nm],
                    ori_min=np.array([0.94, 0.45, 0.45] if is_foot else [0.92, 0.55, 0.60]), skip_start_fixed=True, skip_end_fixed_v=True))
                goals.append(FrameGoal('g1', fid, 1, y_lo, y_hi, at=slice(1 if (ip == 0 or same_p) else 0, end_k)))
                clearances += [ClearanceSpec(('g1',), fn['limb_clear'][nm], 0.004, at='nodes', knot_slice=slice(0, end_k)), ClearanceSpec(('g1',), fn['limb_clear'][nm], 0.004, at='mid')]
            else:
                clearances += [ClearanceSpec(('g1',), fn['limb_clear'][nm], 0.014, at='nodes', knot_slice=slice(1, n), skip_first=False, skip_start_fixed=False),
                               ClearanceSpec(('g1',), fn['limb_clear'][nm], 0.008, at='mid'), ClearanceSpec(('g1',), fn['limb_clear'][nm], 0.005, at='interior')]
                goals.append(FrameGoal('g1', fid, 1, y_lo - 0.01, y_hi + 0.01, at=slice(1 if ip > 0 else 0, n + 1)))
                if (r_to := swing_to.get(nm)) is not None and swing_apex_clear > 0:
                    goals.append(FrameGoal('g1', fid, 0, -INF, float(lad.rung_center(r_to)[0] - 0.06), at=n // 2))
        if ip == 0: goals.append(StateFix('g1', q=pb.q_start, v=np.zeros(r.nv), at='start'))
        if last_p: goals += [StateFix('g1', v=np.zeros(r.nv), at='end'), BoxGoal('g1', (0, 1, 2), pb.q_end[:3], pb.q_end[:3], at='end'), OrientFix('g1', pb.q_end[3:7], at='end'), JointBox('g1', pb.q_end[r.iq], tol=0.0, at='end')]
        phases.append(PhaseSpec(p.name, n, p.T, tuple(contacts), tuple(clearances), tuple(goals), metadata={'contacts': p.contacts}))
    return MotionSpec(name='ladder', bodies=(body,), phases=tuple(phases), cost=DimensionlessCostCfg())


def build(pb: ClimbProblem, **kw):
    return compile_build(pb, build_motion_spec, **{k: kw[k] for k in ('rung_box', 'body_margin', 'swing_apex_clear') if k in kw})


def _solve_4limb_ik(robot: LadderRobot, ladder: Ladder, q_ref, limb_targets, stance_limbs=None, pelvis_hint=None):
    all_ms, st = [(fid, rad) for nm in LIMB_NAMES for fid, rad in robot.limb_mesh_spheres[nm]], stance_limbs or set(limb_targets)
    def res(q, z):
        _, _, oMf_R, oMf_p = robot.tree.frame_placements(q)
        parts = [50.0 * (oMf_p[robot.limb_frames[nm]] - tgt) for nm, tgt in limb_targets.items()] + robot._ori_res(oMf_R, st, 10.0) + [
            np.asarray([35.0 * max(0.0, 0.018 - ladder.min_clearance_np(oMf_p[fid], rad)[0]) for fid, rad, _ in robot.body_spheres]),
            np.asarray([40.0 * max(0.0, 0.002 - ladder.min_clearance_np(oMf_p[fid], rad)[0]) for fid, rad in all_ms]), 6.0 * z[3:6], 0.5 * (z[6:] - q_ref[robot.iq])]
        return np.concatenate(parts + ([4.0 * (q[:3] - pelvis_hint)] if pelvis_hint is not None else []))
    return solve_pose_ik(robot, q_ref, res, pos_box=([-0.35, -0.20, -0.30], [0.25, 0.20, 0.35]), rot_box=([-0.40] * 3, [0.40] * 3), q_margin=3e-3, max_nfev=120)


def initial_guess(pb: ClimbProblem):
    r, lad = pb.robot, pb.ladder; y_nom = {'LF': -0.125, 'RF': +0.125, 'LH': -0.155, 'RH': +0.155}
    times, rt3 = [0.5 * (p.T[0] + p.T[1]) for p in pb.phases], lambda nm, idx: np.array([lad.foot_hook_target(idx)[0], y_nom[nm], lad.foot_hook_target(idx)[1]])
    kf_q, mid_q, q_cur = [pb.q_start.copy()], [], pb.q_start.copy()
    for ip, p in enumerate(pb.phases):
        if ip == len(pb.phases) - 1: q_nxt = pb.q_end.copy()
        else:
            all_c = {**p.contacts, **pb.phases[ip + 1].contacts}; avg_r = np.mean([ri - (pb.rung_foot_start if nm in ('LF', 'RF') else pb.rung_hand_start) for nm, ri in all_c.items()])
            phint = pb.q_start[:3] + avg_r * lad.step_vec
            if p.swing_to: phint[1] = 0.04 if next(iter(p.swing_to)) in ('LF', 'LH') else -0.04
            q_nxt = _solve_4limb_ik(r, lad, q_cur, {nm: rt3(nm, ri) for nm, ri in all_c.items()}, pelvis_hint=phint)
        if p.swing_to:
            sw_nm, r_to = next(iter(p.swing_to.items())); rc_to = lad.rung_center(r_to)
            tgts = {**{nm: rt3(nm, ri) for nm, ri in p.contacts.items()}, sw_nm: np.array([rc_to[0] - 0.11, y_nom[sw_nm], rc_to[2] + 0.04])}
            phint = 0.5 * (q_cur[:3] + q_nxt[:3]); phint[1] = 0.05 if sw_nm in ('LF', 'LH') else -0.05
            mid_q.append(_solve_4limb_ik(r, lad, 0.5 * (q_cur + q_nxt), tgts, stance_limbs=set(p.contacts), pelvis_hint=phint))
        else: mid_q.append(None)
        kf_q.append(q_nxt); q_cur = q_nxt
    guess, prev_q, mg = [], pb.q_start[3:7].copy(), r.mass * G
    for ip, (p, T) in enumerate(zip(pb.phases, times)):
        n = p.n; qa, qb, qm_kf = kf_q[ip], kf_q[ip + 1], mid_q[ip]; t, Q = np.linspace(0.0, T, n + 1), np.zeros((r.nq, n + 1))
        for j, si in enumerate(t / T):
            qj = interp_q(r.tree, qa, qb, 3 * si ** 2 - 2 * si ** 3) if qm_kf is None else (interp_q(r.tree, qa, qm_kf, 2.0 * si) if si <= 0.5 else interp_q(r.tree, qm_kf, qb, 2.0 * (si - 0.5)))
            qj[3:7] = align_quat_hemi(qj[3:7], prev_q); prev_q = qj[3:7].copy(); Q[:, j] = qj
        V, A = fd_vel_acc(r.tree, Q, t, v0=0.0 if ip == 0 else None, v1=0.0 if ip == len(pb.phases) - 1 else None)
        act = [nm for nm in LIMB_NAMES if nm in p.contacts]; nf_c, nh_c, F = max(sum(nm in ('LF', 'RF') for nm in act), 1), max(sum(nm in ('LH', 'RH') for nm in act), 1), np.zeros((3 * len(act), n + 1))
        for j, nm in enumerate(act): F[3 * j, :], F[3 * j + 2, :] = (+115.0 / nf_c) if nm in ('LF', 'RF') else (-115.0 / nh_c), (0.70 * mg / nf_c) if nm in ('LF', 'RF') else (0.30 * mg / nh_c)
        guess.append(dict(Q=Q, V=V, A=A, T=T, F=F))
    return guess


def solve(pb: ClimbProblem, guess=None, max_iter=2000, tol=1e-6, verbose=True, ipopt=None, **kw):
    compiled = compile_motion(build_motion_spec(pb, **{k: kw[k] for k in ('rung_box', 'body_margin', 'swing_apex_clear') if k in kw}))
    u_guess = [dict(T=g['T'], bodies={'g1': dict(Q=g['Q'], V=g['V'], A=g['A'])},
                    contacts={nm: dict(F=g['F'][3 * j:3 * j + 3]) for j, nm in enumerate(nm for nm in LIMB_NAMES if nm in p.contacts)} if g.get('F') is not None else {})
               for p, g in zip(pb.phases, initial_guess(pb) if guess is None else guess)]
    sol, meta = solve_motion(compiled, u_guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt={'ipopt.mumps_mem_percent': 2000, **(ipopt or {})})
    phases_out = []
    for p, s in zip(pb.phases, sol):
        b = s['bodies']['g1']; L, Lm = np.zeros((12, b['Q'].shape[1])), np.zeros((12, b['Am'].shape[1]))
        for li, nm in enumerate(LIMB_NAMES):
            if nm in s['contacts']: L[3 * li:3 * li + 3], Lm[3 * li:3 * li + 3] = s['contacts'][nm]['F'], s['contacts'][nm]['Fm']
        phases_out.append(dict(name=p.name, contacts=p.contacts, Q=b['Q'], V=b['V'], A=b['A'], Am=b['Am'], T=s['T'], L=L, Lm=Lm))
    return dict(ok=meta['ok'], status=meta['status'], iters=meta['iters'], wall=meta['wall_s'], setup=meta['setup_s'], objective=meta['objective'], phases=phases_out, telemetry=meta['telemetry'])


def export_trajectory(pb: ClimbProblem, res: dict, fps: int = 50, n_cycles: int = 1):
    r, lad = pb.robot, pb.ladder; inv_dyn, step_shift = r.symbolic(lad)['inv_dyn'], pb.n_steps * lad.step_vec
    t_all, Q, V, A, F, CON, PH = [], [], [], [], [], [], []; t_cur = 0.0
    for cyc in range(n_cycles):
        pos_off, r_off = cyc * step_shift, cyc * pb.n_steps
        for pi, (p, d) in enumerate(zip(pb.phases, res['phases'])):
            T, n = d['T'], p.n; h = T / n; q, v, a, am, L, Lm = d['Q'], d['V'], d['A'], d['Am'], d['L'], d['Lm']
            for tg in np.arange(np.ceil((t_cur - 1e-9) * fps), np.floor((t_cur + T + 1e-9) * fps) + 1) / fps:
                if t_all and abs(tg - t_all[-1]) < 1e-9: continue
                tau_l = tg - t_cur; k = min(max(int(np.floor(tau_l / h)), 0), n - 1); f = float(np.clip((tau_l - k * h) / h, 0.0, 1.0))
                qq, vv, aa = eval_hermite_interval(r.tree, q[:, k], v[:, k], a[:, k], am[:, k], a[:, k + 1], h, f); qq[:3] += pos_off
                lm = 2 * (f - 0.5) * (f - 1.0) * L[:, k] - 4 * f * (f - 1.0) * Lm[:, k] + 2 * f * (f - 0.5) * L[:, k + 1]
                t_all.append(tg); Q.append(qq); V.append(vv); A.append(aa); F.append(lm); CON.append([(p.contacts[nm] + r_off) if nm in p.contacts else -1 for nm in LIMB_NAMES]); PH.append(cyc * len(pb.phases) + pi)
            t_cur += T
    Q, V, A, F, CON = (np.asarray(x) for x in (Q, V, A, F, CON))
    TAU = np.array(inv_dyn.map(len(Q))(Q.T, V.T, A.T, F.T)).T[:, r.iv]; quat = Q[:, [6, 3, 4, 5]].copy()
    for i in range(1, len(quat)): quat[i] = align_quat_hemi(quat[i], quat[i - 1])
    return dict(time_s=np.asarray(t_all), root_position=Q[:, :3], root_quaternion_wxyz=quat, root_lin_vel_world=V[:, :3], root_ang_vel_world=Rot.from_quat(Q[:, 3:7]).apply(V[:, 3:6]),
                joint_names=np.asarray(r.names), joint_position=Q[:, r.iq], joint_velocity=V[:, r.iv], joint_torque_ff=TAU, contact_rung=CON.astype(int), phase=np.asarray(PH, dtype=int),
                contact_force=F, gen_acc=A, q_full=Q, v_full=V, kp=r.pd[0], kd=r.pd[1], tau_max=r.tau_max, w_max=r.w_max)


def audit_trajectory(robot: LadderRobot, ladder: Ladder, dense: dict, scene_xml: Path | None = None) -> dict:
    fn = robot.symbolic(ladder); Q, V, A, F, CON = dense['q_full'], dense['v_full'], dense['gen_acc'], dense['contact_force'], dense['contact_rung']; N, mg = len(dense['time_s']), robot.mass * G
    RES = np.array(fn['inv_dyn'].map(N)(Q.T, V.T, A.T, F.T)).T; u_s, w_s = RES[:, robot.iv] / robot.tau_max[None, :], V[:, robot.iv] / robot.w_max[None, :]
    p_all, cv_all = (np.array(x).T for x in fn['limb_kin'].map(N)(Q.T, V.T))
    min_bc = float(np.min(np.array(fn['body_clear'].map(N)(Q.T))))
    min_lc = min(float(np.min(np.array(fn['limb_clear'][nm].map(N)(Q.T)))) for nm in LIMB_NAMES)
    min_sc = float(np.min(np.array(fn['selfcol'].map(N)(Q.T)))) if fn['selfcol'] is not None else np.inf
    max_c = max_pe = max_cv = 0.0
    for i in range(N):
        for li, nm in enumerate(LIMB_NAMES):
            if (r_idx := int(CON[i, li])) >= 0:
                cf = heel_hook_cone if nm in ('LF', 'RF') else hand_hook_cone
                max_c = max(max_c, float(max(0.0, -np.min(np.array(cf(F[i, 3 * li:3 * li + 3] / SL), float).ravel())) * SL / mg))
                tx, tz = ladder.foot_hook_target(r_idx); pl, cvl = p_all[i, 3 * li:3 * li + 3], cv_all[i, 3 * li:3 * li + 3]
                max_pe, max_cv = max(max_pe, float(max(abs(pl[0] - tx), abs(pl[2] - tz)))), max(max_cv, float(np.linalg.norm(cvl)))
    out = dict(n_samples=N, duration_s=float(dense['time_s'][-1] - dense['time_s'][0]), max_base_wrench_mg=float(np.max(np.abs(RES[:, :6])) / mg),
               max_tau_ratio=float(np.max(np.abs(u_s))), max_vel_ratio=float(np.max(np.abs(w_s))), max_pmsm_ratio=float(np.max(np.abs(0.30 * u_s + w_s))),
               max_cone_viol_mg=max_c, max_contact_pos_err_mm=1e3 * max_pe, max_contact_vel_ms=max_cv, min_body_clear_mm=1e3 * min_bc, min_limb_clear_mm=1e3 * min_lc, min_self_clear_mm=1e3 * min_sc)
    if scene_xml is not None:
        import mujoco
        m = mujoco.MjModel.from_xml_path(str(scene_xml)); d = mujoco.MjData(m); lbid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'ladder')
        lad_gids, g1_gids = {g for g in range(m.ngeom) if m.geom_bodyid[g] == lbid}, {g for g in range(m.ngeom) if m.geom_bodyid[g] not in (0, lbid)}
        pens = [mujoco_penetration_scan(m, d, robot.q_to_mj(Q[i]), [(lad_gids, g1_gids, None), (g1_gids, g1_gids, None)]) for i in range(0, N, max(1, N // 250))]
        out['max_mujoco_pen_mm'], out['max_mujoco_self_pen_mm'] = 1e3 * max(p[0] for p in pens), 1e3 * max(p[1] for p in pens)
    return out


def run_extension(out_dir: Path | None = None, max_iter: int | None = None, fps: int = 30, render_only: bool = False, verbose: bool = True):
    out = Path(out_dir or DEFAULT_OUT_DIR).resolve(); out.mkdir(parents=True, exist_ok=True); rung_hand_start, rung_span, n_steps, tile = 1, 4, 1, 4
    ladder, robot = Ladder(n_rungs=rung_hand_start + rung_span + n_steps * tile + 2), LadderRobot()
    pb = make_problem(robot, ladder, rung_hand_start=rung_hand_start, rung_span=rung_span, n_steps=n_steps); scene_xml = ladder.build_mujoco_scene(robot.mjcf_path, out / 'g1_ladder_scene.xml')
    if render_only:
        packet, dense = dict(np.load(out / 'packet.npz')), dict(np.load(out / 'dense.npz'))
        solver_meta = json.loads((out / 'receipt.json').read_text()).get('solver', {}) if (out / 'receipt.json').exists() else {}
    else:
        res = solve(pb, max_iter=max_iter or 2000, verbose=verbose); packet, dense = export_trajectory(pb, res, fps=50, n_cycles=tile), export_trajectory(pb, res, fps=250, n_cycles=tile)
        np.savez(out / 'packet.npz', **packet); np.savez(out / 'dense.npz', **dense)
        solver_meta = dict(ok=res['ok'], status=res['status'], iters=res['iters'], wall_s=res['wall'], setup_s=res['setup'], objective=res['objective'], phase_durations={p['name']: p['T'] for p in res['phases']})
    audit = audit_trajectory(robot, ladder, dense, scene_xml=scene_xml)
    media = render_studio_media(robot, dict(t=packet['time_s'], Q=packet['q_full']), scene_xml, out, 'inverted_4limb', {'iso': 'side_iso', 'profile': 'side_profile'}, poster_idx=len(packet['time_s']) // 2, strip_idxs=list(np.linspace(0, len(packet['time_s']) - 1, 12, dtype=int)), fps=fps)
    receipt = dict(mode='inverted_4limb_heel_hand_hook', ladder=dict(n_rungs=ladder.n_rungs, rung_dx=ladder.rung_dx, rung_dz=ladder.rung_dz, slope_deg=float(np.degrees(ladder.slope_rad)), width=ladder.width, rung_radius=ladder.rung_radius),
                   rung_hand_start=rung_hand_start, rung_foot_start=rung_hand_start + rung_span, n_steps=n_steps, tile=tile, solver=solver_meta, audit_250hz=audit, media=media)
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n'); return receipt


if __name__ == '__main__':
    run_extension()
