"""Unitree G1 Continuous Periodic Gymnastics Thomas Flair (`python -m anytask thomas`)."""
from dataclasses import dataclass
from pathlib import Path
import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from anytask import (
    ApparatusRobot, G, HAND_NAMES, INF, align_quat_hemi, audit_single_body_250hz, default_out_dir,
    eval_quad, fd_vel_acc, finalize_studio_scene, init_studio_scene, interp_q, pyramid_cone_viol,
    run_standard_task, sample_coupled_250hz, selfcol_ik_term, set_joints, solve_pose_ik, sx_ks_min,
    xml_camera, xml_geom, xml_materials,
)
from anytask.apparatus import compile_build, solve_unified, standard_studio_lights
from anyto.unified import (
    BodySpec, ClearanceSpec, ContactSpec, DimensionlessCostCfg, FrameGoal, MidpointGoal,
    MotionSpec, PeriodicGoal, PhaseSpec,
)

DEFAULT_OUT_DIR = default_out_dir('thomas')
THOMAS_LIMIT_OVERRIDES = {
    'left_hip_roll_joint': {'lower': -0.35, 'upper': 1.55}, 'right_hip_roll_joint': {'lower': -1.55, 'upper': 0.35},
    'left_hip_yaw_joint': {'lower': -1.35, 'upper': 1.35}, 'right_hip_yaw_joint': {'lower': -1.35, 'upper': 1.35},
    'left_hip_pitch_joint': {'lower': -2.50, 'upper': 1.85}, 'right_hip_pitch_joint': {'lower': -2.50, 'upper': 1.85},
    'left_elbow_joint': {'lower': 0.55, 'upper': 2.05}, 'right_elbow_joint': {'lower': 0.55, 'upper': 2.05},
    'left_wrist_roll_joint': {'lower': -0.70, 'upper': 0.70}, 'right_wrist_roll_joint': {'lower': -0.70, 'upper': 0.70},
    'left_wrist_pitch_joint': {'lower': -0.65, 'upper': 0.65}, 'right_wrist_pitch_joint': {'lower': -0.65, 'upper': 0.65},
    'left_wrist_yaw_joint': {'lower': -0.75, 'upper': 0.75}, 'right_wrist_yaw_joint': {'lower': -0.75, 'upper': 0.75},
}
_CMAP_G = {'both': (('lh', slice(0, 3)), ('rh', slice(3, 6))), 'lh': 'lh', 'rh': 'rh'}
_CMAP_U = {'both': ('lh', 'rh'), 'lh': 'lh', 'rh': 'rh'}


@dataclass(frozen=True)
class ThomasArena:
    hand_half_y: float = 0.22; friction: float = 0.95; mat_half: float = 2.10
    def hand_target(self, side: str) -> np.ndarray: return np.array([0.0, +self.hand_half_y if side == 'LH' else -self.hand_half_y, 0.0], float)
    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction, add_floor=True, strip_body_lights=True)
        xml_materials(asset, [('gym_blue', '0.14 0.36 0.68 1.0', 0.10, 0.14), ('gym_border', '0.22 0.27 0.34 1.0', 0.10, 0.12), ('chalk_ring', '0.96 0.97 0.99 0.92', 0.08, 0.10), ('palm_pad', '0.94 0.66 0.14 0.95', 0.18, 0.22)])
        standard_studio_lights(wb, '-3.2 -4.8 6.4', '0.38 0.54 -0.75', '3.6 4.4 5.4', '-0.42 -0.46 -0.78', fill_diff='0.42 0.44 0.48')
        xml_geom(wb, 'floor_border', 'box', pos=[0.0, 0.0, -0.005], size=[self.mat_half + 0.25, self.mat_half + 0.25, 0.0055], material='gym_border')
        xml_geom(wb, 'floor_mat', 'box', pos=[0.0, 0.0, -0.004], size=[self.mat_half, self.mat_half, 0.005], material='gym_blue')
        xml_geom(wb, 'flair_ring_outer', 'cylinder', pos=[0.0, 0.0, 0.0008], size=[1.05, 0.0008], material='chalk_ring')
        xml_geom(wb, 'flair_ring_inner', 'cylinder', pos=[0.0, 0.0, 0.0011], size=[0.99, 0.0008], material='gym_blue')
        for sn, y in (('L', +self.hand_half_y), ('R', -self.hand_half_y)): xml_geom(wb, f'palm_mark_{sn}', 'cylinder', pos=[0.0, y, 0.0014], size=[0.075, 0.0008], material='palm_pad')
        xml_camera(wb, 'studio_iso', '2.45 -2.65 1.85', '0.735 0.678 0.000 -0.255 0.277 0.926', 44); xml_camera(wb, 'studio_top', '0.00 -0.60 3.35', '1 0 0 0 0.985 0.174', 44)
        return finalize_studio_scene(root, out_xml)


def flair_cone_rot(phi: float, tilt: float = 0.88) -> Rot: return Rot.from_euler('z', phi) * Rot.from_euler('y', tilt) * Rot.from_euler('z', -phi)


class ThomasRobot(ApparatusRobot):
    def __init__(self, config_path=None):
        super().__init__(config_path or 'g1', extra_limit_overrides=THOMAS_LIMIT_OVERRIDES, gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
        self.palm_frames = self.add_palm_frames('palm_heel')
        self.non_wrist_body_spheres = [(f, r, lk) for f, r, lk in self.body_spheres if 'wrist' not in lk]
        self.thigh_arm_pairs = [(i, j) for i, j in self.pairs if ('hip_yaw' in self.sphere_links[i] and any(k in self.sphere_links[j] for k in ('shoulder', 'elbow', 'wrist'))) or ('hip_yaw' in self.sphere_links[j] and any(k in self.sphere_links[i] for k in ('shoulder', 'elbow', 'wrist')))]

    def solve_flair_pose(self, arena, phi, active_hands, q_seed=None, tilt=1.12):
        R_des = flair_cone_rot(phi, tilt); p_sup = np.zeros(3) if active_hands == ('LH', 'RH') else arena.hand_target(active_hands[0])
        p_hint, feet_dir = np.array([p_sup[0] - 0.10 * np.cos(phi), p_sup[1] - 0.10 * np.sin(phi), 0.46]), np.array([-np.cos(phi), -np.sin(phi)])
        q0 = self.tree.neutral() if q_seed is None else q_seed.copy()
        if q_seed is None:
            q0[:3], q0[3:7] = p_hint, R_des.as_quat()
            set_joints(self, q0, [('hip_roll_joint', 0.80, True), ('hip_pitch_joint', -0.40, False), ('knee_joint', 0.15, False), ('ankle_pitch_joint', 0.35, False), ('shoulder_pitch_joint', -0.85, False), ('shoulder_roll_joint', 0.35, True), ('elbow_joint', 1.35, False)], sym=True, clip_margin=0.05)
        sc_pen, f_sph = selfcol_ik_term(self, 0.015), list(self.non_wrist_body_spheres) + list(self.foot_spheres)
        def res(q, z):
            oMi_R, oMi_p, _, op = self.tree.frame_placements(q)
            com = sum(iner.mass * (oMi_p[j] + oMi_R[j] @ iner.lever) for j, iner in enumerate(self.tree.inertias) if iner.mass > 1e-9) / self.mass
            fm = 0.5 * (op[self.foot_frames['LF_hl']][:2] + op[self.foot_frames['RF_hl']][:2])
            return np.concatenate([180.0 * (op[self.palm_frames[h]] - arena.hand_target(h)) for h in active_hands] + [80.0 * np.array([max(0.0, 0.14 - op[self.palm_frames[h]][2])]) for h in HAND_NAMES if h not in active_hands] + [
                120.0 * np.array([max(0.0, 0.12 - (op[f][2] - rad)) for f, rad, _ in f_sph]), 22.0 * (fm - 0.52 * feet_dir), 24.0 * (com[:2] - p_sup[:2]),
                16.0 * np.array([q[self.iq[self.names.index('left_hip_roll_joint')]] - 0.80, q[self.iq[self.names.index('right_hip_roll_joint')]] + 0.80, q[self.iq[self.names.index('left_knee_joint')]] - 0.12, q[self.iq[self.names.index('right_knee_joint')]] - 0.12]),
                120.0 * sc_pen(op), 2.0 * z[:3], 3.0 * z[3:6], 0.20 * (z[6:] - q0[self.iq])])
        return solve_pose_ik(self, q0, res, p_ref=p_hint, R_ref=R_des, pos_box=([-0.40, -0.40, -0.25], [0.40, 0.40, 0.35]), rot_box=([-0.85] * 3, [0.85] * 3), q_margin=0.03, max_nfev=150, align_quat=True)

    def symbolic(self, arena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        f_both, f_one = ca.SX.sym('f_both', 6), ca.SX.sym('f_one', 3)
        jL, jR = jac(self.palm_frames['LH'])[:3, :], jac(self.palm_frames['RH'])[:3, :]
        ta_gaps = [ca.sqrt(ca.sumsqr(oMf_p[self.spheres[i][0]] - oMf_p[self.spheres[j][0]]) + 1e-10) - (self.spheres[i][1] + self.spheres[j][1] + self.self_margin) for i, j in self.thigh_arm_pairs]
        out = {**base, 'inv_both': ca.Function('inv_both', [q, v, a, f_both], [rnea - jL.T @ f_both[:3] - jR.T @ f_both[3:6]]),
               'inv_lh': ca.Function('inv_lh', [q, v, a, f_one], [rnea - jL.T @ f_one]), 'inv_rh': ca.Function('inv_rh', [q, v, a, f_one], [rnea - jR.T @ f_one]),
               'palm_kin': ca.Function('palm_kin', [q, v], [ca.vertcat(oMf_p[self.palm_frames['LH']], oMf_p[self.palm_frames['RH']]), ca.vertcat(jL @ v, jR @ v)]),
               'feet_pos': ca.Function('feet_pos', [q], [ca.vertcat(oMf_p[self.foot_frames['LF_hl']], oMf_p[self.foot_frames['RF_hl']])]),
               'floor_clear': self.clear_fn('floor_clear', q, oMf_p, self.non_wrist_body_spheres + list(self.foot_spheres), lambda p, r: p[2] - float(r)),
               'thigh_arm_clear': ca.Function('tac', [q], [sx_ks_min(ta_gaps, beta=180.0)]) if ta_gaps else None}
        self._sym_cache[arena] = out; return out


@dataclass
class Phase: name: str; mode: str; n: int; T: tuple[float, float]; phi0: float; phi1: float
@dataclass
class ThomasProblem: robot: ThomasRobot; arena: ThomasArena; phases: list[Phase]; keyframes: list[np.ndarray]


def make_problem() -> ThomasProblem:
    r, a = ThomasRobot('g1'), ThomasArena()
    phases = [Phase('double_hand_front', 'both', 8, (0.14, 0.42), -np.pi / 6, +np.pi / 6), Phase('lh_single_support', 'lh', 16, (0.16, 0.46), +np.pi / 6, +5 * np.pi / 6),
              Phase('double_hand_back', 'both', 8, (0.14, 0.42), +5 * np.pi / 6, +7 * np.pi / 6), Phase('rh_single_support', 'rh', 16, (0.16, 0.46), +7 * np.pi / 6, +11 * np.pi / 6)]
    kfs = []
    for p in phases:
        qk = r.solve_flair_pose(a, p.phi0, ('LH', 'RH'))
        if kfs: qk[3:7] = align_quat_hemi(qk[3:7], kfs[-1][3:7])
        kfs.append(qk)
    kfs.append(kfs[0].copy()); kfs[-1][3:7] = align_quat_hemi(kfs[-1][3:7], kfs[-2][3:7])
    return ThomasProblem(r, a, phases, kfs)


def build_motion_spec(pb: ThomasProblem) -> MotionSpec:
    r, arena = pb.robot, pb.arena; fn = r.symbolic(arena)
    lh_fid, rh_fid, lf_hl, rf_hl = r.palm_frames['LH'], r.palm_frames['RH'], r.foot_frames['LF_hl'], r.foot_frames['RF_hl']
    q_s = ca.SX.sym('q', r.nq); oMf_p = r.tree.sx_frames_fk(q_s)[2]
    z_fn = {'lh': ca.Function('thomas_lh_z', [q_s], [oMf_p[lh_fid][2]]), 'rh': ca.Function('thomas_rh_z', [q_s], [oMf_p[rh_fid][2]])}
    body = BodySpec('g1', r, pb.keyframes[0].copy(), h_ref=0.65, use_symmetry_cost=False, use_non_pitch_cost=False)
    mp_tbl = [((0, -INF, -0.22, 0), (1, 0.08, INF, 0), (0, -INF, -0.34, 'm')),
              ((0, -INF, -0.18, 0), (1, -INF, -0.10, 0), (1, -INF, -0.35, 'm')),
              ((0, 0.18, INF, 0), (1, -INF, -0.10, 0), (0, 0.32, INF, 'm')),
              ((0, 0.18, INF, 0), (1, 0.10, INF, 0), (1, 0.35, INF, 'm'))]
    phases = []
    for ip, p in enumerate(pb.phases):
        n, mid_k = p.n, p.n // 2
        lh_c = ContactSpec('lh', 'g1', 'surface', frame_ids=(lh_fid,), z_plane=0.0, pos_tol=2e-3, box_xy=((-0.28, 0.28), (0.09, 0.35)), friction=arena.friction, pos_at_start_only=True, skip_start_fixed=False, skip_end_fixed_v=False)
        rh_c = ContactSpec('rh', 'g1', 'surface', frame_ids=(rh_fid,), z_plane=0.0, pos_tol=2e-3, box_xy=((-0.28, 0.28), (-0.35, -0.09)), friction=arena.friction, pos_at_start_only=True, skip_start_fixed=False, skip_end_fixed_v=(ip == len(pb.phases) - 1))
        contacts = (lh_c, rh_c) if p.mode == 'both' else ((lh_c,) if p.mode == 'lh' else (rh_c,))
        clearances = [ClearanceSpec(('g1',), fn['floor_clear'], 0.050, 'nodes', skip_start_fixed=False), ClearanceSpec(('g1',), fn['floor_clear'], 0.042, 'mid'), ClearanceSpec(('g1',), fn['floor_clear'], 0.036, 'interior')]
        if fn['selfcol'] is not None: clearances += [ClearanceSpec(('g1',), fn['selfcol'], 0.005, 'nodes', skip_start_fixed=False), ClearanceSpec(('g1',), fn['selfcol'], 0.003, 'mid')]
        if fn['thigh_arm_clear'] is not None: clearances.append(ClearanceSpec(('g1',), fn['thigh_arm_clear'], 0.002, 'interior'))
        goals = [MidpointGoal('g1', lf_hl, rf_hl, ax, lo, hi, at=mid_k if at == 'm' else at) for ax, lo, hi, at in mp_tbl[ip]]
        if p.mode in ('lh', 'rh'):
            free_h = 'rh' if p.mode == 'lh' else 'lh'; free_fid = rh_fid if p.mode == 'lh' else lh_fid
            clearances.append(ClearanceSpec(('g1',), z_fn[free_h], 0.015, 'mid'))
            goals += [FrameGoal('g1', free_fid, 2, 0.015, INF, at=slice(1, n)), FrameGoal('g1', free_fid, 2, 0.08, 0.38, at=mid_k)]
        q_nom_mid = pb.keyframes[ip].copy(); q_nom_mid[r.iq] = 0.5 * (pb.keyframes[ip][r.iq] + pb.keyframes[ip + 1][r.iq])
        phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clearances), tuple(goals), q_nom_override={'g1': q_nom_mid}, metadata={'mode': p.mode}))
    return MotionSpec('thomas', (body,), tuple(phases), DimensionlessCostCfg(), periodic_goals=(PeriodicGoal('g1', (0.0, 0.0, 0.0), match_acc=False, match_forces=False),))


def build(pb: ThomasProblem, stage: int = 2): return compile_build(pb, build_motion_spec)


def initial_guess(pb: ThomasProblem) -> list[dict]:
    r, a, mg, guess = pb.robot, pb.arena, pb.robot.mass * G, []
    for ip, p in enumerate(pb.phases):
        T = 0.28 if p.mode == 'both' else 0.36; t = np.linspace(0.0, T, p.n + 1); ah = ('LH', 'RH') if p.mode == 'both' else (('LH',) if p.mode == 'lh' else ('RH',))
        qa, qb = pb.keyframes[ip].copy(), pb.keyframes[ip + 1].copy(); qm = r.solve_flair_pose(a, 0.5 * (p.phi0 + p.phi1), ah, q_seed=interp_q(r.tree, qa, qb, 0.5)); qm[3:7] = align_quat_hemi(qm[3:7], qa[3:7])
        Q = np.zeros((r.nq, p.n + 1))
        for k, sk in enumerate(t / T):
            w0, wm, w1 = 2 * (sk - 0.5) * (sk - 1), 4 * sk * (1 - sk), 2 * sk * (sk - 0.5); qk = interp_q(r.tree, qa, qb, sk)
            qk[:3], qk[7:] = w0 * qa[:3] + wm * qm[:3] + w1 * qb[:3], np.clip(w0 * qa[7:] + wm * qm[7:] + w1 * qb[7:], r.qlo + 0.01, r.qhi - 0.01)
            qk[3:7] = interp_q(r.tree, interp_q(r.tree, qa, qm, sk), interp_q(r.tree, qm, qb, sk), sk)[3:7]
            if k > 0: qk[3:7] = align_quat_hemi(qk[3:7], Q[3:7, k - 1])
            Q[:, k] = qk
        Q[:, 0], Q[:, -1] = qa, qb; Q[3:7, -1] = align_quat_hemi(Q[3:7, -1], Q[3:7, -2]); V, A = fd_vel_acc(r.tree, Q, t)
        L = np.zeros((6 if p.mode == 'both' else 3, p.n + 1)); L[[2, 5] if p.mode == 'both' else [2], :] = 0.5 * mg if p.mode == 'both' else mg
        guess.append(dict(Q=Q, V=V, A=A, L=L, T=T))
    v_avg = 0.5 * (guess[0]['V'][:, 0] + guess[-1]['V'][:, -1]); guess[0]['V'][:, 0] = guess[-1]['V'][:, -1] = v_avg; return guess


def solve(pb: ThomasProblem, guess=None, max_iter=1200, tol=1e-6, verbose=True, ipopt=None):
    return solve_unified(pb, build_motion_spec, initial_guess, 'g1', _CMAP_G, unpack_map=_CMAP_U, guess=guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt)


def export_tiled_250hz(pb: ThomasProblem, sol: list[dict], n_cycles: int = 3, dt: float = 1.0 / 250.0) -> dict:
    def _on(out, gi, cyc, ip, item, k, frac, h, tg):
        m = item['mode']
        out['F_hand'][gi, slice(None) if m == 'both' else (slice(0, 3) if m == 'lh' else slice(3, 6))] = eval_quad(item['L'], item['Lm'], k, frac)
    return sample_coupled_250hz(sol, [('', pb.robot.tree, 'Q', 'V', 'A', 'Am', False)], dt=dt, n_cycles=n_cycles, force_specs=[('F_hand', '__none__', '__none__', 6)], on_sample=_on)


def audit_trajectory(pb: ThomasProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena); mg = r.mass * G; inv_map = {'both': fn['inv_both'], 'lh': fn['inv_lh'], 'rh': fn['inv_rh']}
    def _extra(tr, _ser, s):
        Q, V, modes = tr['Q'], tr['V'], tr['modes']; N = len(tr['t'])
        fp, pp = np.array(fn['feet_pos'].map(N)(Q.T)).T, np.array(fn['palm_kin'].map(N)(Q.T, V.T)[0]).T
        fa = np.unwrap(np.arctan2(0.5 * (fp[:, 1] + fp[:, 4]), 0.5 * (fp[:, 0] + fp[:, 3])))
        lh_m, rh_m = np.array([str(m) == 'lh' for m in modes]), np.array([str(m) == 'rh' for m in modes])
        max_hz = max(float(np.max(pp[lh_m, 5])) if np.any(lh_m) else 0.0, float(np.max(pp[rh_m, 2])) if np.any(rh_m) else 0.0)
        return dict(n_cycles=int(tr.get('n_cycles', 3)), total_flair_revolutions=float(abs(fa[-1] - fa[0]) / (2 * np.pi)), min_foot_z_m=float(min(np.min(fp[:, 2]), np.min(fp[:, 5]))),
                    max_lifted_hand_z_m=max_hz, min_floor_clear_mm=s['min_env_clear_mm'], max_mujoco_floor_pen_mm=s['max_mujoco_env_pen_mm'])
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: inv_map[m],
        force_for_mode=lambda m, tr, idx: tr['F_hand'][idx] if m == 'both' else (tr['F_hand'][idx, :3] if m == 'lh' else tr['F_hand'][idx, 3:6]),
        env_geom_filter=lambda mm, gi: (mm.geom(gi).name or '') == 'floor',
        rob_geoms_for_mode=lambda mm, ra, _m: {gi for gi in ra if 'hand_col' not in (mm.geom(gi).name or '') and 'wrist' not in mm.body(mm.geom_bodyid[gi]).name},
        cone_viol_fn=lambda i, _m, tr: pyramid_cone_viol(tr['F_hand'][i], arena.friction, 2) / mg,
        env_clear_fn={'*': fn['floor_clear']}, selfcol_fn=fn['selfcol'], extra_summary_fn=_extra,
    )


def run_extension(out_dir=None, max_iter=None, fps=30, render_only=False, verbose=True):
    pb = make_problem(); od = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    def _solve():
        sol, meta = solve(pb, max_iter=max_iter or 1200, verbose=verbose, ipopt={
            'ipopt.output_file': str(od / 'ipopt.log'), 'ipopt.file_print_level': 5,
            'ipopt.mu_strategy': 'adaptive',
        })
        return export_tiled_250hz(pb, sol, n_cycles=3), meta
    return run_standard_task(
        tag='thomas', out_dir=od, pb=pb, solve_fn=_solve, audit_fn=audit_trajectory, cams={'iso': 'studio_iso', 'top': 'studio_top'},
        poster_t_fn=lambda tr: 0.50 * float(tr.get('cycle_duration', tr['t'][-1] / 3.0)),
        strip_t_fn=lambda tr: list(np.linspace(0.0, 1.5 * float(tr.get('cycle_duration', tr['t'][-1] / 3.0)), 12)),
        strip_labels=['1. Front Support', '2. Shift Left', '3. LH Single (-Y)', '4. Whip to Front', '5. Supine Straddle', '6. Shift Right', '7. RH Single (+Y)', '8. Complete 360', '9. Rev 2 Front', '10. Rev 2 LH Whip', '11. Rev 2 Supine', '12. Rev 2 RH Whip'],
        save_keys=['t', 'Q', 'V', 'A', 'F_hand', 'modes', 'phase_names', 'phase_idx', 'phase_edges', 'cycle_duration', 'n_cycles'], fps=fps, hold_start_s=0.0, hold_end_s=0.0, render_only=render_only, verbose=verbose,
    )


if __name__ == '__main__':
    run_extension()
