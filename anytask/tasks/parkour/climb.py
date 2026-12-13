"""Unitree G1 Overhanging Bouldering & Mid-Air Dyno Rock Climb (`python -m anytask climb`)."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from anytask import (
    ApparatusRobot, G, SL, align_quat_hemi, audit_single_body_250hz,
    ballistic_flight_guess, default_out_dir, eval_quad, fd_vel_acc, finalize_studio_scene,
    init_studio_scene, interp_q, jac_wrench, kin_fn, run_standard_task, ry_quat,
    sample_coupled_250hz, selfcol_ik_term, set_joints, solve_pose_ik,
    sx_ks_min, xml_camera, xml_geom, xml_lights, xml_materials,
)
from anyto.unified import BodySpec, BoxGoal, ContactSpec, DimensionlessCostCfg, JointBox, MotionSpec, PhaseSpec, PostureHint, StateFix, compile_motion, solve_motion
from anytask.apparatus import clr, compile_build

LIMB_NAMES = ('LF', 'RF', 'LH', 'RH')
DEFAULT_OUT_DIR = default_out_dir('climb')


@dataclass(frozen=True)
class ClimbArena:
    x0_base: float = 0.36; overhang_deg: float = 8.0; wall_thick: float = 0.36; wall_half_y: float = 1.55; wall_len: float = 3.70
    hold_protrude: float = 0.055; friction: float = 0.90

    @property
    def th(self): return float(np.radians(self.overhang_deg))
    def x_wall(self, z): return float(self.x0_base - z * np.tan(self.th))
    def hold_pos(self, y, z): return np.array([self.x_wall(z) - self.hold_protrude, float(y), float(z)], float)

    def holds(self):
        specs = {'F1': (+0.24, 0.36, 'hold_teal'), 'F2': (-0.24, 0.44, 'hold_teal'), 'F3': (+0.26, 0.88, 'hold_teal'), 'F4': (-0.24, 1.06, 'hold_teal'),
                 'F5': (+0.22, 1.48, 'hold_teal'), 'F6': (-0.22, 1.62, 'hold_teal'), 'H1': (+0.26, 1.38, 'hold_coral'), 'H2': (-0.26, 1.48, 'hold_coral'),
                 'H3': (-0.30, 1.88, 'hold_coral'), 'H4': (+0.30, 2.04, 'hold_coral'), 'H5': (+0.20, 2.74, 'hold_gold'), 'H6': (-0.20, 2.74, 'hold_gold')}
        return {k: (self.hold_pos(y, z), mat) for k, (y, z, mat) in specs.items()}

    def sx_wall_floor_clear(self, p, rad, *, include_floor=True, ks_beta=350.0):
        c, s = float(np.cos(self.th)), float(np.sin(self.th))
        d_wall = (self.x0_base - p[0]) * c - p[2] * s - float(rad)
        return sx_ks_min([d_wall, p[2] - float(rad)], beta=ks_beta) if include_floor else d_wall

    def np_wall_floor_clear(self, p, rad, *, include_floor=True):
        c, s = float(np.cos(self.th)), float(np.sin(self.th))
        dw = float((self.x0_base - p[0]) * c - p[2] * s - rad)
        return min(dw, float(p[2] - rad)) if include_floor else dw

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction, add_floor=True, strip_body_lights=True)
        xml_materials(asset, [('wall_ply', '0.84 0.78 0.68 1.0', 0.08, 0.12), ('wall_frame', '0.24 0.28 0.34 1.0', 0.20, 0.25), ('crash_pad', '0.16 0.36 0.64 1.0', 0.10, 0.12),
                              ('hold_coral', '0.88 0.24 0.20 1.0', 0.18, 0.22), ('hold_teal', '0.12 0.64 0.62 1.0', 0.18, 0.22), ('hold_gold', '0.96 0.70 0.12 1.0', 0.28, 0.35),
                              ('hold_lime', '0.45 0.76 0.22 1.0', 0.16, 0.20), ('hold_violet', '0.54 0.32 0.78 1.0', 0.16, 0.20)])
        xml_lights(wb, [('-4.5 -5.2 7.5', '0.52 0.48 -0.70', '0.78 0.78 0.78', True, {'directional': 'true', 'specular': '0.22 0.22 0.22'}),
                        ('-2.5 5.0 6.0', '0.35 -0.45 -0.82', '0.40 0.42 0.46', False, {'directional': 'true', 'specular': '0.10 0.10 0.10'})])
        xml_geom(wb, 'crash_pad', 'box', pos=[-0.75, 0.0, -0.008], size=[1.25, 1.55, 0.009], material='crash_pad')
        wbody = ET.SubElement(wb, 'body', {'name': 'climb_wall', 'pos': '0 0 0'})
        c, s = float(np.cos(self.th)), float(np.sin(self.th)); hz, hx = 0.5 * self.wall_len, 0.5 * self.wall_thick
        pc, q_w = [self.x0_base + hx * c - hz * s, 0.0, hz * c + hx * s], ry_quat(-self.th)[[3, 0, 1, 2]]
        q_str = f'{q_w[0]:.6f} {q_w[1]:.6f} {q_w[2]:.6f} {q_w[3]:.6f}'
        ET.SubElement(wbody, 'geom', {'name': 'boulder_wall_slab', 'type': 'box', 'pos': f'{pc[0]:.5f} 0 {pc[2]:.5f}', 'quat': q_str, 'size': f'{hx:.4f} {self.wall_half_y:.4f} {hz:.4f}', 'material': 'wall_ply', 'contype': '1', 'conaffinity': '1', 'friction': f'{self.friction} 0.005 0.0001'})
        for sy, sn in ((-self.wall_half_y - 0.04, 'R'), (+self.wall_half_y + 0.04, 'L')):
            ET.SubElement(wbody, 'geom', {'name': f'wall_trim_{sn}', 'type': 'box', 'pos': f'{pc[0]:.5f} {sy:.4f} {pc[2]:.5f}', 'quat': q_str, 'size': f'{hx + 0.02:.4f} 0.04 {hz + 0.02:.4f}', 'material': 'wall_frame', 'contype': '0', 'conaffinity': '0'})
        for nm, (pos, mat) in self.holds().items():
            is_top, is_f = nm in ('H5', 'H6'), nm.startswith('F')
            xml_geom(wbody, f'hold_{nm}', 'box', pos=[pos[0] + 0.022, pos[1], pos[2]], size=[0.055, 0.095 if is_top else (0.065 if not is_f else 0.060), 0.036 if is_top else 0.026], material=mat)
        for idx, (y, z, mat) in enumerate([(-0.95, 0.72, 'hold_lime'), (-0.82, 1.35, 'hold_violet'), (-1.05, 2.05, 'hold_lime'), (-0.88, 2.75, 'hold_violet'), (+0.92, 0.85, 'hold_violet'), (+1.05, 1.55, 'hold_lime'), (+0.85, 2.25, 'hold_violet'), (+0.98, 2.95, 'hold_lime')]):
            hp = self.hold_pos(y, z); xml_geom(wbody, f'decor_hold_{idx}', 'box', pos=[hp[0] + 0.020, hp[1], hp[2]], size=[0.048, 0.060, 0.026], material=mat)
        xml_camera(wb, 'studio_iso', '-3.10 -3.45 2.05', '0.73 -0.68 0.00 0.05 0.05 0.997', 48)
        xml_camera(wb, 'studio_profile', '-0.35 -4.60 1.85', '1 0 0 0 0 1', 46)
        return finalize_studio_scene(root, out_xml)


class ClimbRobot(ApparatusRobot):
    def __init__(self, config_path=None):
        super().__init__(config_path or 'g1', gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
        t = self.tree; l_an, r_an = t.get_frame_id('left_ankle_roll_link'), t.get_frame_id('right_ankle_roll_link')
        self.limb_frames = {'LF': self.add_contact_frame('left_climb_toe', l_an, [0.095, 0.0, -0.028]), 'RF': self.add_contact_frame('right_climb_toe', r_an, [0.095, 0.0, -0.028]),
                            'LH': self.add_contact_frame('left_climb_jug', self.hand_link_frames['LH'], [0.088, -0.015, 0.0]), 'RH': self.add_contact_frame('right_climb_jug', self.hand_link_frames['RH'], [0.088, +0.015, 0.0])}
        self.core_body_spheres = [(f, r, lk) for f, r, lk in self.body_spheres if 'wrist' not in lk]
        self.lf_sph, self.rf_sph = [(f, r, lk) for f, r, lk in self.foot_spheres if 'left' in lk], [(f, r, lk) for f, r, lk in self.foot_spheres if 'right' in lk]
        self.lh_sph, self.rh_sph = [(f, r, 'lh') for f, r in self.hand_mesh_spheres['LH']], [(f, r, 'rh') for f, r in self.hand_mesh_spheres['RH']]

    def solve_climb_pose(self, arena, contacts, q_seed=None, pelvis_dz=0.0):
        pts = list(contacts.values()); z_mid = float(np.mean([p[2] for p in pts])) + pelvis_dz; y_mid = float(np.mean([p[1] for p in pts])); x_hint = arena.x_wall(z_mid) - 0.36
        q0 = self.tree.neutral() if q_seed is None else q_seed.copy()
        if q_seed is None:
            q0[:3], q0[3:7] = [x_hint, y_mid, z_mid], ry_quat(-0.08)
            set_joints(self, q0, [('hip_pitch_joint', -0.65, False), ('knee_joint', 0.95, False), ('ankle_pitch_joint', -0.25, False), ('hip_roll_joint', 0.24, True), ('shoulder_pitch_joint', -2.10, False), ('shoulder_roll_joint', 0.25, True), ('elbow_joint', 0.75, False)], sym=True, clip_margin=0.04)
        sc_pen = selfcol_ik_term(self)
        free_sph = list(self.core_body_spheres) + [s for nm, sph in (('LF', self.lf_sph), ('RF', self.rf_sph), ('LH', self.lh_sph), ('RH', self.rh_sph)) if nm not in contacts for s in sph]
        def res(q, z):
            op = self.tree.frame_placements(q)[3]
            return np.concatenate([140.0 * (op[self.limb_frames[nm]] - tgt) for nm, tgt in contacts.items()] + [95.0 * np.array([max(0.0, 0.025 - arena.np_wall_floor_clear(op[f], rad)) for f, rad, _ in free_sph]), 95.0 * sc_pen(op), 6.0 * np.array([z[3], z[5]]), 2.0 * (q[:3] - [x_hint, y_mid, z_mid]), 0.35 * (z[6:] - q0[self.iq])])
        return solve_pose_ik(self, q0, res, p_ref=np.array([x_hint, y_mid, z_mid]), R_ref=Rot.from_euler('y', -0.08), pos_box=([-0.32, -0.32, -0.35], [0.22, 0.32, 0.35]), rot_box=([-0.32, -0.45, -0.35], [0.32, 0.45, 0.35]), q_margin=0.02, max_nfev=260, align_quat=True)

    def symbolic(self, arena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base = self.symbolic_base()
        t = self.tree; dv, f4, p_h = ca.SX.sym('dv', t.nv), ca.SX.sym('f4', 12), ca.SX.sym('p_h', 6)
        z0 = ca.SX.zeros(t.nv); M_dv = t.sx_rnea(q, z0, dv) - t.sx_rnea(q, z0, z0)
        limb_clr = {nm: self.clear_fn(f'lclr_{nm}', q, oMf_p, sph, arena.sx_wall_floor_clear) for nm, sph in (('LF', self.lf_sph), ('RF', self.rf_sph), ('LH', self.lh_sph), ('RH', self.rh_sph))}
        out = {**base, 'inv_flight': base['inv_dyn_flight'],
               'inv_dyn': ca.Function('inv_dyn', [q, v, a, f4], [rnea - jac_wrench(jac, self.limb_frames, LIMB_NAMES, f4)]),
               'imp_hands': ca.Function('imp_hands', [q, dv, p_h], [M_dv - jac_wrench(jac, self.limb_frames, ('LH', 'RH'), p_h)]),
               'limb_kin': kin_fn('limb_kin', q, v, oMf_p, jac, self.limb_frames, LIMB_NAMES),
               'body_clear': self.clear_fn('body_clear', q, oMf_p, self.core_body_spheres, arena.sx_wall_floor_clear),
               'limb_clear': limb_clr}
        self._sym_cache[arena] = out; return out


@dataclass
class Phase: name: str; contacts: dict[str, str]; n: int; T: tuple[float, float]; mode: str = 'climb'
@dataclass
class ClimbProblem: robot: ClimbRobot; arena: ClimbArena; holds: dict[str, np.ndarray]; phases: list[Phase]; keyframes: list[np.ndarray]


def _jug_cone(f_s): fx, fy, fz = f_s[0], f_s[1], f_s[2]; return ca.vertcat(fz, 0.90 * fz + 60.0 / SL - fx, fx + 1.10 * fz + 80.0 / SL, 0.90 * fz + 40.0 / SL - fy, 0.90 * fz + 40.0 / SL + fy)
def _foothold_cone(f_s, mu): fx, fy, fz = f_s[0], f_s[1], f_s[2]; return ca.vertcat(fz, mu * fz - fx, fx + mu * fz + 25.0 / SL, mu * fz - fy, mu * fz + fy)


def make_problem() -> ClimbProblem:
    r, a = ClimbRobot('g1'), ClimbArena(); holds = {k: v[0] for k, v in a.holds().items()}
    phases = [Phase('reach_RH_H3', {'LF': 'F1', 'RF': 'F2', 'LH': 'H1'}, 6, (0.34, 0.72)), Phase('step_LF_F3', {'RF': 'F2', 'LH': 'H1', 'RH': 'H3'}, 6, (0.34, 0.72)),
              Phase('reach_LH_H4', {'LF': 'F3', 'RF': 'F2', 'RH': 'H3'}, 6, (0.34, 0.72)), Phase('step_RF_F4', {'LF': 'F3', 'LH': 'H4', 'RH': 'H3'}, 6, (0.34, 0.72)),
              Phase('dyno_coil_launch', {'LF': 'F3', 'RF': 'F4', 'LH': 'H4', 'RH': 'H3'}, 7, (0.28, 0.62)), Phase('dyno_flight', {}, 7, (0.16, 0.42), 'flight'),
              Phase('top_jug_catch', {'LH': 'H5', 'RH': 'H6'}, 7, (0.32, 0.70), 'catch'), Phase('top_match_finish', {'LF': 'F5', 'RF': 'F6', 'LH': 'H5', 'RH': 'H6'}, 6, (0.35, 0.75))]
    kf_c = [{'LF': 'F1', 'RF': 'F2', 'LH': 'H1', 'RH': 'H2'}, {'LF': 'F1', 'RF': 'F2', 'LH': 'H1', 'RH': 'H3'}, {'LF': 'F3', 'RF': 'F2', 'LH': 'H1', 'RH': 'H3'},
            {'LF': 'F3', 'RF': 'F2', 'LH': 'H4', 'RH': 'H3'}, {'LF': 'F3', 'RF': 'F4', 'LH': 'H4', 'RH': 'H3'}, {'LF': 'F3', 'RF': 'F4', 'LH': 'H4', 'RH': 'H3'},
            {'LH': 'H5', 'RH': 'H6'}, {'LF': 'F5', 'RF': 'F6', 'LH': 'H5', 'RH': 'H6'}, {'LF': 'F5', 'RF': 'F6', 'LH': 'H5', 'RH': 'H6'}]
    kfs = []
    for idx, cs in enumerate(kf_c):
        qk = r.solve_climb_pose(a, {nm: holds[h] for nm, h in cs.items()}, q_seed=kfs[-1] if kfs else None, pelvis_dz={4: -0.14, 5: 0.10, 6: -0.42}.get(idx, -0.05))
        if kfs: qk[3:7] = align_quat_hemi(qk[3:7], kfs[-1][3:7])
        kfs.append(qk)
    return ClimbProblem(r, a, holds, phases, kfs)


def build_motion_spec(pb: ClimbProblem) -> MotionSpec:
    r, arena, holds = pb.robot, pb.arena, pb.holds; fn = r.symbolic(arena); bclr, lclr = fn['body_clear'], fn['limb_clear']
    foot_cone, jug_cone = (lambda _q, f, _mu=arena.friction: _foothold_cone(f, _mu)), (lambda _q, f: _jug_cone(f))
    phases: list[PhaseSpec] = []
    for ip, p in enumerate(pb.phases):
        n = p.n
        contacts = tuple(ContactSpec(nm, 'g1', 'surface', frame_ids=(r.limb_frames[nm],), pin_xyz=(tuple(float(x) for x in holds[p.contacts[nm]]),), pin_tol=2e-3, pos_at_start_only=True,
                                     friction=arena.friction, surface_cone_fn=foot_cone if nm in ('LF', 'RF') else jug_cone) for nm in LIMB_NAMES if nm in p.contacts)
        clearances = [clr(bclr, 0.018), clr(bclr, 0.014, 'mid'), clr(bclr, 0.012, 'interior')] + ([clr(fn['selfcol'], 0.002, 'both'), clr(fn['selfcol'], 0.0, 'interior')] if fn['selfcol'] is not None else [])
        clearances += [c for nm in LIMB_NAMES if nm not in p.contacts for c in (clr(lclr[nm], 0.010, 'nodes', slice(1, n), False), clr(lclr[nm], 0.010, 'mid'), clr(lclr[nm], 0.006, 'interior'))]
        goals = [PostureHint('g1', pb.keyframes[ip + 1][r.iq], slice(n // 2, n + 1))] + ([StateFix('g1', q=pb.keyframes[0], v=np.zeros(r.nv), at='start')] if ip == 0 else [])
        goals += ([BoxGoal('g1', 2, 1.80, 4.40, at='end', is_vel=True)] if p.name == 'dyno_coil_launch' else [])
        goals += ([StateFix('g1', v=np.zeros(r.nv), at='end'), JointBox('g1', pb.keyframes[-1][r.iq], tol=0.25, at='end')] if ip == len(pb.phases) - 1 else [])
        phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clearances), tuple(goals), q_nom_override={'g1': pb.keyframes[ip]}, sym_scale={'g1': 0.0}, metadata={'mode': p.mode}))
    return MotionSpec(name='climb', bodies=(BodySpec(name='g1', robot=r, q_nom=pb.keyframes[0].copy(), h_ref=0.80),), phases=tuple(phases), cost=DimensionlessCostCfg())


def build(pb: ClimbProblem):
    return compile_build(pb, build_motion_spec)


def initial_guess(pb: ClimbProblem) -> list[dict]:
    r, fn = pb.robot, pb.robot.symbolic(pb.arena); mg = r.mass * G; guess = []
    for ip, p in enumerate(pb.phases):
        T = 0.5 * (p.T[0] + p.T[1]); qa, qb = pb.keyframes[ip], pb.keyframes[ip + 1]
        if p.mode == 'flight':
            Q, V, A = ballistic_flight_guess(r, fn['com'], qa, qb, p.n, T, -0.08, -0.08); guess.append(dict(Q=Q, V=V, A=A, L=np.zeros((0, p.n + 1)), T=T))
        else:
            t = np.linspace(0.0, T, p.n + 1); Q = np.column_stack([interp_q(r.tree, qa, qb, 3 * sk ** 2 - 2 * sk ** 3) for sk in t / T])
            for k in range(1, p.n + 1): Q[3:7, k] = align_quat_hemi(Q[3:7, k], Q[3:7, k - 1])
            V, A = fd_vel_acc(r.tree, Q, t, v0=0.0 if ip == 0 else None, v1=0.0 if ip == len(pb.phases) - 1 else None)
            act = [nm for nm in LIMB_NAMES if nm in p.contacts]; L = np.zeros((3 * len(act), p.n + 1)); L[2::3, :] = mg / max(len(act), 1)
            item = dict(Q=Q, V=V, A=A, L=L, T=T)
            if p.mode == 'catch': pi = np.zeros(6); pi[[2, 5]] = 0.25 * mg; item['P_imp'] = pi
            guess.append(item)
    return guess


_act = lambda p: [nm for nm in LIMB_NAMES if nm in p.contacts]


def _pack_guess(pb: ClimbProblem, raw_guess: list[dict]) -> list[dict]:
    def one(p, g):
        F, P = g.get('L') if g.get('L') is not None else g.get('F'), g.get('P_imp')
        return dict(T=g['T'], bodies={'g1': dict(Q=g['Q'], V=g['V'], A=g['A'])},
                    contacts={nm: dict(F=None if F is None else F[3 * j:3 * j + 3], P_imp=None if P is None else P[3 * j:3 * j + 3]) for j, nm in enumerate(_act(p))})
    return [g if 'bodies' in g else one(p, g) for p, g in zip(pb.phases, raw_guess)]


def _unpack_sol(pb: ClimbProblem, sol_u: list[dict]) -> list[dict]:
    out = []
    for p, s in zip(pb.phases, sol_u):
        b, act = s['bodies']['g1'], _act(p); cs = [s['contacts'][nm] for nm in act]
        L, Lm = (np.vstack([c[k] for c in cs]) if cs else np.zeros((0, b[q].shape[1])) for k, q in (('F', 'Q'), ('Fm', 'Am')))
        P_imp = np.concatenate([c['P_imp'] for c in cs]) if cs and all(c['P_imp'] is not None for c in cs) else None
        out.append(dict(name=s['name'], mode=p.mode, active_limbs=act, Q=b['Q'], V=b['V'], A=b['A'], Am=b['Am'], T=s['T'], L=L, Lm=Lm, P_imp=P_imp))
    return out


def solve(pb: ClimbProblem, guess=None, max_iter=1200, tol=1e-6, verbose=True, ipopt=None):
    sol_u, meta = solve_motion(compile_motion(build_motion_spec(pb)), _pack_guess(pb, initial_guess(pb) if guess is None else guess), max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt)
    return _unpack_sol(pb, sol_u), meta


def audit_trajectory(pb: ClimbProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, pb.robot.symbolic(pb.arena)
    def _rob_g(mj_m, rob_all, m):
        if m == 'flight': return rob_all
        return {gi for gi in rob_all if 'ankle_roll' not in mj_m.body(mj_m.geom_bodyid[gi]).name and 'hand_col' not in (mj_m.geom(gi).name or '') and 'wrist' not in mj_m.body(mj_m.geom_bodyid[gi]).name}
    def _extra(tr, _ser, s):
        t, Q, modes = tr['t'], tr['Q'], tr['modes']; dm = np.array([str(m) == 'flight' for m in modes])
        return dict(overhang_deg=float(arena.overhang_deg), top_hold_z_m=float(pb.holds['H5'][2]), climb_gain_m=float(Q[-1, 2] - Q[0, 2]),
                    dyno_air_time_s=float(np.sum(np.diff(t)[dm[:-1]])) if np.any(dm) else 0.0, min_wall_clear_mm=s['min_env_clear_mm'])
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: fn['inv_flight'] if m == 'flight' else fn['inv_dyn'],
        force_for_mode=lambda m, tr, idx: None if m == 'flight' else tr['F4'][idx],
        env_body_names=('climb_wall',), env_geom_filter=lambda mm, gi: mm.body(mm.geom_bodyid[gi]).name == 'climb_wall' or (mm.geom(gi).name or '') == 'floor',
        rob_geoms_for_mode=_rob_g, env_clear_fn={'*': fn['body_clear']}, selfcol_fn=fn['selfcol'], extra_summary_fn=_extra,
    )


def run_extension(out_dir=None, max_iter=None, fps=30, render_only=False, verbose=True):
    pb = make_problem(); od = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    def _solve():
        sol, meta = solve(pb, max_iter=max_iter or 1200, verbose=verbose, ipopt={'ipopt.output_file': str(od / 'ipopt.log'), 'ipopt.file_print_level': 5})
        def _on(out, gi, cyc, ip, p, k, frac, h, tg):
            if not p['L'].shape[0]: return
            val = eval_quad(p['L'], p['Lm'], k, frac)
            for j, nm in enumerate(p['active_limbs']): idx = LIMB_NAMES.index(nm); out['F4'][gi, 3 * idx:3 * idx + 3] = val[3 * j:3 * j + 3]
        return sample_coupled_250hz(sol, [('', pb.robot.tree, 'Q', 'V', 'A', 'Am', False)], force_specs=[('F4', '__none__', '__none__', 12)], on_sample=_on), meta
    return run_standard_task(
        tag='climb', out_dir=od, pb=pb, solve_fn=_solve, audit_fn=audit_trajectory, cams={'iso': 'studio_iso', 'profile': 'studio_profile'},
        poster_t_fn=(5, 0.5), strip_t_fn=[(0, 0), (0, .5), (1, 0), (1, .5), (2, .5), (3, .5), (4, .5), (5, 0), (5, .5), (6, 0), (6, .5), 'end'],
        strip_labels=['1. 4-Limb Start', '2. Reach RH', '3. Lock H3', '4. Step LF', '5. Reach LH', '6. High RF', '7. Dyno Coil', '8. Dyno Launch', '9. Mid-Air Dyno', '10. Top Jug Catch', '11. High Feet', '12. Top-Out Hold'],
        save_keys=['t', 'Q', 'V', 'A', 'F4', 'modes', 'phase_names', 'phase_idx', 'phase_edges'], fps=fps, hold_end_s=0.60, render_only=render_only, verbose=verbose,
    )


if __name__ == '__main__':
    run_extension()
