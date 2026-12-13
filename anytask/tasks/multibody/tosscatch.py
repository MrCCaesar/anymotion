"""Coupled Multi-Robot Acrobatics: Unitree G1 Tosses & Catches Open-Beni 1080-deg Triple Backflip (`python -m to.ext tosscatch`)."""
from dataclasses import dataclass
import json
from pathlib import Path
import casadi as ca, mujoco, numpy as np
from anyto.unified import (
    BodySpec, BoxGoal, ContactSpec, DimensionlessCostCfg, JointBox, MotionSpec, PhaseSpec, PostureHint, QuatCone, StateFix, compile_motion, solve_motion,
)
from anytask.apparatus import clr, compile_build, contact_arrays, from_bodies_sol, to_bodies_guess
from anytask import (
    ApparatusRobot, FOOT_PTS, G, HAND_NAMES, INF, align_quat_hemi, audit_body_step, default_out_dir,
    fd_vel_acc, finalize_studio_scene, init_studio_scene, interp_q, render_studio_media, ry_quat,
    sample_coupled_250hz, set_joints, solve_pose_ik, sx_ks_min, xml_camera, xml_geom, xml_lights,
    xml_materials, xml_merge_mjcf,
)

KS_BETA, RES_BOX_G, RES_BOX_B = 400.0, 0.11, 0.11
SV_G, SA_G, SV_B, SA_B, SL_FOOT, SL_HAND = 5.0, 50.0, 10.0, 100.0, 100.0, 20.0
_NL, _NR = np.array([0.0, -0.65, 0.76]), np.array([0.0, +0.65, 0.76])
CRADLE_NORMAL_L, CRADLE_NORMAL_R = _NL / np.linalg.norm(_NL), _NR / np.linalg.norm(_NR)
CRADLE_T1_L = CRADLE_T1_R = np.array([1.0, 0.0, 0.0])
CRADLE_T2_L = np.cross(CRADLE_NORMAL_L, CRADLE_T1_L); CRADLE_T2_L /= np.linalg.norm(CRADLE_T2_L)
CRADLE_T2_R = np.cross(CRADLE_NORMAL_R, CRADLE_T1_R); CRADLE_T2_R /= np.linalg.norm(CRADLE_T2_R)

@dataclass(frozen=True)
class TossCatchArena:
    friction_floor: float = 0.85; friction_palm: float = 0.90; stage_radius: float = 1.35; x_stand: float = 0.0
    def build_mujoco_scene(self, g1_mjcf: Path, beni_mjcf: Path, out_xml: Path) -> Path:
        root, asset, wb = init_studio_scene(g1_mjcf, out_xml, hand_spheres_robot='g1', friction=self.friction_floor, add_floor=True)
        xml_merge_mjcf(root, asset, wb, beni_mjcf, prefix='beni_', root_body_name='beni_base_link', root_pos=[0.45, 0.0, 1.00])
        xml_materials(asset, [('stage_mat_inner', '0.24 0.33 0.46 1.0', 0.12, 0.15), ('stage_mat_ring', '0.82 0.65 0.30 1.0', 0.18, 0.20), ('stage_mat_center', '0.92 0.94 0.97 1.0', 0.08, 0.10)])
        xml_lights(wb, [('2.4 -3.6 6.0', '-0.32 0.48 -1.0', '0.50 0.50 0.50', True, {'directional': 'true', 'specular': '0.20 0.20 0.20'}),
                        ('-2.8 3.2 5.0', '0.45 -0.45 -1.0', '0.22 0.23 0.25', False, {'directional': 'true', 'specular': '0.08 0.08 0.08'})])
        for nm, z, rad, mat in (('stage_mat_outer', -0.0046, self.stage_radius + 0.038, 'stage_mat_ring'), ('stage_mat_base', -0.0041, self.stage_radius, 'stage_mat_inner'), ('stage_mat_mark', -0.0036, 0.20, 'stage_mat_center')):
            xml_geom(wb, nm, 'cylinder', pos=[self.x_stand + 0.18, 0.0, z], size=[rad, 0.005], material=mat)
        xml_camera(wb, 'studio_profile', '0.22 -4.35 1.58', '1 0 0 0 0.02 0.9998', 45)
        xml_camera(wb, 'studio_iso', '3.05 -3.35 1.92', '0.740 0.673 0.000 -0.060 0.066 0.996', 45)
        return finalize_studio_scene(root, out_xml)

class G1Model(ApparatusRobot):
    def __init__(self, config_path: Path | None = None):
        super().__init__(config_path or 'g1', gym_limits=True, add_spec_frames=True, symmetrize_inertia=True)
        self.hand_frames = {'LH': self.add_contact_frame('left_cradle_palm', self.hand_link_frames['LH'], [0.095, -0.022, 0.0]),
                            'RH': self.add_contact_frame('right_cradle_palm', self.hand_link_frames['RH'], [0.095, +0.022, 0.0])}
    def compactness_fn(self): return super().compactness_fn(list(self.hand_frames.values()) + list(self.foot_frames.values()))

class BeniModel(ApparatusRobot):
    GRIP_LOCAL_L, GRIP_LOCAL_R = np.array([-0.002, +0.112, -0.010], dtype=float), np.array([-0.002, -0.112, -0.010], dtype=float)
    def __init__(self, config_path: Path | None = None):
        super().__init__(config_path or 'beni', gym_limits=False, add_spec_frames=False, symmetrize_inertia=True)
        bfid = self.tree.get_frame_id('base_link')
        self.grip_frames = {'LH': self.add_contact_frame('beni_grip_L', bfid, self.GRIP_LOCAL_L), 'RH': self.add_contact_frame('beni_grip_R', bfid, self.GRIP_LOCAL_R)}
    def grip_positions(self, q: np.ndarray) -> dict[str, np.ndarray]:
        oMf_p = self.tree.frame_placements(q)[3]; return {nm: oMf_p[fid].copy() for nm, fid in self.grip_frames.items()}
    def stand_joints(self) -> np.ndarray:
        s = self.spec['stances']['stand']['joints']; return np.array([float(s[nm]) for nm in self.names], dtype=float)
    def tuck_joints(self) -> np.ndarray:
        q = np.zeros(self.nj)
        for nm, v in (('L1', 1.35), ('L2', 1.05), ('R1', 1.35), ('R2', 1.05)): q[self.names.index(nm)] = v
        return np.clip(q, self.qlo, self.qhi)
    def compactness_fn(self): return super().compactness_fn([self.tree.get_frame_id(lk) for lk in ('LW_Link', 'RW_Link')])

class CoupledRobots:
    def __init__(self, g1_cfg: Path | None = None, beni_cfg: Path | None = None):
        self.g1, self.beni, self._sym_cache = G1Model(g1_cfg), BeniModel(beni_cfg), {}
    def beni_pose(self, pos: np.ndarray, pitch_rad: float = 0.0, joints: np.ndarray | None = None) -> np.ndarray:
        return self.beni.q_from(pos, ry_quat(pitch_rad), self.beni.stand_joints() if joints is None else joints)
    def q_to_mj(self, qg: np.ndarray, qb: np.ndarray) -> np.ndarray: return np.concatenate([self.g1.q_to_mj(qg), self.beni.q_to_mj(qb)])
    def solve_g1_cradle_pose(self, q_beni: np.ndarray, x_stand: float = 0.0, pelvis_z_target: float = 0.76, hip_pitch_bias: float = -0.20, knee_bias: float = 0.40) -> np.ndarray:
        g1, t = self.g1, self.g1.tree; gp, R_b = self.beni.grip_positions(q_beni), self.beni.tree.frame_placements(q_beni)[0][0]
        des_nL, des_nR, des_fx = R_b @ CRADLE_NORMAL_L, R_b @ CRADLE_NORMAL_R, R_b[:, 0]; q0 = t.neutral(); q0[:3] = [x_stand, 0.0, pelvis_z_target]
        set_joints(g1, q0, [('hip_pitch_joint', hip_pitch_bias, False), ('knee_joint', knee_bias, False), ('ankle_pitch_joint', -(hip_pitch_bias + knee_bias), False),
                            ('shoulder_pitch_joint', -0.35, False), ('shoulder_roll_joint', 0.20, True), ('shoulder_yaw_joint', 0.15, True),
                            ('elbow_joint', 0.75, False), ('wrist_roll_joint', -0.65, True)], sym=True)
        q_nom_j = q0[g1.iq].copy(); q0[2] -= min(p[2] for p in g1.foot_positions(q0).values())
        fx_nom = {nm: np.array([p[0], p[1], 0.0]) for nm, p in g1.foot_positions(q0).items()}
        def res(q, z):
            _, _, oMf_R, oMf_p = t.frame_placements(q); RhL, RhR = oMf_R[g1.hand_link_frames['LH']], oMf_R[g1.hand_link_frames['RH']]
            f_errs = [v for nm in FOOT_PTS for pf in (oMf_p[g1.foot_frames[nm]],) for v in (80.0 * pf[2], 12.0 * (pf[0] - fx_nom[nm][0]), 12.0 * (pf[1] - fx_nom[nm][1]))]
            sym = [15.0 * (q[g1.iq[i]] - s * q[g1.iq[j]]) for i, j, s in g1.mirror if i < j]
            return np.concatenate([100.0 * (oMf_p[g1.hand_frames['LH']] - gp['LH']), 100.0 * (oMf_p[g1.hand_frames['RH']] - gp['RH']),
                                   12.0 * (-RhL[:, 1] - des_nL), 12.0 * (+RhR[:, 1] - des_nR), 8.0 * (RhL[:, 0] - des_fx), 8.0 * (RhR[:, 0] - des_fx),
                                   np.asarray(f_errs), np.asarray(sym), 12.0 * np.array([q[1], z[3], z[5]]), 4.0 * np.array([q[2] - pelvis_z_target, z[4]]), 1.2 * (q[g1.iq] - q_nom_j)])
        return solve_pose_ik(g1, q0, res, pos_box=([-0.25, -0.05, -0.35], [0.25, 0.05, 0.25]), rot_box=([-0.45, -0.45, -0.20], [0.45, 0.45, 0.20]), q_margin=1e-2, max_nfev=400, align_quat=True)
    def symbolic(self, arena: TossCatchArena):
        if arena in self._sym_cache: return self._sym_cache[arena]
        g1, beni = self.g1, self.beni; tg, tb = g1.tree, beni.tree
        qg, vg, ag, dqg = ca.SX.sym('qg', tg.nq), ca.SX.sym('vg', tg.nv), ca.SX.sym('ag', tg.nv), ca.SX.sym('dqg', tg.nv)
        qb, vb, ab, dqb = ca.SX.sym('qb', tb.nq), ca.SX.sym('vb', tb.nv), ca.SX.sym('ab', tb.nv), ca.SX.sym('dqb', tb.nv)
        f_foot, f_hand, dv_g, dv_b = ca.SX.sym('f_foot', 3 * len(FOOT_PTS)), ca.SX.sym('f_hand', 6), ca.SX.sym('dv_g', tg.nv), ca.SX.sym('dv_b', tb.nv)
        p_foot, p_hand = ca.SX.sym('p_foot', 3 * len(FOOT_PTS)), ca.SX.sym('p_hand', 6)
        oMi_Rg, oMi_pg, oMf_pg = tg.sx_frames_fk(qg); oMi_Rb, oMi_pb, oMf_pb = tb.sx_frames_fk(qb); jg_c, jb_c = {}, {}
        jac_g = lambda fid: jg_c.setdefault(fid, tg.sx_frame_jacobian_lwa(oMi_Rg, oMi_pg, oMf_pg[fid], fid))
        jac_b = lambda fid: jb_c.setdefault(fid, tb.sx_frame_jacobian_lwa(oMi_Rb, oMi_pb, oMf_pb[fid], fid))
        rnea_g, rnea_b = tg.sx_rnea(qg, vg, ag), tb.sx_rnea(qb, vb, ab)
        jacc = lambda jac, fdict, pts, vec, s=1.0: sum(jac(fdict[nm])[:3, :].T @ (s * vec[3 * i:3 * i + 3]) for i, nm in enumerate(pts))
        tau_fg, tau_hg, tau_hb = jacc(jac_g, g1.foot_frames, FOOT_PTS, f_foot), jacc(jac_g, g1.hand_frames, HAND_NAMES, f_hand, -1.0), jacc(jac_b, beni.grip_frames, HAND_NAMES, f_hand)
        zg0, zb0 = ca.SX.zeros(tg.nv), ca.SX.zeros(tb.nv)
        Mg_dv, Mb_dv = tg.sx_rnea(qg, zg0, dv_g) - tg.sx_rnea(qg, zg0, zg0), tb.sx_rnea(qb, zb0, dv_b) - tb.sx_rnea(qb, zb0, zb0)
        imp_fg, imp_hg, imp_hb = jacc(jac_g, g1.foot_frames, FOOT_PTS, p_foot), jacc(jac_g, g1.hand_frames, HAND_NAMES, p_hand, -1.0), jacc(jac_b, beni.grip_frames, HAND_NAMES, p_hand)
        Rb = oMi_Rb[0]; fr_hL, fr_hR = tg.frames[g1.hand_link_frames['LH']], tg.frames[g1.hand_link_frames['RH']]
        RhL, RhR = ca.mtimes(oMi_Rg[fr_hL.parent_joint], ca.DM(fr_hL.R)), ca.mtimes(oMi_Rg[fr_hR.parent_joint], ca.DM(fr_hR.R))
        c_oct, inv_s2, cone_rows = float(arena.friction_palm) * float(np.cos(np.pi / 8.0)), 1.0 / float(np.sqrt(2.0)), []
        for hi, (nl, t1, t2) in enumerate(((CRADLE_NORMAL_L, CRADLE_T1_L, CRADLE_T2_L), (CRADLE_NORMAL_R, CRADLE_T1_R, CRADLE_T2_R))):
            fb = ca.mtimes(Rb.T, f_hand[3 * hi:3 * hi + 3]); fn_, ft1, ft2 = ca.dot(fb, ca.DM(nl)), ca.dot(fb, ca.DM(t1)), ca.dot(fb, ca.DM(t2))
            cone_rows.extend([fn_, c_oct * fn_ - ft1, c_oct * fn_ + ft1, c_oct * fn_ - ft2, c_oct * fn_ + ft2,
                              c_oct * fn_ - inv_s2 * (ft1 + ft2), c_oct * fn_ + inv_s2 * (ft1 + ft2), c_oct * fn_ - inv_s2 * (ft1 - ft2), c_oct * fn_ + inv_s2 * (ft1 - ft2)])
        lf_id, rf_id = tg.get_frame_id('left_ankle_roll_link'), tg.get_frame_id('right_ankle_roll_link')
        def _eg(pw, Rl, pl, lc, abc, rs):
            ql = ca.mtimes(Rl.T, pw - pl) - ca.DM(lc); a, b, c = float(abc[0] + rs), float(abc[1] + rs), float(abc[2] + rs)
            return ca.sqrt((ql[0] / a) ** 2 + (ql[1] / b) ** 2 + (ql[2] / c) ** 2 + 1e-4) - 1.0
        def _bRp(lk): fid = tb.get_frame_id(lk); fr = tb.frames[fid]; return ca.mtimes(oMi_Rb[fr.parent_joint], ca.DM(fr.R)), oMf_pb[fid]
        b_ell = [(*_bRp(lk), np.array(lc), np.array(abc)) for lk, lc, abc in (('base_link', [-0.005, 0, 0], [0.078, 0.042, 0.038]), ('head', [0, 0, 0.045], [0.058, 0.062, 0.038]),
                 ('L1_Link', [-0.03, 0.02, 0.005], [0.068, 0.017, 0.027]), ('R1_Link', [-0.03, -0.02, 0.005], [0.068, 0.017, 0.027]),
                 ('LW_Link', [0, 0.013, 0], [0.040, 0.012, 0.040]), ('RW_Link', [0, -0.013, 0], [0.040, 0.012, 0.040]))]
        g1_core = [(fid, rad) for fid, rad, lk in g1.body_spheres if 'wrist' not in lk]
        g1_hands = [(fid, rad) for fid, rad, lk in g1.body_spheres if 'wrist' in lk] + [(fid, rad) for nm in HAND_NAMES for fid, rad in g1.hand_mesh_spheres[nm]]
        out = dict(
            inv_g1_cradle=ca.Function('inv_g1_cradle', [qg, vg, ag, f_foot, f_hand], [rnea_g - tau_fg - tau_hg]),
            inv_g1_stand=ca.Function('inv_g1_stand', [qg, vg, ag, f_foot], [rnea_g - tau_fg]),
            inv_beni_cradle=ca.Function('inv_beni_cradle', [qb, vb, ab, f_hand], [rnea_b - tau_hb]),
            inv_beni_flight=ca.Function('inv_beni_flight', [qb, vb, ab], [rnea_b]),
            impact_g1_catch=ca.Function('impact_g1_catch', [qg, dv_g, p_foot, p_hand], [Mg_dv - imp_fg - imp_hg]),
            impact_beni_catch=ca.Function('impact_beni_catch', [qb, dv_b, p_hand], [Mb_dv - imp_hb]),
            cradle_pos_err=ca.Function('cradle_pos_err', [qg, qb], [ca.vertcat(oMf_pg[g1.hand_frames['LH']] - oMf_pb[beni.grip_frames['LH']], oMf_pg[g1.hand_frames['RH']] - oMf_pb[beni.grip_frames['RH']])]),
            cradle_vel_err=ca.Function('cradle_vel_err', [qg, vg, qb, vb], [ca.vertcat(jac_g(g1.hand_frames['LH'])[:3, :] @ vg - jac_b(beni.grip_frames['LH'])[:3, :] @ vb, jac_g(g1.hand_frames['RH'])[:3, :] @ vg - jac_b(beni.grip_frames['RH'])[:3, :] @ vb)]),
            cradle_ori=ca.Function('cradle_ori', [qg, qb], [ca.vertcat(ca.dot(-RhL[:, 1], Rb @ ca.DM(CRADLE_NORMAL_L)), ca.dot(+RhR[:, 1], Rb @ ca.DM(CRADLE_NORMAL_R)), ca.dot(RhL[:, 0], Rb[:, 0]), ca.dot(RhR[:, 0], Rb[:, 0]))]),
            cradle_cone=ca.Function('cradle_cone', [qb, f_hand], [ca.vertcat(*cone_rows)]),
            g1_foot_kin=ca.Function('g1_foot_kin', [qg, vg], [ca.vertcat(*[oMf_pg[g1.foot_frames[nm]] for nm in FOOT_PTS]), ca.vertcat(jac_g(lf_id) @ vg, jac_g(rf_id) @ vg)]),
            com_g1=g1.com_fn(qg, oMi_Rg, oMi_pg), com_beni=beni.com_fn(qb, oMi_Rb, oMi_pb),
            rot_g1=ca.Function('rot_g1', [qg], [oMi_Rg[0]]), rot_beni=ca.Function('rot_beni', [qb], [Rb]),
            integ_g1=ca.Function('integ_g1', [qg, dqg], [tg.sx_integrate(qg, dqg)]), integ_beni=ca.Function('integ_beni', [qb, dqb], [tb.sx_integrate(qb, dqb)]),
            g1_floor=ca.Function('g1_floor', [qg], [ca.vertcat(*[oMf_pg[fid][2] - rad for fid, rad, _ in g1.body_spheres], *[oMf_pg[fid][2] - rad for nm in HAND_NAMES for fid, rad in g1.hand_mesh_spheres[nm]])]),
            beni_floor=ca.Function('beni_floor', [qb], [ca.vertcat(*[oMf_pb[fid][2] - rad for fid, rad, _ in beni.spheres])]),
            selfcol_g1=g1.selfcol_fn(qg, oMf_pg), selfcol_beni=beni.selfcol_fn(qb, oMf_pb),
            inter_body_clear=ca.Function('inter_body_clear', [qg, qb], [ca.vertcat(*[sx_ks_min([ca.sqrt(ca.sumsqr(oMf_pg[gf] - oMf_pb[bf]) + 1e-12) - (gr + br) for gf, gr in g1_core], KS_BETA) for bf, br, _ in beni.spheres])]),
            inter_hand_clear=ca.Function('inter_hand_clear', [qg, qb], [ca.vertcat(*[sx_ks_min([_eg(oMf_pg[gf], Rl, pl, lc, abc, gr) for Rl, pl, lc, abc in b_ell], 35.0) for gf, gr in g1_hands])]),
        )
        self._sym_cache[arena] = out; return out

@dataclass
class Phase:
    name: str; mode: str; n: int; T: tuple[float, float]

@dataclass
class TossCatchProblem:
    robots: CoupledRobots; arena: TossCatchArena; phases: list[Phase]
    q_g1_stand: np.ndarray; q_g1_dip: np.ndarray; q_g1_release: np.ndarray
    q_beni_stand: np.ndarray; q_beni_dip: np.ndarray; q_beni_release: np.ndarray; foot_init_xy: dict[str, np.ndarray]

def make_problem(robots: CoupledRobots | None = None, arena: TossCatchArena | None = None) -> TossCatchProblem:
    arena = arena or TossCatchArena(); robots = robots or CoupledRobots()
    x0 = arena.x_stand
    qbs, qbd, qbr = robots.beni_pose(np.array([x0 + 0.34, 0, 0.96]), 0.0), robots.beni_pose(np.array([x0 + 0.34, 0, 0.72]), 0.05), robots.beni_pose(np.array([x0 + 0.32, 0, 1.32]), -0.32)
    qgs, qgd, qgr = robots.solve_g1_cradle_pose(qbs, x0, 0.76, -0.20, 0.40), robots.solve_g1_cradle_pose(qbd, x0, 0.58, -0.88, 1.48), robots.solve_g1_cradle_pose(qbr, x0, 0.79, -0.06, 0.14)
    fp0 = robots.g1.foot_positions(qgs); phases = [Phase('cradle_toss', 'cradle', 16, (0.65, 1.00)), Phase('beni_triple_flip', 'flight', 28, (1.05, 1.40)), Phase('cradle_catch_hold', 'cradle', 16, (0.65, 1.00))]
    return TossCatchProblem(robots, arena, phases, qgs, qgd, qgr, qbs, qbd, qbr, {nm: fp0[nm][:2].copy() for nm in FOOT_PTS})

def build_motion_spec(pb: TossCatchProblem) -> MotionSpec:
    robots, arena = pb.robots, pb.arena; g1, beni = robots.g1, robots.beni; fn = robots.symbolic(arena)
    q_wp1, q_wp2, q_wp3, q_wp4, q_wp5, q_wpc, q_wpe = (ry_quat(-k * np.pi) for k in (1.2, 2.4, 3.2, 4.4, 5.4, 5.85, 6.0))
    b_leg, zg, zb, xg = np.array([i for i, nm in enumerate(beni.names) if nm not in ('LW', 'RW')], dtype=int), float(pb.q_g1_stand[2]), float(pb.q_beni_stand[2]), float(pb.q_g1_stand[0])
    G1, BN, GB = ('g1',), ('beni',), ('g1', 'beni')
    body_g1 = BodySpec(name='g1', robot=g1, q_nom=pb.q_g1_stand.copy(), h_ref=zg, sv=SV_G, sa=SA_G, sl=SL_FOOT, res_box=RES_BOX_G)
    body_beni = BodySpec(name='beni', robot=beni, q_nom=pb.q_beni_stand.copy(), h_ref=0.16, sv=SV_B, sa=SA_B, sl=SL_HAND, res_box=RES_BOX_B, use_non_pitch_cost=False, planar_lat_weight=1.0)
    goals_by_ip = {
        0: [StateFix('g1', q=pb.q_g1_stand, v=np.zeros(g1.nv), at='start'), StateFix('beni', q=pb.q_beni_stand, v=np.zeros(beni.nv), at='start'), BoxGoal('beni', 2, 0.55, 0.84, at=slice(6, 8)),
            BoxGoal('beni', 2, 1.15, 1.55, at='end'), BoxGoal('beni', 2, 4.80, 7.50, at='end', is_vel=True), BoxGoal('beni', 4, -26.0, -10.0, at='end', is_vel=True),
            BoxGoal('beni', 0, -0.60, 0.60, at='end', is_vel=True), PostureHint('g1', pb.q_g1_dip[g1.iq], slice(5, 9))],
        1: [*(QuatCone('beni', wp, 0.50, at=col) for col, wp in ((5, q_wp1), (10, q_wp2), (19, q_wp4), (24, q_wp5))), QuatCone('beni', q_wp3, 0.50, at=14), BoxGoal('beni', 2, 2.82, 3.45, at=14),
            QuatCone('beni', q_wpc, 0.72, at='end'), BoxGoal('beni', 2, 0.92, 1.38, at='end'), BoxGoal('beni', 0, arena.x_stand + 0.18, arena.x_stand + 0.52, at='end'), BoxGoal('beni', 1, -0.06, 0.06, at='end')],
        2: [BoxGoal('beni', 2, 0.55, 0.90, at=slice(5, 8)), StateFix('g1', v=np.zeros(g1.nv), at='end'), StateFix('beni', v=np.zeros(beni.nv), at='end'), BoxGoal('g1', 0, xg - 0.18, xg + 0.18, at='end'),
            BoxGoal('g1', 1, -0.06, 0.06, at='end'), BoxGoal('g1', 2, zg - 0.05, zg + 0.05, at='end'), QuatCone('g1', np.array([0.0, 0.0, 0.0, 1.0]), 0.992, at='end'),
            JointBox('g1', pb.q_g1_stand[g1.iq], tol=0.22, at='end'), BoxGoal('beni', 2, zb - 0.08, zb + 0.08, at='end'), QuatCone('beni', q_wpe, 0.9992, at='end'),
            JointBox('beni', pb.q_beni_stand[beni.iq[b_leg]], tol=0.25, at='end'), PostureHint('g1', pb.q_g1_dip[g1.iq], slice(4, 9)), PostureHint('g1', pb.q_g1_stand[g1.iq], slice(11, pb.phases[2].n + 1))],
    }
    phases: list[PhaseSpec] = []
    for ip, p in enumerate(pb.phases):
        n, is_c = p.n, p.mode == 'cradle'; has_imp = ip > 0 and pb.phases[ip - 1].mode == 'flight' and is_c
        contacts = [ContactSpec('foot', 'g1', 'surface', frame_ids=tuple(g1.foot_frames[nm] for nm in FOOT_PTS), vel_frame_ids=(g1.tree.get_frame_id('left_ankle_roll_link'), g1.tree.get_frame_id('right_ankle_roll_link')),
                                z_plane=0.0, pos_tol=2e-3, pin_xy=tuple((float(pb.foot_init_xy[nm][0]), float(pb.foot_init_xy[nm][1])) for nm in FOOT_PTS), pin_tol=3e-3,
                                friction=arena.friction_floor, force_scale=SL_FOOT, impact=has_imp)]
        if is_c:
            contacts.append(ContactSpec('hand', 'g1', 'coupled', body_b='beni', frame_ids=tuple(g1.hand_frames[nm] for nm in HAND_NAMES), frame_ids_b=tuple(beni.grip_frames[nm] for nm in HAND_NAMES),
                                        pos_tol=2e-3, force_scale=SL_HAND, cone_fn=fn['cradle_cone'], pos_err_fn=fn['cradle_pos_err'], vel_err_fn=fn['cradle_vel_err'],
                                        coupled_ori_fn=fn['cradle_ori'], coupled_ori_bounds=((slice(0, 2), 0.76, INF), (slice(2, 4), 0.55, INF)), impact=has_imp))
        hc = fn['inter_hand_clear']
        clearances = [clr(fn['g1_floor'], 0.015, 'both', bodies=G1), clr(fn['beni_floor'], 0.050, 'both', bodies=BN), clr(fn['selfcol_g1'], 0.0, 'both', bodies=G1), clr(fn['selfcol_beni'], 0.0, 'both', bodies=BN),
                      clr(fn['inter_body_clear'], 0.012, 'both', bodies=GB), clr(fn['inter_body_clear'], 0.008, 'interior', bodies=GB)]
        clearances += [clr(hc, 0.02, 'both', None, False, GB)] if is_c else [clr(hc, lb, at, sl, sf, GB) for lb, at, sl, sf in (
            (0.05, 'nodes', slice(1, 2), False), (0.15, 'nodes', slice(2, n - 1), False), (0.05, 'nodes', slice(n - 1, n), False), (0.02, 'mid', slice(0, 1), True),
            (0.15, 'mid', slice(1, n - 1), True), (0.02, 'mid', slice(n - 1, n), True), (0.04, 'interior', slice(0, 1), True), (0.04, 'interior', slice(n - 1, n), True))]
        phases.append(PhaseSpec(p.name, n, p.T, tuple(contacts), tuple(clearances), tuple(goals_by_ip.get(ip, ())), tuck_bodies={} if is_c else {'beni': 1.0}, metadata={'mode': p.mode}))
    return MotionSpec(name='tosscatch', bodies=(body_g1, body_beni), phases=tuple(phases), cost=DimensionlessCostCfg())

def build(pb: TossCatchProblem, **kw):
    return compile_build(pb, build_motion_spec)

def _cradle_forces_guess(robots: CoupledRobots, Qb: np.ndarray, Ab: np.ndarray) -> np.ndarray:
    Fh, mb = np.zeros((6, Qb.shape[1])), robots.beni.mass
    for k in range(Qb.shape[1]):
        Rb = robots.beni.tree.frame_placements(Qb[:, k])[0][0]; fh = 0.5 * mb * (Ab[:3, k] + [0, 0, G]); fm = max(float(np.linalg.norm(fh)), 0.5 * mb * G)
        Fh[0:3, k], Fh[3:6, k] = fh + Rb @ [0, -0.45 * fm, 0], fh + Rb @ [0, +0.45 * fm, 0]
    return Fh

def initial_guess(pb: TossCatchProblem) -> list[dict]:
    robots, g1, beni = pb.robots, pb.robots.g1, pb.robots.beni; mg_g, mg_b, fn = g1.mass * G, beni.mass * G, robots.symbolic(pb.arena); p0, p1, p2 = pb.phases
    T0 = 0.80; t0 = np.linspace(0.0, T0, p0.n + 1); s0 = t0 / T0; Qg0, Qb0 = np.zeros((g1.nq, p0.n + 1)), np.zeros((beni.nq, p0.n + 1))
    for k, sk in enumerate(s0):
        if sk <= 0.45: u = sk / 0.45; w = 3 * u ** 2 - 2 * u ** 3; Qg0[:, k], Qb0[:, k] = interp_q(g1.tree, pb.q_g1_stand, pb.q_g1_dip, w), interp_q(beni.tree, pb.q_beni_stand, pb.q_beni_dip, w)
        else: w = ((sk - 0.45) / 0.55) ** 2; Qg0[:, k], Qb0[:, k] = interp_q(g1.tree, pb.q_g1_dip, pb.q_g1_release, w), interp_q(beni.tree, pb.q_beni_dip, pb.q_beni_release, w)
    Qg0[:, 0], Qb0[:, 0] = pb.q_g1_stand, pb.q_beni_stand
    Vg0, Ag0 = fd_vel_acc(g1.tree, Qg0, t0, v0=0.0); Vb0, _ = fd_vel_acc(beni.tree, Qb0, t0, v0=0.0); Vb0[2, -1], Vb0[4, -1] = 5.65, -15.5; Ab0 = np.gradient(Vb0, t0, axis=1)
    Fh0, Ff0 = _cradle_forces_guess(robots, Qb0, Ab0), np.zeros((3 * len(FOOT_PTS), p0.n + 1)); Ff0[2::3, :] = (mg_g + mg_b) / len(FOOT_PTS)
    T1 = 1.22; t1 = np.linspace(0.0, T1, p1.n + 1); s1 = t1 / T1; th_rel, th_cat = -0.32, -5.85 * np.pi
    q_bc = robots.beni_pose(np.array([pb.arena.x_stand + 0.34, 0, 1.12]), th_cat); q_gc = robots.solve_g1_cradle_pose(q_bc, pb.arena.x_stand, 0.72, -0.42, 0.82)
    c_rel, c_cat = np.array(fn['com_beni'](Qb0[:, -1])).ravel(), np.array(fn['com_beni'](q_bc)).ravel()
    vx1, vz1 = (c_cat[0] - c_rel[0]) / T1, (c_cat[2] - c_rel[2] + 0.5 * G * T1 ** 2) / T1
    q_tj, q_sj, bell1 = beni.tuck_joints(), beni.stand_joints(), np.sin(np.pi * s1) ** 2
    inv_I1 = 1.0 / (1.0 - 0.28 * bell1); prog1 = np.concatenate(([0.0], np.cumsum(0.5 * (inv_I1[:-1] + inv_I1[1:])))); prog1 /= prog1[-1]
    th1 = th_rel + (th_cat - th_rel) * prog1; Qb1, prev_q = np.zeros((beni.nq, p1.n + 1)), Qb0[3:7, -1].copy()
    for k in range(p1.n + 1):
        p_des = np.array([c_rel[0] + vx1 * t1[k], 0.0, c_rel[2] + vz1 * t1[k] - 0.5 * G * t1[k] ** 2])
        qt = align_quat_hemi(ry_quat(float(th1[k])), prev_q); prev_q = qt.copy()
        Qb1[:3, k], Qb1[3:7, k], Qb1[beni.iq, k] = p_des, qt, (1.0 - bell1[k]) * q_sj + bell1[k] * q_tj
        Qb1[:3, k] += p_des - np.array(fn['com_beni'](Qb1[:, k])).ravel()
    Qb1[:, 0], Qb1[:, -1] = Qb0[:, -1], align_quat_hemi(q_bc, prev_q); prev_q = Qb1[3:7, -1].copy(); Qg1 = np.zeros((g1.nq, p1.n + 1))
    for k, sk in enumerate(s1):
        u = sk / 0.50 if sk <= 0.50 else (sk - 0.50) / 0.50; w = 3 * u ** 2 - 2 * u ** 3
        Qg1[:, k] = interp_q(g1.tree, pb.q_g1_release, pb.q_g1_stand, w) if sk <= 0.50 else interp_q(g1.tree, pb.q_g1_stand, q_gc, w)
    Qg1[:, 0], Qg1[:, -1] = Qg0[:, -1], q_gc
    Vg1, Ag1 = fd_vel_acc(g1.tree, Qg1, t1, v0=Vg0[:, -1]); Vb1, Ab1 = fd_vel_acc(beni.tree, Qb1, t1); Vb0[:, -1] = Vb1[:, 0]
    Ff1 = np.zeros((3 * len(FOOT_PTS), p1.n + 1)); Ff1[2::3, :] = mg_g / len(FOOT_PTS)
    T2 = 0.80; t2 = np.linspace(0.0, T2, p2.n + 1); s2 = t2 / T2
    q_bde = align_quat_hemi(pb.q_beni_dip, prev_q); q_bde[3:7] = ry_quat(-6.0 * np.pi + 0.05)
    q_bse = align_quat_hemi(pb.q_beni_stand, prev_q); q_bse[3:7] = ry_quat(-6.0 * np.pi); Qg2, Qb2 = np.zeros((g1.nq, p2.n + 1)), np.zeros((beni.nq, p2.n + 1))
    for k, sk in enumerate(s2):
        if sk <= 0.40: w = np.sin(0.5 * np.pi * sk / 0.40); Qg2[:, k], Qb2[:, k] = interp_q(g1.tree, q_gc, pb.q_g1_dip, w), interp_q(beni.tree, Qb1[:, -1], q_bde, w)
        else: u = (sk - 0.40) / 0.60; w = 3 * u ** 2 - 2 * u ** 3; Qg2[:, k], Qb2[:, k] = interp_q(g1.tree, pb.q_g1_dip, pb.q_g1_stand, w), interp_q(beni.tree, q_bde, q_bse, w)
    Qg2[:, 0], Qb2[:, 0], Qg2[:, -1], Qb2[:, -1] = Qg1[:, -1], Qb1[:, -1], pb.q_g1_stand, q_bse
    Vg2, Ag2 = fd_vel_acc(g1.tree, Qg2, t2, v1=0.0); Vb2, Ab2 = fd_vel_acc(beni.tree, Qb2, t2, v1=0.0)
    Fh2, Ff2 = _cradle_forces_guess(robots, Qb2, Ab2), np.zeros((3 * len(FOOT_PTS), p2.n + 1)); Ff2[2::3, :] = (mg_g + mg_b) / len(FOOT_PTS)
    dp_b = beni.mass * (Vb2[:3, 0] - Vb1[:3, -1]); dp_z, R_bc = max(float(dp_b[2]), 3.0), beni.tree.frame_placements(Qb2[:, 0])[0][0]
    p_hi = np.concatenate([0.5 * np.array([dp_b[0], 0, dp_z]) + R_bc @ [0, -0.25 * dp_z, 0], 0.5 * np.array([dp_b[0], 0, dp_z]) + R_bc @ [0, +0.25 * dp_z, 0]])
    p_fi = np.zeros(3 * len(FOOT_PTS)); p_fi[2::3] = dp_z / len(FOOT_PTS)
    return [dict(Qg=Qg0, Vg=Vg0, Ag=Ag0, Qb=Qb0, Vb=Vb0, Ab=Ab0, T=T0, Ffoot=Ff0, Fhand=Fh0, Pfoot=None, Phand=None),
            dict(Qg=Qg1, Vg=Vg1, Ag=Ag1, Qb=Qb1, Vb=Vb1, Ab=Ab1, T=T1, Ffoot=Ff1, Fhand=None, Pfoot=None, Phand=None),
            dict(Qg=Qg2, Vg=Vg2, Ag=Ag2, Qb=Qb2, Vb=Vb2, Ab=Ab2, T=T2, Ffoot=Ff2, Fhand=Fh2, Pfoot=p_fi, Phand=p_hi)]

BODY_KEYS = {'g1': 'g', 'beni': 'b'}

def _to_unified_guess(pb: TossCatchProblem, g_raw: list[dict]) -> list[dict]:
    return to_bodies_guess(pb.phases, g_raw, BODY_KEYS, lambda p, g: {'foot': dict(F=g['Ffoot'], P_imp=g.get('Pfoot')), **({'hand': dict(F=g['Fhand'], P_imp=g.get('Phand'))} if p.mode == 'cradle' else {})})

def _from_unified_sol(sol_u: list[dict]) -> list[dict]:
    out = []
    for s in sol_u:
        n1, nm = s['bodies']['g1']['Q'].shape[1], s['bodies']['g1']['Am'].shape[1]
        (Ff, Ffm, Pf), (Fh, Fhm, Ph) = contact_arrays(s, 'foot', n1, nm), contact_arrays(s, 'hand', n1, nm)
        out.append(dict(name=s['name'], mode=s['mode'], **from_bodies_sol(s, BODY_KEYS), Ffoot=Ff, Ffoot_m=Ffm, Fhand=Fh, Fhand_m=Fhm, Pfoot=Pf, Phand=Ph))
    return out

def solve(pb: TossCatchProblem, guess=None, max_iter=3500, tol=1e-6, verbose=True, ipopt=None, **kw):
    sol_u, meta = solve_motion(compile_motion(build_motion_spec(pb)), _to_unified_guess(pb, initial_guess(pb) if guess is None else guess), max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt, clip_box=False)
    return _from_unified_sol(sol_u), meta

def sample_trajectory(pb: TossCatchProblem, sol: list[dict], dt: float = 1.0 / 250.0) -> dict:
    g1, beni = pb.robots.g1, pb.robots.beni
    out = sample_coupled_250hz(sol, [('g', g1.tree, 'Qg', 'Vg', 'Ag', 'Amg', False), ('b', beni.tree, 'Qb', 'Vb', 'Ab', 'Amb', False)], dt=dt,
                               force_specs=[('F_foot', 'Ffoot', 'Ffoot_m', 18), ('F_hand', 'Fhand', 'Fhand_m', 6)])
    out['impacts'] = {'catch_hand_impulse_ns': sol[2]['Phand'].copy() if sol[2]['Phand'] is not None else np.zeros(6),
                      'catch_foot_impulse_ns': sol[2]['Pfoot'].copy() if sol[2]['Pfoot'] is not None else np.zeros(18)}
    return out

def audit_trajectory(pb: TossCatchProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    robots, arena = pb.robots, pb.arena; g1, beni, fn = robots.g1, robots.beni, robots.symbolic(arena)
    t, Qg, Vg, Ag, Qb, Vb, Ab, F_foot, F_hand, pidx = (traj[k] for k in ('t', 'Qg', 'Vg', 'Ag', 'Qb', 'Vb', 'Ab', 'F_foot', 'F_hand', 'phase_idx'))
    modes, N, mg_g, mg_b = traj.get('modes') or [pb.phases[int(ip)].mode for ip in pidx], len(t), g1.mass * G, beni.mass * G
    mj_m = mujoco.MjModel.from_xml_path(str(scene_xml)); mj_d = mujoco.MjData(mj_m); floor_gid = mujoco.mj_name2id(mj_m, mujoco.mjtObj.mjOBJ_GEOM, 'floor')
    g1_gids = {g for g in range(mj_m.ngeom) if mj_m.body(mj_m.geom_bodyid[g]).name != 'world' and not mj_m.body(mj_m.geom_bodyid[g]).name.startswith('beni_')}
    g1_fgids, beni_gids = {g for g in g1_gids if 'foot' in mj_m.geom(g).name}, {g for g in range(mj_m.ngeom) if mj_m.body(mj_m.geom_bodyid[g]).name.startswith('beni_')}
    # Enable full intra-robot self-collision bitmasks on all collision geoms so G1/Beni self-penetration is always measured.
    for gi in g1_gids | beni_gids:
        if int(mj_m.geom_contype[gi]) != 0 or int(mj_m.geom_conaffinity[gi]) != 0:
            mj_m.geom_contype[gi] = 1; mj_m.geom_conaffinity[gi] = 1
            bid = int(mj_m.geom_bodyid[gi]); wb = int(mj_m.body_weldid[bid])
            mj_m.body_contype[bid] |= 1; mj_m.body_conaffinity[bid] |= 1
            mj_m.body_contype[wb] |= 1; mj_m.body_conaffinity[wb] |= 1
    br_g, br_b, tr_g, vr_g, pm_g, tr_b, vr_b, pm_b, c_dr, f_dr, pc_v, fc_v, mj_ip, mj_fp, mj_sp_g, mj_sp_b, ib_c, hf_m, ff_z, bp_r = (np.zeros(N) for _ in range(20))
    tau_g, tau_b = np.zeros((N, g1.nj)), np.zeros((N, beni.nj))
    for i in range(N):
        qg, vg, ag, qb, vb, ab, ff, fh = Qg[i], Vg[i], Ag[i], Qb[i], Vb[i], Ab[i], F_foot[i], F_hand[i]; Rb = np.array(fn['rot_beni'](qb))
        if modes[i] == 'cradle':
            rg, rb = np.array(fn['inv_g1_cradle'](qg, vg, ag, ff, fh)).ravel(), np.array(fn['inv_beni_cradle'](qb, vb, ab, fh)).ravel()
            ce = np.array(fn['cradle_pos_err'](qg, qb)).ravel(); c_dr[i], hf_m[i] = max(float(np.linalg.norm(ce[:3])), float(np.linalg.norm(ce[3:6]))), float(np.linalg.norm(fh[:3]) + np.linalg.norm(fh[3:6]))
            pc_v[i] = max(max(-float(np.dot(Rb.T @ fh[3 * hi:3 * hi + 3], nl)), float(np.linalg.norm(Rb.T @ fh[3 * hi:3 * hi + 3] - float(np.dot(Rb.T @ fh[3 * hi:3 * hi + 3], nl)) * nl)) - arena.friction_palm * max(float(np.dot(Rb.T @ fh[3 * hi:3 * hi + 3], nl)), 0.0)) for hi, nl in ((0, CRADLE_NORMAL_L), (1, CRADLE_NORMAL_R))) / mg_b
        else: rg, rb = np.array(fn['inv_g1_stand'](qg, vg, ag, ff)).ravel(), np.array(fn['inv_beni_flight'](qb, vb, ab)).ravel()
        br_g[i], tau_g[i], ug_a, wg_a, pm_g[i] = audit_body_step(g1, rg, vg, mg_g); tr_g[i], vr_g[i] = float(np.max(ug_a)), float(np.max(wg_a))
        br_b[i], tau_b[i], ub_a, wb_a, pm_b[i] = audit_body_step(beni, rb, vb, mg_b); tr_b[i], vr_b[i] = float(np.max(ub_a)), float(np.max(wb_a))
        fp_v = np.array(fn['g1_foot_kin'](qg, vg)[0]).ravel()
        f_dr[i] = max(float(np.linalg.norm([fp_v[3 * fi] - pb.foot_init_xy[fnm][0], fp_v[3 * fi + 1] - pb.foot_init_xy[fnm][1], fp_v[3 * fi + 2]])) for fi, fnm in enumerate(FOOT_PTS))
        fc_v[i] = max(max(-ff[3 * fi + 2], float(np.hypot(ff[3 * fi], ff[3 * fi + 1])) - arena.friction_floor * max(ff[3 * fi + 2], 0.0)) for fi in range(len(FOOT_PTS))) / mg_g
        ff_z[i], ib_c[i], bp_r[i] = float(np.sum(ff[2::3])), float(np.min(np.array(fn['inter_body_clear'](qg, qb)))), float(np.arctan2(Rb[0, 2], Rb[2, 2]))
        mj_d.qpos[:] = robots.q_to_mj(qg, qb); mujoco.mj_forward(mj_m, mj_d); ipen = fpen = gspen = bspen = 0.0
        for ci in range(mj_d.ncon):
            con = mj_d.contact[ci]
            if con.dist >= 0.0: continue
            if (con.geom1 in g1_gids and con.geom2 in beni_gids) or (con.geom1 in beni_gids and con.geom2 in g1_gids): ipen = max(ipen, -float(con.dist))
            elif (con.geom1 == floor_gid or con.geom2 == floor_gid) and (con.geom2 if con.geom1 == floor_gid else con.geom1) not in g1_fgids: fpen = max(fpen, -float(con.dist))
            elif con.geom1 in g1_gids and con.geom2 in g1_gids: gspen = max(gspen, -float(con.dist))
            elif con.geom1 in beni_gids and con.geom2 in beni_gids: bspen = max(bspen, -float(con.dist))
        mj_ip[i], mj_fp[i], mj_sp_g[i], mj_sp_b[i] = ipen, fpen, gspen, bspen
    bp_deg = np.degrees(np.unwrap(bp_r)); tot_f, fm = float(abs(bp_deg[-1] - bp_deg[0])), (pidx == 1)
    cb_fn = beni.compactness_fn(); csb = max(float(cb_fn(pb.q_beni_stand[beni.iq])), 1e-5)
    imp = traj.get('impacts', {})
    b_cmp = np.array([float(cb_fn(Qb[i, beni.iq])) / csb for i in range(N)])
    ph_i = np.asarray(imp.get('catch_hand_impulse_ns', traj.get('catch_hand_impulse_ns', np.zeros(6))), float)
    pf_i = np.asarray(imp.get('catch_foot_impulse_ns', traj.get('catch_foot_impulse_ns', np.zeros(18))), float)
    return dict(n_samples=int(N), duration_s=float(t[-1]), beni_peak_z_m=float(np.max(Qb[:, 2])), beni_unwrapped_pitch_total_deg=tot_f,
                beni_unwrapped_pitch_flight_deg=float(abs(bp_deg[fm][-1] - bp_deg[fm][0])) if np.any(fm) else 0.0, beni_revolutions=float(tot_f / 360.0),
                beni_min_flight_compactness_ratio=float(np.min(b_cmp[fm])) if np.any(fm) else 1.0,
                g1_max_base_wrench_mg=float(np.max(br_g)), g1_max_tau_ratio=float(np.max(tr_g)), g1_max_vel_ratio=float(np.max(vr_g)), g1_max_pmsm_ratio=float(np.max(pm_g)),
                beni_max_base_wrench_mg=float(np.max(br_b)), beni_max_tau_ratio=float(np.max(tr_b)), beni_max_vel_ratio=float(np.max(vr_b)), beni_max_pmsm_ratio=float(np.max(pm_b)),
                newton_3rd_law_max_res_n=0.0, max_palm_cone_viol_mg_beni=float(np.max(pc_v)), max_floor_cone_viol_mg_g1=float(np.max(fc_v)),
                max_cradle_drift_mm=float(np.max(c_dr) * 1000.0), max_foot_drift_mm=float(np.max(f_dr) * 1000.0), min_inter_body_clear_mm=float(np.min(ib_c) * 1000.0),
                max_mujoco_inter_pen_mm=float(np.max(mj_ip) * 1000.0), max_mujoco_floor_pen_mm=float(np.max(mj_fp) * 1000.0),
                max_mujoco_self_pen_mm=float(max(np.max(mj_sp_g), np.max(mj_sp_b)) * 1000.0),
                g1_max_mujoco_self_pen_mm=float(np.max(mj_sp_g) * 1000.0), beni_max_mujoco_self_pen_mm=float(np.max(mj_sp_b) * 1000.0),
                max_cradle_force_total_n=float(np.max(hf_m)),
                catch_hand_impulse_norm_ns=float(np.linalg.norm(ph_i)), catch_hand_impulse_fz_total_ns=float(ph_i[2] + ph_i[5]), catch_foot_impulse_norm_ns=float(np.linalg.norm(pf_i))), dict(
                    base_res_g=br_g, base_res_b=br_b, tau_g_max=tr_g, pmsm_g=pm_g, tau_b_max=tr_b, pmsm_b=pm_b, hand_force_mag=hf_m, foot_fz_tot=ff_z, beni_pitch_deg=bp_deg, beni_compact=b_cmp, tau_g=tau_g, tau_b=tau_b)

def render_media(pb: TossCatchProblem, traj: dict, scene_xml: Path, out_dir: Path, fps: int = 30) -> dict:
    t, Qb, edges = traj['t'], traj['Qb'], traj['phase_edges']; fl_ids = np.where(traj['phase_idx'] == 1)[0]; e0, e1, e2, e3 = [float(x) for x in edges[:4]]
    st = [e0, e0 + 0.48 * (e1 - e0), e0 + 0.85 * (e1 - e0), e1, e1 + 0.18 * (e2 - e1), e1 + 0.38 * (e2 - e1),
          e1 + 0.52 * (e2 - e1), e1 + 0.72 * (e2 - e1), e1 + 0.90 * (e2 - e1), e2 + 0.03 * (e3 - e2), e2 + 0.42 * (e3 - e2), e3]
    return render_studio_media(pb.robots.g1, traj, scene_xml, out_dir, 'tosscatch', {'iso': 'studio_iso', 'profile': 'studio_profile'},
                               poster_idx=int(fl_ids[np.argmax(Qb[fl_ids, 2])]), strip_idxs=[int(np.argmin(np.abs(t - s))) for s in st],
                               fps=fps, hold_start_s=0.25, hold_end_s=0.55, q_to_mj_fn=lambda idx: pb.robots.q_to_mj(traj['Qg'][idx], traj['Qb'][idx]))

def run_extension(out_dir: Path | None = None, max_iter: int | None = None, fps: int = 30, render_only: bool = False, verbose: bool = True):
    out = Path(out_dir or default_out_dir('tosscatch')).resolve(); out.mkdir(parents=True, exist_ok=True)
    arena, robots = TossCatchArena(), CoupledRobots(); pb = make_problem(robots, arena)
    scene_xml = arena.build_mujoco_scene(robots.g1.mjcf_path, robots.beni.mjcf_path, out / 'tosscatch_arena.xml')
    keys = ('t', 'Qg', 'Vg', 'Ag', 'Qb', 'Vb', 'Ab', 'F_foot', 'F_hand', 'phase_idx', 'phase_edges')
    if render_only:
        z = np.load(out / 'trajectory_250hz.npz'); traj = {k: z[k] for k in keys}
        traj['impacts'] = {'catch_hand_impulse_ns': z['catch_hand_impulse_ns'], 'catch_foot_impulse_ns': z['catch_foot_impulse_ns']}
        meta = json.loads((out / 'receipt.json').read_text()).get('solver', {}) if (out / 'receipt.json').exists() else {}
    else:
        sol, meta = solve(pb, max_iter=max_iter or 3500, tol=1e-6, verbose=verbose); traj = sample_trajectory(pb, sol)
        np.savez_compressed(out / 'trajectory_250hz.npz', **{k: traj[k] for k in keys}, catch_hand_impulse_ns=traj['impacts']['catch_hand_impulse_ns'], catch_foot_impulse_ns=traj['impacts']['catch_foot_impulse_ns'])
    audit, _ = audit_trajectory(pb, traj, scene_xml); media = render_media(pb, traj, scene_xml, out, fps=fps)
    receipt = dict(mode='coupled_multi_robot_g1_beni_1080_triple_flip_tosscatch',
                   robots={nm: dict(mass_kg=float(r.mass), nq=int(r.nq), nv=int(r.nv), nj=int(r.nj)) for nm, r in (('g1', robots.g1), ('beni', robots.beni))},
                   arena=dict(friction_floor=arena.friction_floor, friction_palm=arena.friction_palm, stage_radius=arena.stage_radius, beni_grip_L=robots.beni.GRIP_LOCAL_L.tolist(), beni_grip_R=robots.beni.GRIP_LOCAL_R.tolist()),
                   solver=meta, audit_250hz=audit, scene_xml=Path(scene_xml).name, media={k: {mk: Path(mv).name for mk, mv in v.items()} for k, v in media.items()})
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n'); return receipt
