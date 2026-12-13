"""L2-W 360-Deg Vertical Loop-the-Loop + Gap Backflip (`python -m anytask halfpipe`)."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from anytask import (
    G, INF, KS_BETA, Robot, SL, audit_single_body_250hz, default_out_dir, fd_vel_acc,
    finalize_studio_scene, init_studio_scene, ry_quat, sx_ks_min, xml_camera, xml_geom, xml_lights, xml_materials,
)
from anytask.apparatus import compile_build, run_single_body_task, solve_unified
from anyto.unified import (
    BodySpec, BoxGoal, ClearanceSpec, ContactSpec, DimensionlessCostCfg, FrameGoal, JointBox,
    MotionSpec, PhaseSpec, QuatCone, RotEntry, StateFix,
)

DEFAULT_OUT_DIR = default_out_dir('halfpipe')
_CMAP = {m: 'track' for m in ('runway', 'entry_loop', 'loop', 'exit_kicker', 'land')}


@dataclass(frozen=True)
class HalfpipeArena:
    R_loop: float = 1.65; y_entry: float = -0.45; y_exit: float = +0.45; track_width: float = 0.80
    runway_x_min: float = -5.00; runway_x_max: float = 0.00; R_kick: float = 2.25; kick_angle_deg: float = 40.0
    deck_x_min: float = 3.80; deck_x_max: float = 8.00; floor_z: float = -0.45; friction: float = 0.85
    eps_entry: float = 0.025; eps_exit: float = 0.045

    @property
    def kick_angle_rad(self) -> float: return float(np.radians(self.kick_angle_deg))
    @property
    def x_lip(self) -> float: return float(self.R_kick * np.sin(self.kick_angle_rad))
    @property
    def half_width(self) -> float: return 0.5 * self.track_width
    def y_center_np(self, theta: float) -> float:
        u = float(np.clip(theta / (2.0 * np.pi), 0.0, 1.0)); return self.y_entry + (self.y_exit - self.y_entry) * (3.0 * u ** 2 - 2.0 * u ** 3)
    def sx_y_center_from_u(self, u: ca.SX) -> ca.SX:
        uc = ca.fmin(1.0, ca.fmax(0.0, u)); return self.y_entry + (self.y_exit - self.y_entry) * (3.0 * uc ** 2 - 2.0 * uc ** 3)

    def sx_surface(self, p: ca.SX, mode: str):
        x, z, R, Rk, b = p[0], p[2], self.R_loop, self.R_kick, ca.DM([0.0, 1.0, 0.0])
        if mode in ('runway', 'land'): return z, ca.DM([0.0, 0.0, 1.0]), ca.DM([1.0, 0.0, 0.0]), b
        if mode == 'entry_loop':
            s_x = ca.sqrt(x ** 2 + self.eps_entry ** 2); xe, dxe = 0.5 * (x + s_x), 0.5 * (1.0 + x / s_x); r = ca.sqrt(xe ** 2 + (z - R) ** 2 + 1e-12)
            gx, gz = -(xe / r) * dxe, (R - z) / r; gn = ca.sqrt(gx ** 2 + gz ** 2 + 1e-12); nx, nz = gx / gn, gz / gn
            return R - r, ca.vertcat(nx, 0.0, nz), ca.vertcat(nz, 0.0, -nx), b
        if mode == 'loop':
            r = ca.sqrt(x ** 2 + (z - R) ** 2 + 1e-12); nx, nz = -x / r, (R - z) / r
            return R - r, ca.vertcat(nx, 0.0, nz), ca.vertcat(nz, 0.0, -nx), b
        if mode == 'exit_kicker':
            rl, rk = ca.sqrt(x ** 2 + (z - R) ** 2 + 1e-12), ca.sqrt(x ** 2 + (z - Rk) ** 2 + 1e-12); gl, gk, den = R - rl, Rk - rk, ca.sqrt(x ** 2 + self.eps_exit ** 2)
            s, ds = 0.5 * (1.0 + x / den), 0.5 * (self.eps_exit ** 2) / (den ** 3)
            gx, gz = (1.0 - s) * (-x / rl) + s * (-x / rk) + ds * (gk - gl), (1.0 - s) * ((R - z) / rl) + s * ((Rk - z) / rk)
            gn = ca.sqrt(gx ** 2 + gz ** 2 + 1e-12); nx, nz = gx / gn, gz / gn
            return (1.0 - s) * gl + s * gk, ca.vertcat(nx, 0.0, nz), ca.vertcat(nz, 0.0, -nx), b
        raise ValueError(mode)

    def sx_y_center(self, p: ca.SX, mode: str) -> ca.SX:
        x, z, R = p[0], p[2], self.R_loop
        if mode == 'runway': return ca.SX(self.y_entry)
        if mode == 'land': return ca.SX(self.y_exit)
        if mode == 'entry_loop': return self.sx_y_center_from_u(ca.atan2(0.5 * (x + ca.sqrt(x ** 2 + self.eps_entry ** 2)), ca.fmax(R - z, 1e-4)) / (2.0 * np.pi))
        if mode == 'loop': return self.sx_y_center_from_u((np.pi - ca.atan2(x, z - R)) / (2.0 * np.pi))
        return self.sx_y_center_from_u((2.0 * np.pi + ca.atan2(0.5 * (x - ca.sqrt(x ** 2 + self.eps_exit ** 2)), ca.fmax(R - z, 1e-4))) / (2.0 * np.pi))

    def exact_surface_np(self, p: np.ndarray, mode: str):
        x, z, R, Rk = float(p[0]), float(p[2]), self.R_loop, self.R_kick
        if mode in ('runway', 'land') or (mode == 'entry_loop' and x <= 0.0 and z < R): return z, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
        rad = Rk if (mode == 'exit_kicker' and x > 0.0) else R; r = float(np.hypot(x, z - rad)); n = np.array([-x / r, 0.0, (rad - z) / r])
        return rad - r, n, np.array([n[2], 0.0, -n[0]])

    def sx_flight_clearance(self, p: ca.SX, radius: float) -> ca.SX:
        x, z, Rk = p[0], p[2], self.R_kick; smax = lambda a, b: 0.5 * (a + b + ca.sqrt((a - b) ** 2 + 0.015 ** 2)) - 0.0075
        clr_k = smax(Rk - ca.sqrt(x ** 2 + (z - Rk) ** 2 + 1e-12), x - (self.x_lip + 0.01)) - float(radius)
        clr_d = smax(z, (self.deck_x_min - 0.01) - x) - float(radius)
        return sx_ks_min([clr_k, clr_d, (z - self.floor_z) - float(radius)], beta=KS_BETA)

    @staticmethod
    def _rot_y_quat_wxyz(theta_rad: float) -> str:
        q = Rot.from_euler('y', theta_rad).as_quat(); return f'{q[3]:.7f} {q[0]:.7f} {q[1]:.7f} {q[2]:.7f}'

    def build_mujoco_scene(self, robot_mjcf: Path, out_xml: Path, n_loop_seg: int = 90, n_kick_seg: int = 24) -> Path:
        root, asset, wb = init_studio_scene(robot_mjcf, out_xml, hand_spheres_robot=None, friction=self.friction, add_floor=False, headlight={'diffuse': '0.32 0.32 0.32', 'ambient': '0.26 0.26 0.26', 'specular': '0.10 0.10 0.10'})
        xml_materials(asset, [('floor_mat', '0.96 0.97 0.98 1.0', 0.04, 0.10), ('track_deck', '0.23 0.27 0.34 1.0', 0.25, 0.35), ('track_stripe', '0.95 0.35 0.14 1.0', 0.20, 0.25),
                              ('track_edge', '0.93 0.95 0.98 1.0', 0.18, 0.20), ('lip_accent', '0.08 0.72 0.66 1.0', 0.35, 0.40), ('pylon_steel', '0.32 0.37 0.44 1.0', 0.55, 0.50), ('arch_rib', '0.18 0.22 0.29 1.0', 0.60, 0.55)])
        xml_lights(wb, [('1.0 -6.5 9.0', '0.08 0.45 -0.89', '0.46 0.46 0.46', True, {'directional': 'true', 'specular': '0.12 0.12 0.12'}),
                        ('7.0 -4.5 7.5', '-0.35 0.35 -0.87', '0.16 0.16 0.16', False, {'directional': 'true', 'specular': '0.04 0.04 0.04'}), ('-4.0 4.5 7.0', '0.35 -0.45 -0.82', '0.14 0.14 0.14', False, {'directional': 'true', 'specular': '0.04 0.04 0.04'})])
        fric = f'{self.friction} 0.005 0.0001'; xml_geom(wb, 'studio_floor', 'plane', pos=[1.5, 0.0, self.floor_z], size=[20, 20, 0.05], material='floor_mat', contact=True, friction=fric)
        tb = ET.SubElement(wb, 'body', {'name': 'halfpipe_track', 'pos': '0 0 0'}); deck_ht, hw = 0.045, self.half_width
        def add_seg(name, p_surf, n_hat, hl, y_w, qstr, accent=None):
            pc, ps = p_surf - deck_ht * n_hat, p_surf + 0.0006 * n_hat
            xml_geom(tb, name, 'box', pos=pc, quat=qstr, size=[hl, y_w, deck_ht], material='track_deck', contact=True, friction=fric)
            xml_geom(tb, f'{name}_stripe', 'box', pos=ps, quat=qstr, size=[hl, 0.032, 0.0006], material=accent or 'track_stripe')
            for sgn, tag in ((-1.0, 'L'), (+1.0, 'R')): xml_geom(tb, f'{name}_edge_{tag}', 'box', pos=ps + [0.0, sgn * (y_w - 0.022), 0.0], quat=qstr, size=[hl, 0.016, 0.0006], material='track_edge')
        def add_pylon(name, x, y, z_top, rad=0.042):
            if z_top - self.floor_z >= 0.05: xml_geom(tb, name, 'cylinder', pos=[x, y, 0.5 * (z_top + self.floor_z)], size=[rad, 0.5 * (z_top - self.floor_z)], material='pylon_steel')
        add_seg('track_runway', np.array([0.5 * (self.runway_x_min + self.runway_x_max), self.y_entry, 0.0]), np.array([0, 0, 1.0]), 0.5 * (self.runway_x_max - self.runway_x_min), hw, '1 0 0 0')
        for pi, px in enumerate(np.linspace(self.runway_x_min + 0.35, -0.35, 5)):
            for sy in (-0.28, +0.28): add_pylon(f'pylon_runway_{pi}_{"p" if sy > 0 else "n"}', px, self.y_entry + sy, -2.0 * deck_ht)
        dth = 2.0 * np.pi / n_loop_seg; hl_l = self.R_loop * np.tan(0.5 * dth) + 0.004
        for i in range(n_loop_seg):
            th = (i + 0.5) * dth; xs, zs, ys = self.R_loop * np.sin(th), self.R_loop * (1.0 - np.cos(th)), self.y_center_np(th)
            nh, qstr = np.array([-np.sin(th), 0.0, np.cos(th)]), self._rot_y_quat_wxyz(-th); add_seg(f'track_loop_{i:02d}', np.array([xs, ys, zs]), nh, hl_l, hw, qstr)
            xml_geom(tb, f'loop_rib_{i:02d}', 'box', pos=np.array([xs, ys + hw + 0.035, zs]) - (deck_ht + 0.045) * nh, quat=qstr, size=[hl_l + 0.008, 0.032, 0.036], material='arch_rib')
        for ci, thc in enumerate([0.35 * np.pi, 0.50 * np.pi, 1.50 * np.pi, 1.65 * np.pi]):
            nh = np.array([-np.sin(thc), 0.0, np.cos(thc)])
            pt = np.array([self.R_loop * np.sin(thc), self.y_center_np(thc) + hw + 0.035, self.R_loop * (1.0 - np.cos(thc))]) - (deck_ht + 0.045) * nh
            add_pylon(f'pylon_loop_back_{ci}', pt[0], pt[1], pt[2], 0.048)
        dphi = self.kick_angle_rad / n_kick_seg; hl_k = self.R_kick * np.tan(0.5 * dphi) + 0.003
        for i in range(n_kick_seg):
            phi = (i + 0.5) * dphi
            add_seg(f'track_kicker_{i:02d}', np.array([self.R_kick * np.sin(phi), self.y_exit, self.R_kick * (1.0 - np.cos(phi))]), np.array([-np.sin(phi), 0.0, np.cos(phi)]), hl_k, hw, self._rot_y_quat_wxyz(-phi), 'lip_accent' if i >= n_kick_seg - 2 else None)
        for pi, pp in enumerate([0.22, 0.48, self.kick_angle_rad - 0.05]):
            for sy in (-0.28, +0.28): add_pylon(f'pylon_kick_{pi}_{"p" if sy > 0 else "n"}', self.R_kick * np.sin(pp), self.y_exit + sy, self.R_kick * (1.0 - np.cos(pp)) - 2.0 * deck_ht)
        add_seg('track_landing_deck', np.array([0.5 * (self.deck_x_min + self.deck_x_max), self.y_exit, 0.0]), np.array([0, 0, 1.0]), 0.5 * (self.deck_x_max - self.deck_x_min), hw, '1 0 0 0')
        xml_geom(tb, 'deck_edge_accent', 'box', pos=[self.deck_x_min + 0.08, self.y_exit, 0.0010], size=[0.08, hw - 0.03, 0.0008], material='lip_accent')
        for pi, px in enumerate(np.linspace(self.deck_x_min + 0.25, self.deck_x_max - 0.35, 5)):
            for sy in (-0.28, +0.28): add_pylon(f'pylon_deck_{pi}_{"p" if sy > 0 else "n"}', px, self.y_exit + sy, -2.0 * deck_ht)
        xml_camera(wb, 'halfpipe_profile', '1.45 -15.40 1.60', '1 0 0 0 0.01623 0.99987', 37); xml_camera(wb, 'halfpipe_iso', '6.30 -13.40 3.55', '0.95251 0.30452 0 -0.04896 0.15313 0.98699', 39)
        return finalize_studio_scene(root, out_xml, ensure_actuators=False)


@dataclass
class Phase: name: str; mode: str; n: int; T: tuple[float, float]
@dataclass
class HalfpipeProblem: robot: Robot; arena: HalfpipeArena; phases: list[Phase]; q_start: np.ndarray; q_nom_j: np.ndarray; x_start: float = -4.35; loop_fn_min_n: float = 18.0


def octagon_friction_cone(fn_s, ft_s, fb_s, mu: float, fn_min_s: float = 0.0):
    c1 = mu * np.cos(np.pi / 8.0); c2 = c1 * np.sqrt(2.0)
    return ca.vertcat(fn_s - fn_min_s, c1 * fn_s - ft_s, c1 * fn_s + ft_s, c1 * fn_s - fb_s, c1 * fn_s + fb_s, c2 * fn_s - (ft_s + fb_s), c2 * fn_s + (ft_s + fb_s), c2 * fn_s - (ft_s - fb_s), c2 * fn_s + (ft_s - fb_s))


def build_symbolic(r: Robot, arena: HalfpipeArena) -> dict:
    t = r.tree; q, v, a, f12 = ca.SX.sym('q', r.nq), ca.SX.sym('v', r.nv), ca.SX.sym('a', r.nv), ca.SX.sym('f12', 12)
    oMi_R, oMi_p, oMf_p = t.sx_frames_fk(q); tau_rnea, jacs = t.sx_rnea(q, v, a), {}
    jac = lambda fid: jacs.setdefault(fid, t.sx_frame_jacobian_lwa(oMi_R, oMi_p, oMf_p[fid], fid))
    base_fn, non_ee, all_sp = r.symbolic(), [(fid, rad) for fid, rad, chk in r.spheres if chk], [(fid, rad) for fid, rad, _ in r.spheres]
    inv_dyn, wheel_kin, force_local, body_clear, wrench_fn, surf_pos_fn, surf_vel_fn, y_clear_fn = ({} for _ in range(8))
    y_hub_lim = arena.half_width - 0.090
    for mode in ('runway', 'entry_loop', 'loop', 'exit_kicker', 'land'):
        wsum, g_e, y_e, vc_l, fn_l, ft_l, fb_l = ca.SX.zeros(r.nv), [], [], [], [], [], []
        for ei, e in enumerate(r.ee):
            ph_ = oMf_p[e.frame]; g_i, n_i, t_i, _ = arena.sx_surface(ph_, mode); d_i, J_i, fi = -e.radius * n_i, jac(e.frame), f12[3 * ei:3 * ei + 3]
            wsum = wsum + J_i.T @ ca.vertcat(fi, ca.cross(d_i, fi)); g_e.append(g_i - e.radius); y_e.append(ph_[1] - arena.sx_y_center(ph_, mode))
            vc_l.append(J_i[:3, :] @ v + ca.cross(J_i[3:, :] @ v, d_i)); fn_l.append(ca.dot(fi, n_i)); ft_l.append(ca.dot(fi, t_i)); fb_l.append(fi[1])
        inv_dyn[mode] = ca.Function(f'inv_{mode}', [q, v, a, f12], [tau_rnea - wsum])
        wheel_kin[mode] = ca.Function(f'wk_{mode}', [q, v], [ca.vertcat(*g_e), ca.vertcat(*y_e), ca.vertcat(*vc_l)])
        force_local[mode] = ca.Function(f'fl_{mode}', [q, f12], [ca.vertcat(*fn_l), ca.vertcat(*ft_l), ca.vertcat(*fb_l)])
        body_clear[mode] = ca.Function(f'bc_{mode}', [q], [sx_ks_min([arena.sx_surface(oMf_p[fid], mode)[0] - rad for fid, rad in non_ee], KS_BETA)])
        wrench_fn[mode] = ca.Function(f'wr_{mode}', [q, f12], [wsum]); surf_pos_fn[mode] = ca.Function(f'sp_{mode}', [q], [ca.vertcat(*g_e)])
        surf_vel_fn[mode] = ca.Function(f'sv_{mode}', [q, v], [ca.vertcat(*vc_l)])
        y_vec = ca.vertcat(*y_e); y_clear_fn[mode] = ca.Function(f'yc_{mode}', [q], [ca.vertcat(y_hub_lim - y_vec, y_hub_lim + y_vec)])
    return dict(inv_dyn=inv_dyn, inv_dyn_flight=ca.Function('inv_flight', [q, v, a], [tau_rnea]), wheel_kin=wheel_kin, force_local=force_local, body_clear=body_clear,
                wrench_fn=wrench_fn, surf_pos_fn=surf_pos_fn, surf_vel_fn=surf_vel_fn, y_clear_fn=y_clear_fn,
                fclr_body=ca.Function('fclr_b', [q], [sx_ks_min([arena.sx_flight_clearance(oMf_p[fid], rad) for fid, rad in non_ee], KS_BETA)]),
                fclr_all=ca.Function('fclr_a', [q], [sx_ks_min([arena.sx_flight_clearance(oMf_p[fid], rad) for fid, rad in all_sp], KS_BETA)]),
                selfcol=base_fn['selfcol'], integrate=base_fn['integrate'], base_rot=ca.Function('base_rot', [q], [oMi_R[0]]), com=r.com_fn(q, oMi_R, oMi_p))


def make_problem() -> HalfpipeProblem:
    r, a = Robot('l2w'), HalfpipeArena(); qs = r.stance_q('Q'); qs[0], qs[1] = -4.35, a.y_entry
    phases = [Phase('runway_accel', 'runway', 14, (0.70, 2.00)), Phase('loop_climb', 'entry_loop', 16, (0.25, 1.00)), Phase('loop_apex_down', 'loop', 22, (0.45, 1.40)),
              Phase('kicker_launch', 'exit_kicker', 18, (0.35, 1.25)), Phase('gap_backflip', 'flight', 20, (0.55, 1.35)), Phase('landing_rollout', 'land', 16, (0.65, 2.20))]
    return HalfpipeProblem(r, a, phases, qs, qs[r.iq].copy(), -4.35, 18.0)


def build_motion_spec(pb: HalfpipeProblem) -> MotionSpec:
    r, arena = pb.robot, pb.arena; fn = build_symbolic(r, arena); whl_fids = tuple(e.frame for e in r.ee)
    q_wps = [ry_quat(-k * np.pi) for k in (0.5, 1.0, 1.5, 2.0, 2.65, 3.05, 3.55, 4.0)]
    def _cone_fn(mode, fn_min):
        q_s, f_s = ca.SX.sym('q', r.nq), ca.SX.sym('f', 12); fn_w, ft_w, fb_w = fn['force_local'][mode](q_s, f_s)
        return ca.Function(f'cone_{mode}', [q_s, f_s], [ca.vertcat(*[octagon_friction_cone(fn_w[wi], ft_w[wi], fb_w[wi], arena.friction, fn_min / SL) for wi in range(4)])])
    fg_all = lambda lo, hi, at, fids=whl_fids: [FrameGoal('l2w', fid, 0, lo, hi, at=at) for fid in fids]
    body = BodySpec('l2w', r, pb.q_start.copy(), h_ref=float(pb.q_start[2]), compact_fn=r.compactness_fn([0, 1, 2, 3]))
    phases = []
    for ip, p in enumerate(pb.phases):
        n, is_fl = p.n, (p.mode == 'flight')
        clearances = [ClearanceSpec(('l2w',), fn['selfcol'], 0.003, 'nodes')] if fn['selfcol'] is not None else []
        if not is_fl:
            fn_min = pb.loop_fn_min_n if p.mode == 'loop' else (4.0 if p.mode == 'entry_loop' else 0.0)
            contacts = (ContactSpec('track', 'l2w', 'surface', frame_ids=whl_fids, pos_tol=2.2e-3, friction=arena.friction, surface_pos_fn=fn['surf_pos_fn'][p.mode],
                                    surface_vel_fn=fn['surf_vel_fn'][p.mode], surface_cone_fn=_cone_fn(p.mode, fn_min), wrench_fn=fn['wrench_fn'][p.mode],
                                    skip_start_fixed=(ip == 0), skip_end_fixed_v=(ip == len(pb.phases) - 1)),)
            clearances += [ClearanceSpec(('l2w',), fn['body_clear'][p.mode], 0.015, 'both'), ClearanceSpec(('l2w',), fn['body_clear'][p.mode], 0.010, 'interior'),
                           ClearanceSpec(('l2w',), fn['y_clear_fn'][p.mode], 0.0, 'nodes', skip_first=(ip != 5))]
        else:
            contacts = ()
            clearances += [ClearanceSpec(('l2w',), fn['fclr_body'], 0.015, 'nodes', slice(0, 1), skip_first=False), ClearanceSpec(('l2w',), fn['fclr_all'], 0.015, 'nodes', slice(1, n), skip_first=False),
                           ClearanceSpec(('l2w',), fn['fclr_body'], 0.015, 'nodes', slice(n, n + 1), skip_first=False), ClearanceSpec(('l2w',), fn['fclr_all'], 0.015, 'mid', slice(0, n - 1)),
                           ClearanceSpec(('l2w',), fn['fclr_body'], 0.015, 'mid', slice(n - 1, n)), ClearanceSpec(('l2w',), fn['fclr_body'], 0.010, 'interior')]
        goals = {
            0: [StateFix('l2w', q=pb.q_start, v=np.zeros(r.nv), at='start'), *fg_all(arena.runway_x_min + 0.05, -0.02, slice(1, n + 1)), BoxGoal('l2w', 0, -0.55, -0.25, at='end'), BoxGoal('l2w', 0, 6.50, 11.50, at='end', is_vel=True)],
            1: [*fg_all(1.25, arena.R_loop + 0.05, 'end'), BoxGoal('l2w', 2, arena.R_loop - 0.30, arena.R_loop + 0.30, at='end'), QuatCone('l2w', q_wps[0], 0.80, at='end'), BoxGoal('l2w', 2, 3.50, 10.50, at='end', is_vel=True)],
            2: [RotEntry('l2w', 2, 2, -INF, -0.75, at=n // 2), QuatCone('l2w', q_wps[1], 0.78, at=n // 2), BoxGoal('l2w', 2, 2.0 * arena.R_loop - 0.55, INF, at=n // 2), BoxGoal('l2w', 0, -0.60, 0.60, at=n // 2),
                BoxGoal('l2w', 0, -10.50, -3.50, at=n // 2, is_vel=True), *fg_all(-arena.R_loop - 0.05, -1.25, 'end'), BoxGoal('l2w', 2, arena.R_loop - 0.30, arena.R_loop + 0.30, at='end'), QuatCone('l2w', q_wps[2], 0.80, at='end'), BoxGoal('l2w', 2, -11.50, -3.50, at='end', is_vel=True)],
            3: [*fg_all(-arena.R_loop - 0.05, arena.x_lip + 0.01, slice(1, n + 1)), BoxGoal('l2w', 0, -0.45, 0.45, at=n // 2), BoxGoal('l2w', 2, 0.15, 0.65, at=n // 2), QuatCone('l2w', q_wps[3], 0.78, at=n // 2),
                *fg_all(arena.x_lip - 0.16, arena.x_lip, 'end', whl_fids[:2]), *fg_all(0.75, arena.x_lip - 0.20, 'end', whl_fids[2:]), BoxGoal('l2w', 0, 2.40, 5.50, at='end', is_vel=True), BoxGoal('l2w', 2, 3.40, 6.50, at='end', is_vel=True), BoxGoal('l2w', 4, -10.50, -3.50, at='end', is_vel=True)],
            4: [QuatCone('l2w', q_wps[4], 0.45, at=5), RotEntry('l2w', 2, 2, -INF, -0.55, at=10), QuatCone('l2w', q_wps[5], 0.55, at=10), BoxGoal('l2w', 2, 1.22, INF, at=10), BoxGoal('l2w', 0, 2.00, 3.65, at=10),
                QuatCone('l2w', q_wps[6], 0.45, at=15), QuatCone('l2w', q_wps[7], 0.92, at='end'), RotEntry('l2w', 2, 2, 0.88, INF, at='end'), BoxGoal('l2w', 0, arena.deck_x_min + 0.30, arena.deck_x_min + 1.80, at='end'), BoxGoal('l2w', 1, arena.y_exit - 0.12, arena.y_exit + 0.12, at='end')],
            5: [*fg_all(arena.deck_x_min + 0.06, arena.deck_x_max - 0.06, 'all'), StateFix('l2w', v=np.zeros(r.nv), at='end'), BoxGoal('l2w', 0, arena.deck_x_min + 1.40, arena.deck_x_max - 0.45, at='end'),
                BoxGoal('l2w', 1, arena.y_exit - 0.08, arena.y_exit + 0.08, at='end'), BoxGoal('l2w', 2, float(pb.q_start[2]) - 0.04, float(pb.q_start[2]) + 0.04, at='end'), QuatCone('l2w', q_wps[7], 0.992, at='end'), JointBox('l2w', pb.q_nom_j, tol=0.15, at='end')],
        }[ip]
        phases.append(PhaseSpec(p.name, n, p.T, contacts, tuple(clearances), tuple(goals), tuck_bodies={'l2w': 1.0} if is_fl else {},
                                sym_scale={'l2w': 0.0 if p.mode in ('entry_loop', 'loop', 'exit_kicker') else 1.0}, metadata={'mode': p.mode}))
    return MotionSpec('halfpipe', (body,), tuple(phases), DimensionlessCostCfg())


def build(pb: HalfpipeProblem): return compile_build(pb, build_motion_spec)


def solve(pb: HalfpipeProblem, guess=None, max_iter: int = 3500, tol: float = 1e-6, verbose: bool = True, ipopt=None):
    return solve_unified(pb, build_motion_spec, initial_guess, 'l2w', _CMAP, guess=guess, max_iter=max_iter, tol=tol, verbose=verbose, ipopt=ipopt)


def initial_guess(pb: HalfpipeProblem) -> list[dict]:
    r, arena = pb.robot, pb.arena; fn, mg, rw = build_symbolic(r, arena), r.mass * G, float(r.ee[0].radius)
    whl_idx, R, Rk = np.flatnonzero(~np.isfinite(r.qlo)), arena.R_loop, arena.R_kick; p0, p1, p2, p3, p4, p5 = pb.phases
    def _on_circ(rad, xc, zc, th, yv, qw, rin=0.015):
        q = pb.q_start.copy(); rb = float(pb.q_start[2]) + rin
        q[0], q[1], q[2], q[3:7], q[r.iq[whl_idx]] = xc + (rad - rb) * np.sin(th), yv, zc - (rad - rb) * np.cos(th), ry_quat(-th), qw; return q
    T0 = 1.05; t0 = np.linspace(0.0, T0, p0.n + 1); dx0, Q0 = -0.35 - pb.x_start, np.zeros((r.nq, p0.n + 1))
    for k, sk in enumerate(t0 / T0):
        q = pb.q_start.copy(); q[0], q[1], q[3:7] = pb.x_start + dx0 * sk ** 2, arena.y_entry, ry_quat(0.0); q[r.iq[whl_idx]] = (q[0] - pb.x_start) / rw; Q0[:, k] = q
    V0, A0 = fd_vel_acc(r.tree, Q0, t0, v0=0.0); F0 = np.tile(np.array([r.mass * (2 * dx0 / T0 ** 2) / 4.0, 0.0, mg / 4.0])[:, None], (4, p0.n + 1)); qw_c = float(Q0[r.iq[whl_idx[0]], -1])
    T1 = 0.44; t1 = np.linspace(0.0, T1, p1.n + 1); a_tot = 0.35 + 0.5 * np.pi * R; Q1, F1 = np.zeros((r.nq, p1.n + 1)), np.zeros((12, p1.n + 1))
    for k, sk in enumerate(t1 / T1):
        arc = (1.08 * sk - 0.08 * sk ** 2) * a_tot; qw = qw_c + arc / rw
        if arc <= 0.35: q = pb.q_start.copy(); q[0], q[1], q[3:7], q[r.iq[whl_idx]], th = -0.35 + arc, arena.y_entry, ry_quat(0.0), qw, 0.0
        else: th = (arc - 0.35) / R; q = _on_circ(R, 0.0, R, th, arena.y_center_np(th), qw)
        Q1[:, k] = q; ve = a_tot * (1.08 - 0.16 * sk) / T1
        F1[:, k] = np.tile((max(r.mass * ve ** 2 / (R - 0.28) + mg * np.cos(th), 80.0) / 4.0) * np.array([-np.sin(th), 0, np.cos(th)]), 4)
    Q1[:, 0] = Q0[:, -1]; V1, A1 = fd_vel_acc(r.tree, Q1, t1, v0=V0[:, -1]); qw_c = float(Q1[r.iq[whl_idx[0]], -1])
    T2 = 0.88; t2 = np.linspace(0.0, T2, p2.n + 1); Q2, F2 = np.zeros((r.nq, p2.n + 1)), np.zeros((12, p2.n + 1))
    for k, sk in enumerate(t2 / T2):
        th = 0.5 * np.pi + np.pi * (sk + 0.04 * np.sin(2 * np.pi * sk) / (2 * np.pi))
        Q2[:, k] = _on_circ(R, 0.0, R, th, arena.y_center_np(th), qw_c + (th - 0.5 * np.pi) * R / rw); ve = (np.pi * R / T2) * (1.0 + 0.04 * np.cos(2 * np.pi * sk))
        F2[:, k] = np.tile((max(r.mass * ve ** 2 / (R - 0.28) + mg * np.cos(th), 120.0) / 4.0) * np.array([-np.sin(th), 0, np.cos(th)]), 4)
    Q2[:, 0] = Q1[:, -1]; V2, A2 = fd_vel_acc(r.tree, Q2, t2, v0=V1[:, -1]); qw_c = float(Q2[r.iq[whl_idx[0]], -1])
    T3 = 0.64; t3 = np.linspace(0.0, T3, p3.n + 1); phi_end, aq4 = arena.kick_angle_rad - 0.12, 0.5 * np.pi * R; a3 = aq4 + phi_end * Rk; Q3, F3 = np.zeros((r.nq, p3.n + 1)), np.zeros((12, p3.n + 1))
    for k, sk in enumerate(t3 / T3):
        arc = (1.15 * sk - 0.15 * sk ** 2) * a3; qw = qw_c + arc / rw
        if arc <= aq4: th = 1.5 * np.pi + arc / R; Q3[:, k], fn_t, ang = _on_circ(R, 0.0, R, th, arena.y_center_np(th), qw), max(r.mass * 6.2 ** 2 / (R - 0.28) + mg * np.cos(th), 120.0), th
        else: ang = (arc - aq4) / Rk; Q3[:, k], fn_t = _on_circ(Rk, 0.0, Rk, 2 * np.pi + ang, arena.y_exit, qw, 0.010), max(r.mass * 5.0 ** 2 / (Rk - 0.28) + mg * np.cos(ang), 100.0)
        F3[:, k] = np.tile((fn_t / 4.0) * np.array([-np.sin(ang), 0, np.cos(ang)]), 4)
    Q3[:, 0] = Q2[:, -1]; V3, A3 = fd_vel_acc(r.tree, Q3, t3, v0=V2[:, -1]); qw_c = float(Q3[r.iq[whl_idx[0]], -1])
    T4 = 0.88; t4 = np.linspace(0.0, T4, p4.n + 1); x_td = arena.deck_x_min + 0.65
    q_td = pb.q_start.copy(); q_td[0], q_td[1], q_td[3:7] = x_td, arena.y_exit, ry_quat(-4 * np.pi)
    c_lo, c_td = np.array(fn['com'](Q3[:, -1])).ravel(), np.array(fn['com'](q_td)).ravel()
    vx4, vz4 = (c_td[0] - c_lo[0]) / T4, (c_td[2] - c_lo[2] + 0.5 * G * T4 ** 2) / T4; q_tuck = pb.q_nom_j.copy()
    for pr in ('FAR', 'FBL', 'RAR', 'RBL'): q_tuck[r.names.index(f'{pr}_HIP_JOINT')], q_tuck[r.names.index(f'{pr}_KNEE_JOINT')] = 1.35, -2.40
    Q4 = np.zeros((r.nq, p4.n + 1))
    for k, (tk, sk) in enumerate(zip(t4, t4 / T4)):
        p_des = np.array([c_lo[0] + vx4 * tk, arena.y_exit, c_lo[2] + vz4 * tk - 0.5 * G * tk ** 2]); q = pb.q_start.copy()
        q[:3], q[3:7] = p_des, ry_quat(-(2 * np.pi + phi_end + (2 * np.pi - phi_end) * sk))
        q[r.iq] = pb.q_nom_j + 0.85 * (np.sin(np.pi * sk) ** 2) * (q_tuck - pb.q_nom_j); q[r.iq[whl_idx]] = qw_c + 45.0 * tk
        q[:3] += p_des - np.array(fn['com'](q)).ravel(); Q4[:, k] = q
    Q4[:, 0] = Q3[:, -1]; Q4[:3, -1], Q4[3:7, -1] = [x_td, arena.y_exit, pb.q_start[2]], ry_quat(-4 * np.pi)
    V4, A4 = fd_vel_acc(r.tree, Q4, t4); V4[:6, 0] = V3[:6, -1]; qw_c = float(Q4[r.iq[whl_idx[0]], -1])
    T5 = 1.25; t5 = np.linspace(0.0, T5, p5.n + 1); dx5 = 0.5 * vx4 * T5; Q5, F5 = np.zeros((r.nq, p5.n + 1)), np.zeros((12, p5.n + 1))
    for k, sk in enumerate(t5 / T5):
        xk = x_td + dx5 * (2 * sk - sk ** 2); q = pb.q_start.copy(); q[0], q[1], q[3:7] = xk, arena.y_exit, ry_quat(-4 * np.pi)
        q[r.iq] = pb.q_nom_j + (0.35 * np.sin(np.pi * sk / 0.55) ** 2 if sk < 0.55 else 0.0) * (q_tuck - pb.q_nom_j)
        q[2] -= r.contact_points_z(q, [0, 1, 2, 3]).min(); q[r.iq[whl_idx]] = qw_c + (xk - x_td) / rw; Q5[:, k] = q
        F5[:, k] = np.tile(np.array([r.mass * (-2 * dx5 / T5 ** 2) / 4.0, 0.0, (mg / 4.0) * (1.0 + 1.2 * np.exp(-((sk - 0.12) / 0.14) ** 2))]), 4)
    Q5[:, 0] = Q4[:, -1]; V5, A5 = fd_vel_acc(r.tree, Q5, t5, v1=0.0); p_imp = np.zeros(12); p_imp[2::3] = max(0.0, -0.25 * r.mass * V4[2, -1] / 4.0)
    return [dict(Q=Q0, V=V0, A=A0, T=T0, F=F0, P_imp=None), dict(Q=Q1, V=V1, A=A1, T=T1, F=F1, P_imp=None), dict(Q=Q2, V=V2, A=A2, T=T2, F=F2, P_imp=None),
            dict(Q=Q3, V=V3, A=A3, T=T3, F=F3, P_imp=None), dict(Q=Q4, V=V4, A=A4, T=T4, F=None, P_imp=None), dict(Q=Q5, V=V5, A=A5, T=T5, F=F5, P_imp=p_imp)]


def audit_trajectory(pb: HalfpipeProblem, traj: dict, scene_xml: Path) -> tuple[dict, dict]:
    r, arena, fn = pb.robot, pb.arena, build_symbolic(pb.robot, pb.arena); mg, rw = r.mass * G, float(r.ee[0].radius)
    def _extra(tr, _ser, s):
        Q, V, F, modes, pidx = (tr[k] for k in ('Q', 'V', 'F', 'modes', 'phase_idx')); N = len(tr['t'])
        spd = np.linalg.norm(V[:, :3], axis=1); r22 = np.array([float(np.array(fn['base_rot'](Q[i]))[2, 2]) for i in range(N)])
        cone_v, tot_fn, w_dr, w_sl, min_wfn = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N), np.full(N, np.nan)
        for i in range(N):
            m = str(modes[i])
            if m == 'flight': continue
            w_sl[i] = float(np.max(np.linalg.norm(np.array(fn['wheel_kin'][m](Q[i], V[i])[2]).ravel().reshape(4, 3), axis=1)))
            oMf_p, fn_w, cv_i, dr_i = r.tree.frame_placements(Q[i])[3], np.zeros(4), 0.0, 0.0
            for wi, e in enumerate(r.ee):
                ge, ne, _ = arena.exact_surface_np(oMf_p[e.frame], m); dr_i = max(dr_i, abs(ge - rw)); fi = F[i, 3 * wi:3 * wi + 3]
                fnv = float(np.dot(fi, ne)); fn_w[wi] = fnv; cv_i = max(cv_i, -fnv, float(np.linalg.norm(fi - fnv * ne)) - arena.friction * fnv)
            w_dr[i], cone_v[i], tot_fn[i], min_wfn[i] = dr_i, cv_i / mg, float(np.sum(fn_w)), float(np.min(fn_w))
        lm, fm = (pidx == 2), (pidx == 4); am = lm & (Q[:, 2] >= 2.0 * arena.R_loop - 0.70) & (r22 < -0.5)
        il, fi = (int(np.where(lm)[0][np.argmax(Q[lm, 2])]) if np.any(lm) else 0), np.where(fm)[0]
        return dict(max_cone_viol_mg=float(np.max(cone_v)), max_wheel_track_drift_mm=float(np.max(w_dr) * 1000.0), max_wheel_slip_m_s=float(np.max(w_sl)),
                    min_body_clear_mm=s['min_env_clear_mm'], max_mujoco_pen_mm=s['max_mujoco_env_pen_mm'], max_loop_z_m=float(Q[il, 2]), apex_speed_m_s=float(spd[il]),
                    min_loop_total_fn_n=float(np.min(tot_fn[lm])) if np.any(lm) else 0.0, min_apex_total_fn_n=float(np.min(tot_fn[am])) if np.any(am) else 0.0,
                    min_apex_wheel_fn_n=float(np.nanmin(min_wfn[am])) if np.any(am) else 0.0, gap_flight_dx_m=float(Q[fi[-1], 0] - Q[fi[0], 0]) if len(fi) else 0.0,
                    backflip_apex_z_m=float(np.max(Q[fm, 2])) if np.any(fm) else 0.0, min_backflip_r22=float(np.min(r22[fm])) if np.any(fm) else 1.0)
    return audit_single_body_250hz(
        r, traj, scene_xml, lambda m: fn['inv_dyn_flight'] if m == 'flight' else fn['inv_dyn'][m],
        force_for_mode=lambda m, tr, idx: None if m == 'flight' else tr['F'][idx],
        env_geom_filter=lambda mm, gi: (nm := mm.geom(gi).name or '') == 'studio_floor' or nm.startswith('track_'),
        env_clear_fn={**fn['body_clear'], 'flight': fn['fclr_body']}, selfcol_fn=fn['selfcol'], extra_summary_fn=_extra,
    )


def run_extension(out_dir: Path | None = None, max_iter: int | None = None, fps: int = 30, render_only: bool = False, verbose: bool = True):
    def _poster(tr):
        t, Q, pidx = tr['t'], tr['Q'], tr['phase_idx']; li, fi = np.where(pidx == 2)[0], np.where(pidx == 4)[0]
        return dict(iso=float(t[int(li[np.argmax(Q[li, 2])])]) if len(li) else float(t[len(t) // 2]), profile=float(t[int(fi[np.argmax(Q[fi, 2])])]) if len(fi) else float(t[len(t) // 2]))
    def _strip(tr):
        e, pt = tr['phase_edges'], _poster(tr)
        return [0.0, 0.72 * e[1], e[1] + 0.70 * (e[2] - e[1]), e[2] + 0.25 * (e[3] - e[2]), pt['iso'], e[2] + 0.85 * (e[3] - e[2]), e[3] + 0.50 * (e[4] - e[3]), e[4], e[4] + 0.35 * (e[5] - e[4]), pt['profile'], e[5] + 0.12 * (e[6] - e[5]), e[6]]
    return run_single_body_task(
        'halfpipe', make_problem(), solve, audit_trajectory, {'F': 12}, lambda c, gi, m, fk: c['F'].__setitem__(gi, fk),
        out_dir=out_dir or DEFAULT_OUT_DIR, max_iter=max_iter, default_max_iter=3500, ipopt_log=False,
        cams={'iso': 'halfpipe_iso', 'profile': 'halfpipe_profile'}, poster_t_fn=_poster, strip_t_fn=_strip,
        save_keys=('t', 'Q', 'V', 'A', 'F', 'modes', 'phase_idx', 'phase_edges'), fps=fps, hold_end_s=0.5, render_only=render_only, verbose=verbose,
    )


if __name__ == '__main__':
    run_extension()
