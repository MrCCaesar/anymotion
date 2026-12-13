"""Data-driven 3D interaction robot adapter reading single-source-of-truth specs from assets/<robot>/robot.json."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot
from anyto import Robot, load_robot_spec, set_joints
from anyto.viz import xml_geom

ROOT = Path(__file__).resolve().parents[1]
HAND_NAMES = ('LH', 'RH')
FOOT_PTS = ('LF_ul', 'LF_ur', 'LF_hl', 'RF_ul', 'RF_ur', 'RF_hl')


def config_path(name: str | Path, *, gym_limits: bool = False) -> Path:
    p = Path(name)
    base = p if p.is_file() else ROOT / 'assets' / (p.stem if str(name).endswith('.json') else str(name)) / 'robot.json'
    if gym_limits:
        gym = base.with_name('robot_gym.json')
        if gym.is_file():
            return gym
    return base


class ApparatusRobot(Robot):
    """Robot-agnostic 3D interaction adapter driven purely by assets/<name>/robot.json."""

    def __init__(self, adapter: str | Path, *, extra_limit_overrides: dict | None = None,
                 gym_limits: bool = True, add_spec_frames: bool = True, symmetrize_inertia: bool = False):
        spec = load_robot_spec(config_path(adapter, gym_limits=gym_limits), asset_root=ROOT)
        super().__init__(spec, asset_root=ROOT, extra_limit_overrides=extra_limit_overrides,
                         use_limit_overrides=gym_limits, symmetrize=symmetrize_inertia)
        self.hand_link_frames, self.hand_mesh_spheres, self.foot_frames = {}, {'LH': [], 'RH': []}, {}
        if add_spec_frames:
            t = self.tree
            for nm, hs in spec.get('hand_spheres', {}).items():
                pfid = t.get_frame_id(hs['link']); self.hand_link_frames[nm] = pfid; pj = t.frames[pfid].parent_joint
                self.hand_mesh_spheres[nm] = [(t.add_frame(f'handcol_{nm}_{si}', pj, pfid, np.asarray(c, float)), float(rad)) for si, (c, rad) in enumerate(hs['spheres'])]
            self.foot_frames = {fnm: t.get_frame_id(fname) for fnm, fname in spec.get('foot_frames', {}).items()}
        hand_links = {hs['link'] for hs in spec.get('hand_spheres', {}).values()}
        hand_links |= {self.tree.frames[e.frame].name for e in self.ee if e.name in self.hand_link_frames}
        foot_links = self.foot_link_names
        self.body_spheres, self.foot_spheres, self._sym_cache = [], [], {}
        for (fid, rad, _), link in zip(self.spheres, self.sphere_links):
            if link not in hand_links:
                (self.foot_spheres if link in foot_links else self.body_spheres).append((fid, rad, link))

    def include_hands_in_body(self) -> None:
        for nm, hs in self.spec.get('hand_spheres', {}).items():
            self.body_spheres.extend((fid, rad, hs['link']) for fid, rad in self.hand_mesh_spheres.get(nm, ()))

    def add_standard_foot_spheres(self, radius: float = 0.0105) -> None:
        t = self.tree
        f_specs = (([+0.132, 0.0, -0.025], radius), ([+0.115, +0.022, -0.025], radius), ([+0.115, -0.022, -0.025], radius),
                   ([+0.040, +0.026, -0.025], radius), ([+0.040, -0.026, -0.025], radius), ([-0.050, +0.016, -0.025], radius), ([-0.050, -0.016, -0.025], radius))
        foot_ees = [(e.name, t.frames[e.frame].name, e.frame) for e in self.ee if e.kind in ('foot', 'line', 'point')]
        self.foot_spheres = [(self.add_contact_frame(f'fcol_{ename}_{si}', fid, c), rad, lname)
                             for ename, lname, fid in foot_ees for si, (c, rad) in enumerate(f_specs)]

    def foot_positions(self, q: np.ndarray) -> dict[str, np.ndarray]:
        oMf_p = self.tree.frame_placements(q)[3]
        return {nm: oMf_p[fid].copy() for nm, fid in self.foot_frames.items()}

    def place_foot_on(self, q: np.ndarray, pts, target_xyz) -> np.ndarray:
        out = q.copy(); fp = self.foot_positions(out); ps = np.array([fp[nm] for nm in pts])
        out[:2] += np.asarray(target_xyz[:2], float) - np.mean(ps[:, :2], axis=0); out[2] += float(target_xyz[2] - np.min(ps[:, 2]))
        return out

    def place_soles_on(self, q: np.ndarray, target_xyz: np.ndarray) -> np.ndarray:
        return self.place_foot_on(q, tuple(self.foot_frames), target_xyz)

    def hand_body_spheres(self, exclude_hands=(), exclude_wrist: bool = False) -> list:
        ex = set(exclude_hands)
        return [(f, rad, lk) for f, rad, lk in self.body_spheres if not (exclude_wrist and 'wrist' in lk)] + [
            (f, rad, 'hand') for nm in HAND_NAMES if nm not in ex for f, rad in self.hand_mesh_spheres[nm]]

    def foot_side_spheres(self) -> tuple[list, list]:
        foot_ees = [e for e in self.ee if e.kind in ('foot', 'line', 'point')]
        l_links = {self.tree.frames[e.frame].name for e in foot_ees if e.name.startswith('L')}
        r_links = {self.tree.frames[e.frame].name for e in foot_ees if e.name.startswith('R')}
        return ([(f, rad, lk) for f, rad, lk in self.foot_spheres if lk in l_links],
                [(f, rad, lk) for f, rad, lk in self.foot_spheres if lk in r_links])

    def make_pose(self, target_xyz, dz: float, yaw: float, pitch: float, specs, *, sym: bool = True, extra_specs=()) -> np.ndarray:
        q = self.tree.neutral(); q[:3] = [target_xyz[0], target_xyz[1], target_xyz[2] + dz]
        q[3:7] = (Rot.from_euler('z', yaw) * Rot.from_euler('y', pitch)).as_quat()
        set_joints(self, q, specs, sym=sym, clip_margin=1e-2)
        if extra_specs: set_joints(self, q, extra_specs, clip_margin=1e-2)
        return self.place_soles_on(q, target_xyz)

    def symbolic_base(self):
        import casadi as ca
        t = self.tree; q, v, a, dq = ca.SX.sym('q', t.nq), ca.SX.sym('v', t.nv), ca.SX.sym('a', t.nv), ca.SX.sym('dq', t.nv)
        oMi_R, oMi_p, oMf_p = t.sx_frames_fk(q); jacs: dict[int, ca.SX] = {}
        jac = lambda fid: jacs.setdefault(fid, t.sx_frame_jacobian_lwa(oMi_R, oMi_p, oMf_p[fid], fid))
        rnea = t.sx_rnea(q, v, a)
        base = dict(inv_dyn_flight=ca.Function('inv_dyn_flight', [q, v, a], [rnea]), base_rot=ca.Function('base_rot', [q], [oMi_R[0]]),
                    selfcol=self.selfcol_fn(q, oMf_p), com=self.com_fn(q, oMi_R, oMi_p), integrate=ca.Function('integrate', [q, dq], [t.sx_integrate(q, dq)]))
        return q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, base

    @staticmethod
    def clear_fn(name: str, q, oMf_p, spheres, sdf_fn):
        import casadi as ca
        return ca.Function(name, [q], [ca.vertcat(*[sdf_fn(oMf_p[s[0]], s[1]) for s in spheres])])

    def add_palm_frames(self, prefix: str = 'palm', off_l=(0.091, 0.003, 0.0), off_r=None) -> dict[str, int]:
        off_r = (off_l[0], -off_l[1], off_l[2]) if off_r is None else off_r
        return {'LH': self.add_contact_frame(f'{prefix}_LH', self.hand_link_frames['LH'], off_l),
                'RH': self.add_contact_frame(f'{prefix}_RH', self.hand_link_frames['RH'], off_r)}

    def add_sole_frames(self, prefix: str = 'sole', ul=(0.122, 0.026, -0.035), ur=(0.122, -0.026, -0.035), hl=(-0.050, 0.0, -0.035)) -> dict[str, int]:
        foot_ees = {e.name: e.frame for e in self.ee if e.kind in ('foot', 'line', 'point')}
        self.foot_frames = {f'{p}_{s}': self.add_contact_frame(f'{prefix}_{p}_{s}', foot_ees[enm], off)
                            for p, enm in (('LF', 'L'), ('RF', 'R')) for s, off in (('ul', ul), ('ur', ur), ('hl', hl))}
        return self.foot_frames

    def symbolic_contacts(self, arena, *, inv_dyns=(), impacts=(), kins=(), clears=()):
        import casadi as ca
        from .apparatus.coupling import jac_wrench, kin_fn
        q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, out = self.symbolic_base()
        for name, (fmap, pts) in dict(inv_dyns).items():
            fv = ca.SX.sym(f'f_{name}', 3 * len(pts)); out[name] = ca.Function(name, [q, v, a, fv], [rnea - jac_wrench(jac, fmap, pts, fv)])
        if impacts:
            M, dv = self.tree.sx_crba(q), ca.SX.sym('dv_imp', self.tree.nv)
            for name, (fmap, pts) in dict(impacts).items():
                pv = ca.SX.sym(f'p_{name}', 3 * len(pts)); out[name] = ca.Function(name, [q, dv, pv], [M @ dv - jac_wrench(jac, fmap, pts, pv)])
        for name, (fmap, pts) in dict(kins).items(): out[name] = kin_fn(name, q, v, oMf_p, jac, fmap, pts)
        for name, (spheres, sdf_fn) in dict(clears).items(): out[name] = self.clear_fn(name, q, oMf_p, spheres, sdf_fn)
        return q, v, a, dq, oMi_R, oMi_p, oMf_p, jac, rnea, out


def inject_hand_spheres_xml(root, asset, wb, robot_name: str) -> None:
    cfg_p = config_path(robot_name)
    if not cfg_p.is_file(): return
    spec = load_robot_spec(cfg_p, asset_root=ROOT)
    ee_frames = {e['name']: e['frame'] for e in spec.get('end_effectors', ())}
    names = ('wrist', 'palm0', 'palm1', 'knuck', 'finger')
    for nm, hs in spec.get('hand_spheres', {}).items():
        tag = hs['link'].split('_')[0]
        if (ef := ee_frames.get(nm)):
            for b in wb.findall(f".//body[@name='{ef}']"):
                for g in list(b.findall('geom')): b.remove(g)
        for b in wb.findall(f".//body[@name='{hs['link']}']"):
            for g in list(b.findall('geom')):
                if g.get('class') == 'collision' or (g.get('contype') not in (None, '0')):
                    b.remove(g)
            for idx, (c, rad) in enumerate(hs['spheres']):
                xml_geom(b, f'{tag}_hand_col_{names[idx] if idx < len(names) else f"s{idx}"}', 'sphere', pos=c, size=rad, group=3, collide=True, rgba='0.2 0.2 0.2 0.0')
