"""Batched GPU (MuJoCo-Warp) motion-tracking environment on solved AnyTask 3D arena scenes.

* Physics: exact arena MJCF exported by the TO pipeline (robot(s) + terrain / apparatus / free props), stepped
  with ``mujoco_warp`` on ``num_envs`` parallel worlds at ``physics_dt`` and captured into CUDA graphs.
* Actuation: torque-limited PD servos with motor armature (and velocity servos on continuous wheels) with TO
  feed-forward torque and reference velocity folded in, plus per-env friction, mass, PD-gain, and 0-20 ms delay DR.
* Grips: native implicit MuJoCo ``mjEQ_CONNECT`` bilateral grasp constraints (exact Newton-solver reaction on dynamic
  apparatus bodies) and Galilean-invariant tension-only spring-damper tethers.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import torch

from anyto.audit import _body_tree_hops, tree_collision_pairs
from anyto.math import MOTOR_KNEE
from anytask.robots import ROOT

from .reference import Reference

G = 9.81
NATURAL_FREQ = 10.0 * 2.0 * math.pi
DAMPING_RATIO = 2.0


def _match_regex(table: dict, name: str):
    out = None
    for pat, v in table.items():
        if re.fullmatch(pat, name):
            out = v
    return out


def grip_wrap_exclude_pairs(m, grips) -> list[tuple[str, str]]:
    """Return generic (end-effector, dynamic-anchor) body name pairs for wrap-around grips.

    When a finger-less rigid palm proxy grasps a dynamic bar/rung via a bilateral spring-damper latch,
    excluding collision between the gripping link (+ immediate wrist parent) and the gripped dynamic
    body prevents solid-sphere interpenetration from fighting the grip latch.
    """
    if not grips:
        return []
    pairs: set[tuple[str, str]] = set()
    for g in grips:
        if g.get('kind') == 'tether':
            continue
        act = np.asarray(g['active'], bool)
        if not act.any():
            continue
        b = int(g['body'])
        p = int(m.body_parentid[b])
        rb = int(m.body_rootid[b])
        for ab in np.unique(np.asarray(g['anchor_bodies'], int)[act]):
            ab = int(ab)
            if ab <= 0 or int(m.body_jntnum[ab]) <= 0 or int(m.body_rootid[ab]) == rb:
                continue
            ab_nm = m.body(ab).name
            pairs.add((m.body(b).name, ab_nm))
            if p > 0 and int(m.body_rootid[p]) == rb:
                pairs.add((m.body(p).name, ab_nm))
    return sorted(pairs)


def self_col_exclude_pairs(m, min_hops: int = 3) -> list[tuple[str, str]]:
    """Return intra-robot body pairs with 2 <= tree hops < min_hops or permanent rest overlap."""
    kept, _ = tree_collision_pairs(m, min_hops=min_hops, same_tree_only=True)
    kept_set = set(kept)
    act_roots = {int(m.body_rootid[m.jnt_bodyid[int(m.actuator_trnid[a, 0])]]) for a in range(m.nu)}
    col_geoms = [
        g for g in range(m.ngeom)
        if int(m.body_rootid[m.geom_bodyid[g]]) in act_roots and (m.geom_contype[g] or m.geom_conaffinity[g])
    ]
    excl: set[tuple[str, str]] = set()
    for i, g1 in enumerate(col_geoms):
        b1 = int(m.geom_bodyid[g1])
        r1 = int(m.body_rootid[b1])
        for g2 in col_geoms[i + 1:]:
            b2 = int(m.geom_bodyid[g2])
            if b1 == b2 or int(m.body_rootid[b2]) != r1:
                continue
            hops = _body_tree_hops(m.body_parentid, b1, b2)
            if hops < 2:
                continue
            if hops < min_hops or (g1, g2) not in kept_set:
                excl.add(tuple(sorted((m.body(b1).name, m.body(b2).name))))
    return sorted(excl)


def grip_connect_specs(m, grips) -> list[tuple[int, int, str, str, np.ndarray]]:
    """Return (grip_idx, anchor_body_id, body1_name, body2_name, local_b1) for implicit mjEQ_CONNECT grips."""
    if not grips:
        return []
    out: list[tuple[int, int, str, str, np.ndarray]] = []
    for gi, g in enumerate(grips):
        if g.get('kind') == 'tether':
            continue
        act = np.asarray(g['active'], bool)
        if not act.any():
            continue
        b1 = int(g['body'])
        b1_nm = m.body(b1).name
        loc = np.asarray(g['local'], float)
        for ab in np.unique(np.asarray(g.get('anchor_bodies', np.zeros(len(act), int)), int)[act]):
            ab = int(ab)
            b2_nm = m.body(ab).name if ab > 0 else 'world'
            out.append((gi, ab, b1_nm, b2_nm, loc))
    return out


def load_scene_model(scene_xml, grips=None):
    """Load arena MJCF via MjSpec, enabling hold/rung collisions, non-adjacent self-collision, excludes & implicit connect grips."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    for g in spec.geoms:
        nm = (g.name or '').lower()
        if nm.startswith(('hold', 'rung_')) and g.contype == 0 and g.conaffinity == 0:
            g.contype = 1
            g.conaffinity = 1
    m = spec.compile()
    pairs = sorted(set(grip_wrap_exclude_pairs(m, grips)) | set(self_col_exclude_pairs(m)))
    cspecs = grip_connect_specs(m, grips)
    if pairs or cspecs:
        for b1, b2 in pairs:
            spec.add_exclude(bodyname1=b1, bodyname2=b2)
        for gi, ab, b1_nm, b2_nm, loc in cspecs:
            eq = spec.add_equality()
            eq.name = f'grip_{gi}_{ab}'
            eq.type = mujoco.mjtEq.mjEQ_CONNECT
            eq.objtype = mujoco.mjtObj.mjOBJ_BODY
            eq.name1 = b1_nm
            eq.name2 = b2_nm
            eq.active = False
            eq.data[:3] = loc
            eq.solref = np.array([0.004, 1.0])
            eq.solimp = np.array([0.95, 0.99, 0.001, 0.5, 2.0])
        m = spec.compile()
    return m


def enable_hold_collisions(m) -> list[int]:
    """Enable physical collisions on bouldering holds / rungs exported as visual-only primitives."""
    roots = {int(m.body_rootid[m.jnt_bodyid[m.actuator_trnid[a, 0]]]) for a in range(m.nu)}
    out = []
    for g in range(m.ngeom):
        nm = (m.geom(g).name or '').lower()
        if int(m.body_rootid[m.geom_bodyid[g]]) in roots or not nm.startswith(('hold', 'rung_')):
            continue
        if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0:
            m.geom_contype[g], m.geom_conaffinity[g] = 1, 1
            out.append(g)
    return out


def configure_mimic_model(m, task: str, *, kp_scale: float = 1.0) -> dict:
    """Apply motor armature, 10 Hz PD gains, hold collisions, and intra-robot self-collision masks."""
    import mujoco
    from anytask.registry import TASKS
    from anytask.robots import ApparatusRobot

    enable_hold_collisions(m)
    meta = TASKS[task]
    robot_names = {rb for rb, _, _ in meta.actor_specs}
    prefixes = sorted({pref for _, pref, _ in meta.actor_specs if pref}, key=len, reverse=True)
    tau_by_name, wmax_by_name, arm_tables, pd_tables, cont_joints = {}, {}, [], {}, set()
    for nm in sorted(robot_names):
        r = ApparatusRobot(nm, add_spec_frames=False)
        tau_by_name.update(dict(zip(r.names[-r.nj:], r.tau_max)))
        wmax_by_name.update(dict(zip(r.names[-r.nj:], r.w_max)))
        cfg_p = ROOT / f'assets/{nm}/robot.json'
        if cfg_p.is_file():
            cfg = json.loads(cfg_p.read_text())
            if cfg.get('armature'):
                arm_tables.append(cfg['armature'])
            if cfg.get('pd'):
                pd_tables.update(cfg['pd'])
            cont_joints.update(cfg.get('continuous', ()))

    nu = m.nu
    jid = m.actuator_trnid[:, 0].astype(int)
    tau = np.zeros(nu)
    w_max = np.full(nu, np.inf)
    wheel = np.zeros(nu, bool)
    arm = np.zeros(nu)
    kp = np.zeros(nu)
    kd = np.zeros(nu)
    kv = np.zeros(nu)
    for a in range(nu):
        j = int(jid[a])
        jn = m.joint(j).name
        base = next((jn[len(p):] for p in prefixes if jn.startswith(p)), jn)
        if base in tau_by_name:
            tau[a] = float(tau_by_name[base])
        elif m.actuator_forcelimited[a]:
            tau[a] = float(max(abs(m.actuator_forcerange[a]).max(), 1.0))
        else:
            tau[a] = 30.0
        if base in wmax_by_name:
            w_max[a] = float(wmax_by_name[base])
        wheel[a] = (not bool(m.jnt_limited[j])) or (base in cont_joints)
        matched_arm = None
        for tbl in arm_tables:
            v = _match_regex(tbl, base)
            if v is not None:
                matched_arm = float(v)
                break
        arm[a] = matched_arm if matched_arm is not None else (0.0 if wheel[a] else 0.005)
        m.dof_armature[int(m.jnt_dofadr[j])] = arm[a]
        if wheel[a]:
            kp[a], kd[a] = 0.0, 0.0
            kv[a] = float(pd_tables[base]['kd']) if base in pd_tables else max(0.15 * tau[a], 0.05)
        elif arm[a] > 0.0:
            kp[a] = kp_scale * arm[a] * (NATURAL_FREQ ** 2)
            kd[a] = 2.0 * DAMPING_RATIO * arm[a] * NATURAL_FREQ
        else:
            kp[a] = kp_scale * tau[a]
            kd[a] = 0.1 * kp[a]

    geom_masks = {}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        m.geom_contype[g], m.geom_conaffinity[g] = 1, 1
        geom_masks[g] = (1, 1)

    m.actuator_gaintype[:] = int(mujoco.mjtGain.mjGAIN_FIXED)
    m.actuator_biastype[:] = int(mujoco.mjtBias.mjBIAS_AFFINE)
    m.actuator_gainprm[:] = 0.0
    m.actuator_biasprm[:] = 0.0
    m.actuator_gainprm[:, 0] = np.where(wheel, kv, kp)
    m.actuator_biasprm[:, 1] = np.where(wheel, 0.0, -kp)
    m.actuator_biasprm[:, 2] = np.where(wheel, -kv, -kd)
    m.actuator_ctrllimited[:] = 0
    m.actuator_forcelimited[:] = 1
    m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1] = -tau, tau
    m.actuator_dyntype[:] = 0
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return dict(jid=jid, tau=tau, w_max=w_max, wheel=wheel, arm=arm, kp=kp, kd=kd, kv=kv, geom_masks=geom_masks)


def _quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def _rot_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    tr = (Ra.transpose(-1, -2) @ Rb).diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.arccos(torch.clamp(0.5 * (tr - 1.0), -1.0 + 1e-6, 1.0 - 1e-6))


def _expand_wp_fields(wm, nworld: int, fields: tuple[str, ...]):
    """Tile selected MuJoCo-Warp model fields along axis 0 from 1 to nworld for per-env DR."""
    import warp as wp
    if nworld <= 1:
        return
    for name in fields:
        arr = getattr(wm, name, None)
        if arr is None or arr.shape[0] != 1:
            continue
        t = wp.to_torch(arr)
        tiled = t.repeat(nworld, *([1] * (t.dim() - 1))).contiguous()
        setattr(wm, name, wp.from_torch(tiled, dtype=arr.dtype))


class TrackingEnv:
    def __init__(self, ref: Reference, num_envs: int, *, device: str = 'cuda:0', physics_dt: float = 0.005,
                 decimation: int = 4, train: bool = True, seed: int = 0, solver_iters: int = 10, ls_iters: int = 20,
                 kp_scale: float = 1.0, ff_scale: float = 1.0, term_pos: float = 0.5, term_ori: float = 0.9,
                 term_body: float = 0.5, grip_k: float = 8000.0, grip_c: float = 150.0, grip_fmax_mg: float = 2.0,
                 capture_m: float = 0.10, obs_noise: float = 0.01, init_noise: float = 0.05,
                 randomize: bool | None = None, friction_range: tuple[float, float] = (0.70, 1.25),
                 mass_range: tuple[float, float] = (0.90, 1.10), pd_range: tuple[float, float] = (0.85, 1.15),
                 max_delay_ms: float = 20.0, pmsm_clip: bool = True):
        import mujoco
        import mujoco_warp as mjw
        import warp as wp
        self.mujoco, self.mjw, self.wp = mujoco, mjw, wp
        self.ref, self.N, self.dev, self.train = ref, int(num_envs), torch.device(device), train
        self.randomize = train if randomize is None else bool(randomize)
        self.dt, self.decim = physics_dt, int(decimation)
        self.term_pos, self.term_ori, self.term_body = term_pos, term_ori, term_body
        self.grip_k, self.grip_c, self.grip_fmax_mg, self.capture_m = grip_k, grip_c, grip_fmax_mg, capture_m
        self.obs_noise, self.init_noise = float(obs_noise), float(init_noise)
        self.friction_range, self.mass_range, self.pd_range = friction_range, mass_range, pd_range
        self.max_delay = min(self.decim, int(round((max_delay_ms * 1e-3) / physics_dt))) if self.randomize else 0
        self.pmsm_clip, self.motor_knee = bool(pmsm_clip), float(MOTOR_KNEE)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        m = load_scene_model(ref.scene_xml, grips=ref.grips)
        m.opt.timestep = physics_dt
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
        m.opt.iterations, m.opt.ls_iterations = solver_iters, ls_iters
        self.m = m
        self._setup_actuators(kp_scale)
        self.ff_scale = ff_scale
        nconmax, njmax = self._contact_budget()
        wp.init()
        self.stream = torch.cuda.Stream(device=self.dev)
        self.wp_stream = wp.stream_from_torch(self.stream)
        with torch.cuda.stream(self.stream), wp.ScopedDevice(str(self.dev)), wp.ScopedStream(self.wp_stream):
            self.wm = mjw.put_model(m)
            if self.randomize and self.N > 1:
                _expand_wp_fields(self.wm, self.N, ('geom_friction', 'body_mass', 'body_inertia',
                                                    'actuator_gainprm', 'actuator_biasprm'))
            if m.neq > 0 and self.N > 1:
                _expand_wp_fields(self.wm, self.N, ('eq_data',))
            self.wd = mjw.make_data(m, nworld=self.N, nconmax=nconmax, njmax=njmax)
        T = lambda a: wp.to_torch(a)
        self.eq_data = T(self.wm.eq_data) if m.neq > 0 else None
        self.eq_active = T(self.wd.eq_active) if m.neq > 0 else None
        d = self.wd
        self.qpos, self.qvel, self.ctrl = T(d.qpos), T(d.qvel), T(d.ctrl)
        self.xpos, self.xmat, self.xipos, self.xfrc = T(d.xpos), T(d.xmat), T(d.xipos), T(d.xfrc_applied)
        self.qacc_ws = T(d.qacc_warmstart)
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.dev)
        self.Tn = ref.n
        self.r_qpos, self.r_qvel, self.r_tau = f32(ref.qpos), f32(ref.qvel), f32(ref.tau_ff)
        f0_all = torch.arange(self.Tn, device=self.dev)
        f1_all = (f0_all + 1).clamp(max=self.Tn - 1)
        q_ref_all = self.r_qpos[f1_all][:, self.a_qadr]
        qd_ref_all = self.r_qvel[f1_all][:, self.a_vadr]
        tau_all = self.ff_scale * self.r_tau[f0_all]
        base_pos_all = q_ref_all + (tau_all + self.kd * qd_ref_all) / self.kp.clamp(min=1e-6)
        base_vel_all = qd_ref_all + tau_all / self.kv.clamp(min=1e-6)
        self.r_base_ctrl = torch.where(self.wheel.unsqueeze(0), base_vel_all, base_pos_all)
        self.r_body = f32(ref.body_pos)
        self.body_ids = torch.as_tensor(ref.body_ids, device=self.dev, dtype=torch.long)
        self.root_q = [int(a) for a in ref.root_qadr]
        self.root_v = [int(a) for a in ref.root_vadr]
        self.r_rootR = [_quat_to_mat(self.r_qpos[:, a + 3:a + 7]) for a in self.root_q]
        self._setup_dr()
        self._setup_grips()
        N = self.N
        self.f = torch.zeros(N, dtype=torch.long, device=self.dev)
        self.ep_len = torch.zeros(N, dtype=torch.long, device=self.dev)
        self.a_prev = torch.zeros(N, self.nu, device=self.dev)
        self._env_ar = torch.arange(N, device=self.dev)
        self._act_ring = torch.zeros(N, self.max_delay + 1, self.nu, device=self.dev)
        self.n_bins = max(1, int(math.ceil((self.Tn - 1) / 10)))
        self.bin_fail = torch.zeros(self.n_bins, device=self.dev)
        self.n_exam = int(0.25 * N) if (self.train and N >= 16) else 0
        self._capture_graphs()
        self.obs_dim = self._obs().shape[1]

    # ------------------------------------------------------------------ setup
    def _setup_actuators(self, kp_scale: float):
        m = self.m
        info = configure_mimic_model(m, self.ref.task, kp_scale=kp_scale)
        self.nu = m.nu
        jid = info['jid']
        self.a_qadr = torch.as_tensor(m.jnt_qposadr[jid], device=self.dev, dtype=torch.long)
        self.a_vadr = torch.as_tensor(m.jnt_dofadr[jid], device=self.dev, dtype=torch.long)
        lo = np.where(m.jnt_limited[jid], m.jnt_range[jid, 0], -1e6)
        hi = np.where(m.jnt_limited[jid], m.jnt_range[jid, 1], 1e6)
        f32 = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.dev)
        self.q_lo, self.q_hi = f32(lo), f32(hi)
        self.kp, self.kd, self.kv, self.tau_max = f32(info['kp']), f32(info['kd']), f32(info['kv']), f32(info['tau'])
        self.w_max_np, self.tau_np = info['w_max'], info['tau']
        inv_w = np.where(np.isfinite(info['w_max']) & (info['w_max'] > 0.0), 1.0 / np.where(np.isfinite(info['w_max']) & (info['w_max'] > 0.0), info['w_max'], 1.0), 0.0)
        self._inv_wmax = f32(inv_w)
        self.wheel = torch.as_tensor(info['wheel'], device=self.dev)
        w_scale = torch.clamp(0.25 * self.tau_max / self.kv.clamp(min=1e-4), max=12.0)
        p_scale = 0.25 * self.tau_max / self.kp.clamp(min=1e-3)
        self.act_scale = torch.where(self.wheel, w_scale, p_scale)

    def _setup_dr(self):
        """Initialize per-env xi = [friction, mass_scale, pd_scale, delay_substeps] and apply model DR."""
        N, dev = self.N, self.dev
        self.xi_dim = 4
        flo, fhi = self.friction_range
        mlo, mhi = self.mass_range
        plo, phi = self.pd_range
        dhi = float(max(self.max_delay, 1))
        self.xi_center = torch.tensor([(flo + fhi) / 2, (mlo + mhi) / 2, (plo + phi) / 2, self.max_delay / 2.0], device=dev)
        self.xi_scale = torch.tensor([max((fhi - flo) / 2, 1e-6), max((mhi - mlo) / 2, 1e-6),
                                      max((phi - plo) / 2, 1e-6), max(dhi / 2.0, 1.0)], device=dev)
        self.xi = torch.zeros(N, self.xi_dim, device=dev)
        self.delay_substeps = torch.zeros(N, dtype=torch.long, device=dev)
        if not self.randomize:
            self.xi[:, 0], self.xi[:, 1], self.xi[:, 2], self.xi[:, 3] = 1.0, 1.0, 1.0, 0.0
            return
        self.stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(self.stream):
            fr = flo + (fhi - flo) * torch.rand(N, 1, device=dev, generator=self.gen)
            ms = mlo + (mhi - mlo) * torch.rand(N, 1, device=dev, generator=self.gen)
            ps = plo + (phi - plo) * torch.rand(N, 1, device=dev, generator=self.gen)
            self.xi[:, 0:1], self.xi[:, 1:2], self.xi[:, 2:3] = fr, ms, ps
            if self.max_delay > 0:
                self.delay_substeps.copy_(torch.randint(0, self.max_delay + 1, (N,), device=dev, generator=self.gen))
            self.xi[:, 3] = self.delay_substeps.float()
            if N > 1:
                wp = self.wp
                gf = wp.to_torch(self.wm.geom_friction)
                gf[:, :, 0] = gf[:, :, 0] * fr
                bm = wp.to_torch(self.wm.body_mass)
                bi = wp.to_torch(self.wm.body_inertia)
                bm[:, 1:] = bm[:, 1:] * ms
                bi[:, 1:] = bi[:, 1:] * ms.unsqueeze(-1)
                gp = wp.to_torch(self.wm.actuator_gainprm)
                bp = wp.to_torch(self.wm.actuator_biasprm)
                gp[:, :, 0] = gp[:, :, 0] * ps
                bp[:, :, 1:3] = bp[:, :, 1:3] * ps.unsqueeze(-1)
        self.stream.synchronize()

    def normalize_xi(self, xi: torch.Tensor) -> torch.Tensor:
        return (xi - self.xi_center) / self.xi_scale

    def _contact_budget(self) -> tuple[int, int]:
        mj, m = self.mujoco, self.m
        d = mj.MjData(m)
        ncon, nefc = 8, 32
        for k in range(0, self.ref.n, max(1, self.ref.n // 120)):
            d.qpos[:] = self.ref.qpos[k]
            mj.mj_forward(m, d)
            ncon, nefc = max(ncon, d.ncon), max(nefc, d.nefc)
        return int(min(max(3 * ncon + 64, 96), 320)), int(min(max(4 * nefc + 256, 384), 1280))

    def _setup_grips(self):
        g = self.ref.grips
        self.ng = len(g)
        if not self.ng:
            return
        dev = self.dev
        self.g_body = torch.as_tensor([int(x['body']) for x in g], device=dev, dtype=torch.long)
        self.g_local = torch.as_tensor(np.stack([np.asarray(x['local'], float) for x in g]), dtype=torch.float32, device=dev)
        self.g_kind_tether = torch.as_tensor([x['kind'] == 'tether' for x in g], device=dev)
        self.g_active_ref = torch.as_tensor(np.stack([np.asarray(x['active'], bool) for x in g], 1), device=dev)
        anc_b = [np.asarray(x.get('anchor_bodies', np.zeros(self.Tn, int)), int) for x in g]
        self.g_anchor_body_ref = torch.as_tensor(np.stack(anc_b, 1), device=dev, dtype=torch.long)
        tl = [np.asarray(x.get('length', np.zeros(self.Tn)), float) for x in g]
        self.g_len = torch.as_tensor(np.stack(tl, 1), dtype=torch.float32, device=dev)
        aw = [np.asarray(x.get('anchor_world', np.zeros(3)), float) for x in g]
        self.g_anchor_world = torch.as_tensor(np.stack(aw), dtype=torch.float32, device=dev)
        N = self.N
        self.g_on = torch.zeros(N, self.ng, dtype=torch.bool, device=dev)
        self.g_anc_body = torch.zeros(N, self.ng, dtype=torch.long, device=dev)
        self.g_anc_local = torch.zeros(N, self.ng, 3, device=dev)
        self.g_prev = torch.zeros(N, self.ng, 3, device=dev)
        self.g_anc_prev = torch.zeros(N, self.ng, 3, device=dev)
        g_fmax = [float(self.m.body_subtreemass[int(self.m.body_rootid[int(x['body'])])]) * G * self.grip_fmax_mg for x in g]
        self.g_fmax = torch.as_tensor(g_fmax, dtype=torch.float32, device=dev).view(1, self.ng, 1)
        mj = self.mujoco
        d = mj.MjData(self.m)
        rp = np.zeros((self.Tn, self.ng, 3))
        ral = np.zeros((self.Tn, self.ng, 3))
        for k in range(self.Tn):
            d.qpos[:] = self.ref.qpos[k]
            mj.mj_kinematics(self.m, d)
            for i, x in enumerate(g):
                b = int(x['body'])
                p_k = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(x['local'], float)
                rp[k, i] = p_k
                ab = int(anc_b[i][k])
                ral[k, i] = d.xmat[ab].reshape(3, 3).T @ (p_k - d.xpos[ab]) if ab > 0 else p_k
        self.g_ref_pt = torch.as_tensor(rp, dtype=torch.float32, device=dev)
        self.g_ref_anc_local = torch.as_tensor(ral, dtype=torch.float32, device=dev)
        self.grip_force_log = torch.zeros(N, self.ng, device=dev)
        self.has_tether = bool(any(x['kind'] == 'tether' for x in g))
        self._connect_map: list[tuple[int, int, int]] = []
        for gi, ab, _, _, _ in grip_connect_specs(self.m, g):
            eid = int(self.mujoco.mj_name2id(self.m, self.mujoco.mjtObj.mjOBJ_EQUALITY, f'grip_{gi}_{ab}'))
            if eid >= 0:
                self._connect_map.append((gi, ab, eid))
        self.has_connect = bool(self._connect_map)

    def _capture_graphs(self):
        wp, mjw = self.wp, self.mjw
        self.stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(self.stream), wp.ScopedDevice(str(self.dev)), wp.ScopedStream(self.wp_stream):
            self.qpos[:] = self.r_qpos[0]
            self.qvel[:] = self.r_qvel[0]
            mjw.forward(self.wm, self.wd)
            mjw.step(self.wm, self.wd)
            mjw.kinematics(self.wm, self.wd)
            with wp.ScopedCapture() as c1:
                mjw.step(self.wm, self.wd)
            with wp.ScopedCapture() as c2:
                mjw.kinematics(self.wm, self.wd)
            with wp.ScopedCapture() as c3:
                mjw.forward(self.wm, self.wd)
        self.g_step, self.g_kin, self.g_fwd = c1.graph, c2.graph, c3.graph
        self.reset_all()

    # ------------------------------------------------------------------ reset
    def _sample_start(self, idx: torch.Tensor) -> torch.Tensor:
        n = int(idx.shape[0])
        if not self.train:
            return torch.zeros(n, dtype=torch.long, device=self.dev)
        fail = self.bin_fail / self.bin_fail.sum().clamp(min=1e-6)
        f1 = torch.roll(fail, -1); f1[-1] = 0.0
        f2 = torch.roll(fail, -2); f2[-2:] = 0.0
        f3 = torch.roll(fail, -3); f3[-3:] = 0.0
        f4 = torch.roll(fail, -4); f4[-4:] = 0.0
        f6 = torch.roll(fail, -6); f6[-6:] = 0.0
        front = 0.35 * f1 + 0.25 * f2 + 0.15 * f3 + 0.15 * f4 + 0.10 * f6
        front[0] = front[0] + fail[0]
        front = front / front.sum().clamp(min=1e-6)
        p = 0.30 / self.n_bins + 0.70 * torch.where(self.bin_fail.sum() > 0, front, torch.full_like(fail, 1.0 / self.n_bins))
        b = torch.multinomial(p, n, replacement=True, generator=self.gen)
        off = torch.randint(0, 10, (n,), device=self.dev, generator=self.gen)
        fr = torch.clamp(b * 10 + off, 0, self.Tn - 2)
        if self.n_exam > 0:
            fr = torch.where(idx < self.n_exam, torch.zeros_like(fr), fr)
        return fr

    def reset_envs(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        if not bool(mask.any()):
            return
        idx = mask.nonzero(as_tuple=False).squeeze(-1)
        n = int(idx.shape[0])
        fr = self._sample_start(idx) if frames is None else frames
        q = self.r_qpos[fr].clone()
        v = self.r_qvel[fr].clone()
        if self.init_noise > 0:
            ns = torch.where(idx < self.n_exam, 0.25, 1.0).unsqueeze(-1) if self.n_exam > 0 else 1.0
            qj = q[:, self.a_qadr] + ns * self.init_noise * (2 * torch.rand(n, self.nu, device=self.dev, generator=self.gen) - 1)
            q[:, self.a_qadr] = torch.clamp(qj, self.q_lo, self.q_hi)
            v[:, self.a_vadr] += ns * 2 * self.init_noise * (2 * torch.rand(n, self.nu, device=self.dev, generator=self.gen) - 1)
            for a in self.root_v:
                v[:, a:a + 6] += ns * 0.1 * (2 * torch.rand(n, 6, device=self.dev, generator=self.gen) - 1)
        self.qpos[idx] = q
        self.qvel[idx] = v
        self.qacc_ws[idx] = 0.0
        self.xfrc[idx] = 0.0
        self.f[idx] = fr
        self.ep_len[idx] = 0
        self.a_prev[idx] = 0.0
        self._act_ring[idx] = self.r_base_ctrl[fr].unsqueeze(1).expand(-1, self.max_delay + 1, -1)
        if self.randomize and self.max_delay > 0:
            d_new = torch.randint(0, self.max_delay + 1, (n,), device=self.dev, generator=self.gen)
            self.delay_substeps[idx] = d_new
            self.xi[idx, 3] = d_new.float()
        if self.ng:
            self.g_on[idx] = False

    def reset_all(self):
        self.stream.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.stream(self.stream):
            self.reset_envs(torch.ones(self.N, dtype=torch.bool, device=self.dev))
            self.wp.capture_launch(self.g_fwd, stream=self.wp_stream)
            if self.ng:
                self._grip_latch()
                self.grip_force_log.zero_()
            obs = self._obs()
        self.stream.synchronize()
        return obs

    # ------------------------------------------------------------------ grips (Galilean-invariant)
    def _grip_points(self) -> torch.Tensor:
        R = self.xmat[:, self.g_body]
        return self.xpos[:, self.g_body] + (R @ self.g_local.unsqueeze(0).unsqueeze(-1)).squeeze(-1)

    def _anchor_points(self) -> torch.Tensor:
        ar = self._env_ar.unsqueeze(1)
        xb, Rb = self.xpos[ar, self.g_anc_body], self.xmat[ar, self.g_anc_body]
        anc = xb + (Rb @ self.g_anc_local.unsqueeze(-1)).squeeze(-1)
        return torch.where(self.g_kind_tether.view(1, -1, 1), self.g_anchor_world.unsqueeze(0), anc)

    def _grip_targets(self, f: torch.Tensor) -> torch.Tensor:
        """Current world positions of the reference latch points on their (possibly moving) anchor bodies."""
        ab = self.g_anchor_body_ref[f]
        ar = self._env_ar.unsqueeze(1)
        xb, Rb = self.xpos[ar, ab], self.xmat[ar, ab]
        dyn_pt = xb + (Rb @ self.g_ref_anc_local[f].unsqueeze(-1)).squeeze(-1)
        return torch.where((ab > 0).unsqueeze(-1), dyn_pt, self.g_ref_pt[f])

    def _grip_latch(self, f_idx: torch.Tensor | None = None):
        """Latch where reference grips & limb is close to the (moving) anchor; seed prevs for v_rel = 0."""
        f = (self.f if f_idx is None else f_idx).clamp(max=self.Tn - 1)
        act = self.g_active_ref[f]
        p = self._grip_points()
        tgt = self._grip_targets(f)
        near = (p - tgt).norm(dim=-1) < self.capture_m
        new = act & ~self.g_on & (near | self.g_kind_tether.unsqueeze(0))
        if bool(new.any()):
            ab = self.g_anchor_body_ref[f]
            ar = self._env_ar.unsqueeze(1)
            xb, Rb = self.xpos[ar, ab], self.xmat[ar, ab]
            loc = (Rb.transpose(-1, -2) @ (p - xb).unsqueeze(-1)).squeeze(-1)
            self.g_anc_body = torch.where(new, ab, self.g_anc_body)
            self.g_anc_local = torch.where(new.unsqueeze(-1), loc, self.g_anc_local)
        self.g_on = (self.g_on | new) & act
        anc = self._anchor_points()
        init_prev = new | ~self.g_on
        self.g_prev = torch.where(init_prev.unsqueeze(-1), p, self.g_prev)
        self.g_anc_prev = torch.where(init_prev.unsqueeze(-1), anc, self.g_anc_prev)
        if self.has_connect:
            for gi, ab_id, eq_id in self._connect_map:
                on_i = self.g_on[:, gi] & (self.g_anc_body[:, gi] == ab_id)
                self.eq_active[:, eq_id] = on_i
                self.eq_data[:, eq_id, 3:6] = torch.where(on_i.unsqueeze(-1), self.g_anc_local[:, gi], self.eq_data[:, eq_id, 3:6])

    def _grip_forces(self):
        has_conn = getattr(self, 'has_connect', False)
        if not self.ng or (has_conn and not getattr(self, 'has_tether', False)):
            return
        ar = self._env_ar.unsqueeze(1)
        p = self._grip_points()
        anc = self._anchor_points()
        v_rel = ((p - self.g_prev) - (anc - self.g_anc_prev)) / self.dt
        self.g_prev = p
        self.g_anc_prev = anc
        f = self.f.clamp(max=self.Tn - 1)
        dvec = anc - p
        F_spring = self.grip_k * dvec - self.grip_c * v_rel
        dist = dvec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        u = dvec / dist
        stretch = dist.squeeze(-1) - self.g_len[f]
        T_rope = torch.relu(self.grip_k * stretch - self.grip_c * (v_rel * u).sum(-1)).unsqueeze(-1) * u
        F = torch.where(self.g_kind_tether.view(1, -1, 1), T_rope, F_spring)
        mag = F.norm(dim=-1, keepdim=True)
        F = F * torch.clamp(self.g_fmax / mag.clamp(min=1e-6), max=1.0)
        act_mask = (self.g_on & self.g_kind_tether.unsqueeze(0)) if has_conn else self.g_on
        F = F * act_mask.unsqueeze(-1)
        self.grip_force_log = torch.maximum(self.grip_force_log, F.norm(dim=-1))
        self.xfrc.zero_()
        tq = torch.cross(p - self.xipos[:, self.g_body], F, dim=-1)
        self.xfrc[:, :, :3].index_add_(1, self.g_body, F)
        self.xfrc[:, :, 3:].index_add_(1, self.g_body, tq)
        dyn = (self.g_anc_body > 0) & self.g_on & ~self.g_kind_tether.unsqueeze(0)
        if bool(dyn.any()):
            Fo = -F * dyn.unsqueeze(-1)
            tqo = torch.cross(anc - self.xipos[ar, self.g_anc_body], Fo, dim=-1)
            for i in range(self.ng):
                b = self.g_anc_body[:, i]
                self.xfrc[self._env_ar, b, :3] += Fo[:, i]
                self.xfrc[self._env_ar, b, 3:] += tqo[:, i]

    # ------------------------------------------------------------------ obs / reward
    def _root_state(self, k: int):
        a, b = self.root_q[k], self.root_v[k]
        p, q = self.qpos[:, a:a + 3], self.qpos[:, a + 3:a + 7]
        R = _quat_to_mat(q / q.norm(dim=-1, keepdim=True).clamp(min=1e-6))
        v_w, w_b = self.qvel[:, b:b + 3], self.qvel[:, b + 3:b + 6]
        return p, R, v_w, w_b

    def _obs(self) -> torch.Tensor:
        f = self.f.clamp(max=self.Tn - 1)
        f1 = (self.f + 1).clamp(max=self.Tn - 1)
        f4 = (self.f + 4).clamp(max=self.Tn - 1)
        parts = []
        for k in range(len(self.root_q)):
            p, R, v_w, w_b = self._root_state(k)
            Rt = R.transpose(-1, -2)
            a, b = self.root_q[k], self.root_v[k]
            for ff in (f1, f4):
                pr = self.r_qpos[ff, a:a + 3]
                Rr = self.r_rootR[k][ff]
                parts += [(Rt @ (pr - p).unsqueeze(-1)).squeeze(-1), (Rt @ Rr)[..., :2].reshape(self.N, 6)]
            vr = self.r_qvel[f1, b:b + 3]
            parts += [p[:, 2:3], R[:, 2, :], (Rt @ v_w.unsqueeze(-1)).squeeze(-1), w_b,
                      (Rt @ vr.unsqueeze(-1)).squeeze(-1), self.r_qvel[f1, b + 3:b + 6]]
            if k == 0:
                Rt0 = Rt
        q, qd = self.qpos[:, self.a_qadr], self.qvel[:, self.a_vadr]
        qr0, qr1, qr4 = self.r_qpos[f][:, self.a_qadr], self.r_qpos[f1][:, self.a_qadr], self.r_qpos[f4][:, self.a_qadr]
        w = (~self.wheel).float()
        parts += [w * (q - qr0), w * (qr1 - q), w * (qr4 - q), 0.1 * qd, 0.1 * self.r_qvel[f1][:, self.a_vadr], self.a_prev]
        xb = self.xpos[:, self.body_ids]
        parts.append((Rt0.unsqueeze(1) @ (self.r_body[f1] - xb).unsqueeze(-1)).squeeze(-1).reshape(self.N, -1))
        ph = f.float() / max(self.Tn - 1, 1)
        parts += [ph.unsqueeze(-1), torch.sin(2 * math.pi * ph).unsqueeze(-1), torch.cos(2 * math.pi * ph).unsqueeze(-1)]
        if self.ng:
            parts += [self.g_on.float(), self.g_active_ref[f1].float()]
        o = torch.cat(parts, -1)
        if self.obs_noise > 0:
            o = o + self.obs_noise * torch.randn(o.shape, device=self.dev, generator=self.gen)
        return torch.nan_to_num(o, nan=0.0, posinf=0.0, neginf=0.0).clamp(-100.0, 100.0)

    def errors(self) -> dict:
        f = self.f.clamp(max=self.Tn - 1)
        pos, ori, lv, av = [], [], [], []
        for k in range(len(self.root_q)):
            p, R, v_w, w_b = self._root_state(k)
            a, b = self.root_q[k], self.root_v[k]
            pos.append((p - self.r_qpos[f, a:a + 3]).norm(dim=-1))
            ori.append(_rot_angle(R, self.r_rootR[k][f]))
            lv.append((v_w - self.r_qvel[f, b:b + 3]).norm(dim=-1))
            av.append((w_b - self.r_qvel[f, b + 3:b + 6]).norm(dim=-1))
        w = (~self.wheel).float()
        dq = (self.qpos[:, self.a_qadr] - self.r_qpos[f][:, self.a_qadr]) * w
        dqd = self.qvel[:, self.a_vadr] - self.r_qvel[f][:, self.a_vadr]
        body = (self.xpos[:, self.body_ids] - self.r_body[f]).norm(dim=-1)
        out = dict(pos=torch.stack(pos, 1).max(1).values, ori=torch.stack(ori, 1).max(1).values,
                   linvel=torch.stack(lv, 1).mean(1), angvel=torch.stack(av, 1).mean(1),
                   jrmse=torch.sqrt((dq ** 2).sum(-1) / w.sum().clamp(min=1)), jvel=torch.sqrt((dqd ** 2).mean(-1)),
                   body_mean=body.mean(-1), body_max=body.max(-1).values)
        if self.ng:
            f2 = (self.f + 2).clamp(max=self.Tn - 1)
            act = (self.g_active_ref[f] | self.g_active_ref[f2]) & (~self.g_kind_tether.unsqueeze(0))
            d_g = (self._grip_points() - self._grip_targets(f)).norm(dim=-1)
            act_f = act.float()
            gb = 0.5 * torch.exp(-(d_g / 0.25) ** 2) + 0.5 * torch.exp(-(d_g / 0.08) ** 2)
            out['grip_bonus'] = (gb * act_f).sum(-1) / act_f.sum(-1).clamp(min=1.0)
        return out

    def _reward(self, e: dict, a: torch.Tensor) -> torch.Tensor:
        r = (0.20 * torch.exp(-(e['pos'] / 0.20) ** 2) + 0.20 * torch.exp(-(e['ori'] / 0.40) ** 2)
             + 0.15 * torch.exp(-(e['jrmse'] / 0.20) ** 2) + 0.05 * torch.exp(-(e['jvel'] / 2.0) ** 2)
             + 0.15 * torch.exp(-(e['linvel'] / 0.50) ** 2) + 0.05 * torch.exp(-(e['angvel'] / 1.50) ** 2)
             + 0.25 * torch.exp(-(e['body_mean'] / 0.12) ** 2))
        if 'grip_bonus' in e:
            r = r + 0.30 * e['grip_bonus']
        return r - 0.02 * ((a - self.a_prev) ** 2).mean(-1)

    # ------------------------------------------------------------------ step
    def step(self, action: torch.Tensor):
        cur_stream = torch.cuda.current_stream(self.dev)
        self.stream.wait_stream(cur_stream)
        action.record_stream(self.stream)
        with torch.cuda.stream(self.stream):
            a = torch.nan_to_num(action, nan=0.0, posinf=0.0, neginf=0.0).clamp(-4.0, 4.0)
            s0 = torch.cat((self.qpos, self.qvel), -1).clone()
            a_prev0 = self.a_prev.clone()
            xi0 = self.xi.clone()
            f0 = self.f.clamp(max=self.Tn - 1).clone()
            ep_step0 = self.ep_len.clone()
            if self.ng:
                g_on0 = self.g_on.clone()
                g_ab0 = self.g_anc_body.clone()
                g_al0 = self.g_anc_local.clone()
            u_base = self.r_base_ctrl[f0]
            u_cmd = u_base + self.act_scale * a
            d_idx = self.delay_substeps.clamp(0, self.max_delay)
            ps = self.xi[:, 2:3]
            kp_eff = self.kp.unsqueeze(0) * ps
            kd_eff = self.kd.unsqueeze(0) * ps
            kv_eff = self.kv.unsqueeze(0) * ps
            k_m = 1.0 - self.motor_knee
            for _ in range(self.decim):
                if self.max_delay > 0:
                    self._act_ring.copy_(torch.cat((u_cmd.unsqueeze(1), self._act_ring[:, :-1]), 1))
                    u_exec = self._act_ring[self._env_ar, d_idx]
                else:
                    u_exec = u_cmd
                if self.pmsm_clip:
                    q_now = self.qpos[:, self.a_qadr]
                    qd_now = self.qvel[:, self.a_vadr]
                    w_r = qd_now * self._inv_wmax
                    tau_lo = self.tau_max * torch.clamp((-1.0 - w_r) / k_m, -1.0, 1.0)
                    tau_hi = self.tau_max * torch.clamp((1.0 - w_r) / k_m, -1.0, 1.0)
                    p_lo = q_now + (tau_lo + kd_eff * qd_now) / kp_eff.clamp(min=1e-6)
                    p_hi = q_now + (tau_hi + kd_eff * qd_now) / kp_eff.clamp(min=1e-6)
                    v_lo = qd_now + tau_lo / kv_eff.clamp(min=1e-6)
                    v_hi = qd_now + tau_hi / kv_eff.clamp(min=1e-6)
                    u_lo = torch.where(self.wheel.unsqueeze(0), v_lo, p_lo)
                    u_hi = torch.where(self.wheel.unsqueeze(0), v_hi, p_hi)
                    u_exec = torch.minimum(torch.maximum(u_exec, u_lo), u_hi)
                self.ctrl[:] = u_exec
                if self.ng:
                    self._grip_latch(f0)
                    self._grip_forces()
                self.wp.capture_launch(self.g_step, stream=self.wp_stream)
                if self.ng:
                    self.wp.capture_launch(self.g_kin, stream=self.wp_stream)
            if not self.ng:
                self.wp.capture_launch(self.g_kin, stream=self.wp_stream)
            self.f = self.f + 1
            self.ep_len += 1
            e = self.errors()
            r = self._reward(e, a)
            bad = (~torch.isfinite(self.qpos).all(-1) | ~torch.isfinite(self.qvel).all(-1)
                   | (self.qpos.abs() > 1e3).any(-1) | (self.qvel.abs() > 1e3).any(-1)
                   | ~torch.isfinite(self.xpos).flatten(1).all(-1))
            term = (e['pos'] > self.term_pos) | (e['ori'] > self.term_ori) | (e['body_max'] > self.term_body) | bad
            end = self.f >= self.Tn - 1
            done = term | end
            s1 = torch.cat((self.qpos, self.qvel), -1).clone()
            self.a_prev = a
            info = dict(err=e, term=term, end=end, done=done, f=self.f.clone(), f0=f0, ep_step=ep_step0,
                        s=s0, s1=s1, a=a.clone(), a_prev=a_prev0, xi=xi0, bad=bad)
            if self.ng:
                info['g_on'], info['g_anc_body'], info['g_anc_local'] = g_on0, g_ab0, g_al0
            if self.train and bool(term.any()):
                b = (self.f[term].clamp(max=self.Tn - 2) // 10).clamp(max=self.n_bins - 1)
                cnt = torch.zeros_like(self.bin_fail).index_add_(0, b, torch.ones_like(b, dtype=torch.float32))
                self.bin_fail.mul_(0.995).add_(cnt)
            if self.train and bool(done.any()):
                self.reset_envs(done)
                self.wp.capture_launch(self.g_fwd, stream=self.wp_stream)
            r = torch.where(bad, torch.zeros_like(r), torch.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0))
            if self.ng:
                self._grip_latch()
            obs = self._obs()
        self.stream.synchronize()
        return obs, r, done, term, info
