"""Convert a solved AnyTask TO trajectory into a 50 Hz MuJoCo-convention tracking reference.

All robot kinematics, tracked bodies, grip sites, multi-robot prefixes, and prop layouts are resolved
declaratively from ``anytask.registry.TASKS`` and ``assets/<robot>/robot.json`` with zero hardcoded robot names.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import anytask.registry as _reg
from anytask.registry import TASKS, default_out_dir, load_task_module
from anytask.robots import ROOT, config_path

CONTROL_DT = 0.02
CACHE_DIR = ROOT / 'outputs' / 'anytask' / 'mimic'
GRIP_DIST_M = 0.055
GRIP_MAX_SLIP_V = 0.60


def _robot_spec(robot: str) -> dict:
    return json.loads(config_path(robot).read_text())


@dataclass
class Reference:
    task: str
    scene_xml: Path
    t: np.ndarray                  # (T,) control-rate time grid [s]
    qpos: np.ndarray               # (T, nq) MuJoCo convention, whole scene
    qvel: np.ndarray               # (T, nv)
    tau_ff: np.ndarray             # (T, nu) actuator-ordered feed-forward torque
    body_pos: np.ndarray           # (T, nb, 3) world positions of tracked key bodies
    body_ids: np.ndarray           # (nb,) MuJoCo body ids of the tracked key bodies
    root_qadr: np.ndarray          # (nr,) qpos addresses of every actuated robot's free joint
    root_vadr: np.ndarray          # (nr,) qvel addresses of the same
    grips: list = field(default_factory=list)  # dicts: body, local, anchor_body, anchor (T,3), active (T,), kind
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.t)


def _scene_xml(task: str) -> Path:
    d = default_out_dir(task)
    xmls = sorted(p for p in d.glob('*.xml'))
    if not xmls:
        raise FileNotFoundError(f'No arena XML in {d}; run `python -m anytask {task}` first')
    return xmls[0]


def _qpos_250(task: str) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return (t, qpos) at the native 250 Hz audit rate plus raw arrays needed later."""
    from anytask.robots import ApparatusRobot
    meta = TASKS[task]
    z = dict(np.load(default_out_dir(task) / meta.traj_file, allow_pickle=True))
    t = np.asarray(z[meta.time_key], float)
    robots = {rb: ApparatusRobot(rb, add_spec_frames=False) for rb, _, _ in meta.actor_specs}
    parts = [np.stack([robots[rb].q_to_mj(q) for q in z[qk]]) for rb, _, qk in meta.actor_specs]
    for _, qk in meta.props:
        Q7 = np.asarray(z[qk], float)
        parts.append(np.hstack([Q7[:, :3], Q7[:, [6, 3, 4, 5]]]))
    return t, np.hstack(parts), z


def _tau_ff_joint_250(task: str, raw: dict) -> tuple[np.ndarray | None, list[str] | None]:
    """Feed-forward joint torque at 250 Hz, loaded from dense export or recomputed via the task audit."""
    meta = TASKS[task]
    if len(meta.tau_keys) == 1 and meta.tau_keys[0] in raw and 'joint_names' in raw:
        return np.asarray(raw[meta.tau_keys[0]], float), [str(s) for s in raw['joint_names']]
    mod = load_task_module(task)
    pb = mod.make_problem()
    _, ser = mod.audit_trajectory(pb, raw, _scene_xml(task))
    tau = np.hstack([np.asarray(ser[k], float) for k in meta.tau_keys])
    names = [f'{pref}{jn}' for rb, pref, _ in meta.actor_specs for jn in _robot_spec(rb)['joints']]
    return tau, names


def _resample(m, t_src: np.ndarray, q_src: np.ndarray, t_dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Resample qpos (quaternion-safe) and finite-difference qvel in MuJoCo's tangent convention."""
    import mujoco
    idx = np.clip(np.searchsorted(t_src, t_dst, side='right') - 1, 0, len(t_src) - 2)
    w = np.clip((t_dst - t_src[idx]) / np.maximum(t_src[idx + 1] - t_src[idx], 1e-9), 0.0, 1.0)
    q = np.empty((len(t_dst), m.nq))
    v = np.empty((len(t_dst), m.nv))
    for k, (i, a) in enumerate(zip(idx, w)):
        dq = np.zeros(m.nv)
        mujoco.mj_differentiatePos(m, dq, float(t_src[i + 1] - t_src[i]), q_src[i], q_src[i + 1])
        qk = q_src[i].copy()
        mujoco.mj_integratePos(m, qk, dq, float(a * (t_src[i + 1] - t_src[i])))
        q[k], v[k] = qk, dq
    vc = np.zeros_like(v)
    for k in range(len(t_dst)):
        a, b = max(k - 1, 0), min(k + 1, len(t_dst) - 1)
        if b > a:
            mujoco.mj_differentiatePos(m, vc[k], float(t_dst[b] - t_dst[a]), q[a], q[b])
    return q, vc


def _key_bodies(m, task: str) -> np.ndarray:
    """Resolve tracked key bodies purely from each actor's robot.json (or root + leaf bodies if unspecified)."""
    import mujoco
    kids = {int(m.body_parentid[b]) for b in range(m.nbody)}
    ids: list[int] = []
    for rb, pref, _ in TASKS[task].actor_specs:
        spec = _robot_spec(rb)
        if spec.get('tracked_bodies'):
            for bn in spec['tracked_bodies']:
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pref + bn)
                if bid > 0 and bid not in ids:
                    ids.append(bid)
        else:
            root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pref + spec['base_link'])
            if root > 0:
                if root not in ids:
                    ids.append(root)
                for b in range(1, m.nbody):
                    if int(m.body_rootid[b]) == root and b not in kids and b not in ids:
                        ids.append(b)
    return np.asarray(ids, int)


def _point_spec(m, name: str):
    """(body id, local offset) for a named site / geom / body."""
    import mujoco
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
    if sid >= 0:
        return int(m.site_bodyid[sid]), np.array(m.site_pos[sid], float)
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
    if gid >= 0:
        return int(m.geom_bodyid[gid]), np.array(m.geom_pos[gid], float)
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid >= 0:
        return bid, np.zeros(3)
    return None


def _grip_schedule(task: str, m, qpos: np.ndarray, raw: dict) -> list[dict]:
    import mujoco
    meta = TASKS[task]
    cfg = meta.sim_cfg
    data = mujoco.MjData(m)
    grips = []
    if cfg.get('tether') and 'web_anchor' in raw:
        anchor = np.asarray(raw['web_anchor'], float)
        t250 = np.asarray(raw[meta.time_key], float)
        act250 = np.asarray(raw['web_active'], float) > 0.5
        hp = np.asarray(raw['web_hand_pos'], float)
        rb0, pref0, qk0 = meta.actor_specs[0]
        hand_pts = _robot_spec(rb0).get('grip_sites', {}).get('hand', ())
        best, best_err = None, np.inf
        for nm in hand_pts:
            spec = _point_spec(m, pref0 + nm)
            if spec is None:
                continue
            err = 0.0
            for i in np.flatnonzero(act250)[::10]:
                data.qpos[:] = _qpos_at(raw, rb0, qk0, i)
                mujoco.mj_kinematics(m, data)
                err += np.linalg.norm(data.xpos[spec[0]] + data.xmat[spec[0]].reshape(3, 3) @ spec[1] - hp[i])
            if err < best_err:
                best, best_err = spec, err
        len_ctrl = np.zeros(len(qpos))
        for k, q in enumerate(qpos):
            data.qpos[:] = q
            mujoco.mj_kinematics(m, data)
            p = data.xpos[best[0]] + data.xmat[best[0]].reshape(3, 3) @ best[1]
            len_ctrl[k] = float(np.linalg.norm(p - anchor))
        return [dict(kind='tether', body=best[0], local=best[1], anchor_body=0, anchor_world=anchor,
                     t250=t250, active250=act250, length=len_ctrl)]
    if not cfg.get('grip'):
        return grips
    grip_dist = float(cfg.get('grip_dist', GRIP_DIST_M))
    g_prefs = cfg.get('grip_geoms', ())
    b_prefs = cfg.get('grip_bodies', ())
    app_geoms = [g for g in range(m.ngeom)
                 if (g_prefs and any(m.geom(g).name.startswith(p) for p in g_prefs)) or
                    (b_prefs and (m.geom_contype[g] or m.geom_conaffinity[g]) and
                     any(m.body(int(m.body_rootid[m.geom_bodyid[g]])).name.startswith(p) or m.body(int(m.geom_bodyid[g])).name.startswith(p)
                         for p in b_prefs))]
    T = len(qpos)
    xpos_all = np.empty((T, m.nbody, 3))
    xmat_all = np.empty((T, m.nbody, 3, 3))
    gpos_all = np.empty((T, len(app_geoms), 3))
    gmat_all = np.empty((T, len(app_geoms), 3, 3))
    app_arr = np.asarray(app_geoms, int)
    for k, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(m, data)
        xpos_all[k] = data.xpos
        xmat_all[k] = data.xmat.reshape(m.nbody, 3, 3)
        if len(app_arr):
            gpos_all[k] = data.geom_xpos[app_arr]
            gmat_all[k] = data.geom_xmat[app_arr].reshape(len(app_arr), 3, 3)
    for rb_name, pref, _ in meta.actor_specs:
        grip_sites = _robot_spec(rb_name).get('grip_sites', {})
        for limb in cfg['grip']:
            for nm in grip_sites.get(limb, ()):
                spec = _point_spec(m, pref + nm)
                if spec is None:
                    continue
                b, loc = spec
                rb = int(m.body_rootid[b])
                dist = np.full(T, np.inf)
                anc_body = np.zeros(T, int)
                p_w = xpos_all[:, b] + np.einsum('kij,j->ki', xmat_all[:, b], loc)
                for k in range(T):
                    pk = p_w[k]
                    best_d, best_b = np.inf, 0
                    for gi, g in enumerate(app_geoms):
                        if int(m.body_rootid[m.geom_bodyid[g]]) == rb:
                            continue
                        dd = _point_geom_dist_pose(m, g, gpos_all[k, gi], gmat_all[k, gi], pk)
                        if dd < best_d:
                            best_d, best_b = dd, int(m.geom_bodyid[g])
                    dist[k], anc_body[k] = best_d, best_b
                # Kinematic no-slip filter: a limb is gripping over [t_k, t_{k+1}] only if it stays
                # co-moving with the anchor body (prevents false latches during release/approach/flyby).
                v_fwd = np.zeros(T)
                if T > 1:
                    ar = np.arange(T - 1)
                    a0 = anc_body[:-1]
                    p_loc0 = np.einsum('kji,kj->ki', xmat_all[ar, a0], p_w[:-1] - xpos_all[ar, a0])
                    p_loc1 = np.einsum('kji,kj->ki', xmat_all[ar + 1, a0], p_w[1:] - xpos_all[ar + 1, a0])
                    v_fwd[:-1] = np.linalg.norm(p_loc1 - p_loc0, axis=1) / CONTROL_DT
                    v_fwd[-1] = v_fwd[-2]
                act = (dist < grip_dist) & (v_fwd < GRIP_MAX_SLIP_V)
                if act.any():
                    # Universal kinematic pivot identification: recover the exact stationary local pivot
                    # on body b across all multi-frame grip spans via ridge-regularized linear least squares.
                    spans = []
                    k_i = 0
                    while k_i < T:
                        if not act[k_i]:
                            k_i += 1
                            continue
                        j_i = k_i
                        while j_i < T and act[j_i] and anc_body[j_i] == anc_body[k_i]:
                            j_i += 1
                        if j_i - k_i >= 5:
                            spans.append((k_i, j_i, int(anc_body[k_i])))
                        k_i = j_i
                    if spans:
                        n_sp = len(spans)
                        n_rows = sum(3 * (j_i - k_i) for k_i, j_i, _ in spans)
                        A = np.zeros((n_rows + 3, 3 + 3 * n_sp))
                        rhs = np.zeros(n_rows + 3)
                        r0 = 0
                        for si, (k0, k1, ab) in enumerate(spans):
                            for tt in range(k0, k1):
                                A[r0:r0 + 3, :3] = xmat_all[tt, b]
                                A[r0:r0 + 3, 3 + 3 * si:6 + 3 * si] = -xmat_all[tt, ab]
                                rhs[r0:r0 + 3] = xpos_all[tt, ab] - xpos_all[tt, b] - xmat_all[tt, b] @ loc
                                r0 += 3
                        A[n_rows:, :3] = np.sqrt(1e-4 * (n_rows / 3.0)) * np.eye(3)
                        d_sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
                        dloc = d_sol[:3]
                        if float(np.linalg.norm(dloc)) <= 0.12:
                            loc_fit = loc + dloc
                            old_sq = new_sq = 0.0
                            for k0, k1, ab in spans:
                                po = np.einsum('kji,kj->ki', xmat_all[k0:k1, ab],
                                               xpos_all[k0:k1, b] + np.einsum('kij,j->ki', xmat_all[k0:k1, b], loc) - xpos_all[k0:k1, ab])
                                pn = np.einsum('kji,kj->ki', xmat_all[k0:k1, ab],
                                               xpos_all[k0:k1, b] + np.einsum('kij,j->ki', xmat_all[k0:k1, b], loc_fit) - xpos_all[k0:k1, ab])
                                old_sq += float(np.sum((po - po.mean(axis=0)) ** 2))
                                new_sq += float(np.sum((pn - pn.mean(axis=0)) ** 2))
                            if new_sq < 0.72 * old_sq:
                                loc = loc_fit
                                if T > 1:
                                    p_w2 = xpos_all[:, b] + np.einsum('kij,j->ki', xmat_all[:, b], loc)
                                    for k in range(T):
                                        pk = p_w2[k]
                                        best_d, best_b = np.inf, 0
                                        for gi, g in enumerate(app_geoms):
                                            if int(m.body_rootid[m.geom_bodyid[g]]) == rb:
                                                continue
                                            dd = _point_geom_dist_pose(m, g, gpos_all[k, gi], gmat_all[k, gi], pk)
                                            if dd < best_d:
                                                best_d, best_b = dd, int(m.geom_bodyid[g])
                                        dist[k], anc_body[k] = best_d, best_b
                                    a0 = anc_body[:-1]
                                    q0 = np.einsum('kji,kj->ki', xmat_all[ar, a0], p_w2[:-1] - xpos_all[ar, a0])
                                    q1 = np.einsum('kji,kj->ki', xmat_all[ar + 1, a0], p_w2[1:] - xpos_all[ar + 1, a0])
                                    v_ref = np.zeros(T)
                                    v_ref[:-1] = np.linalg.norm(q1 - q0, axis=1) / CONTROL_DT
                                    v_ref[-1] = v_ref[-2]
                                    act = (dist < grip_dist) & (v_ref < 0.25)
                    # Suppress isolated 1-2 frame (< 60 ms) transient proximity glitches during swing/regrip
                    if act.any():
                        k_i = 0
                        while k_i < T:
                            if not act[k_i]:
                                k_i += 1
                                continue
                            j_i = k_i
                            while j_i < T and act[j_i] and anc_body[j_i] == anc_body[k_i]:
                                j_i += 1
                            if j_i - k_i < 3:
                                act[k_i:j_i] = False
                            k_i = j_i
                    if act.any():
                        grips.append(dict(kind='grip', body=b, local=loc, active=act, anchor_bodies=anc_body, name=pref + nm))
    for prop_name, target_prefs, p_dist, pts in cfg.get('prop_latches', ()):
        pb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, prop_name)
        if pb < 0 or not pts:
            continue
        p_idx = [gi for gi, g in enumerate(app_geoms) if any(m.geom(g).name.startswith(pr) for pr in target_prefs)]
        if not p_idx:
            continue
        p0_loc = np.asarray(pts[0], float)
        p0_w = xpos_all[:, pb] + np.einsum('kij,j->ki', xmat_all[:, pb], p0_loc)
        dist_p = np.full(T, np.inf)
        anc_p = np.zeros(T, int)
        prb = int(m.body_rootid[pb])
        for k in range(T):
            pk = p0_w[k]
            best_d, best_b = np.inf, 0
            for gi in p_idx:
                g = app_geoms[gi]
                if int(m.body_rootid[m.geom_bodyid[g]]) == prb:
                    continue
                dd = _point_geom_dist_pose(m, g, gpos_all[k, gi], gmat_all[k, gi], pk)
                if dd < best_d:
                    best_d, best_b = dd, int(m.geom_bodyid[g])
            dist_p[k], anc_p[k] = best_d, best_b
        v_p = np.zeros(T)
        if T > 1:
            ar = np.arange(T - 1)
            a0 = anc_p[:-1]
            q0 = np.einsum('kji,kj->ki', xmat_all[ar, a0], p0_w[:-1] - xpos_all[ar, a0])
            q1 = np.einsum('kji,kj->ki', xmat_all[ar + 1, a0], p0_w[1:] - xpos_all[ar + 1, a0])
            v_p[:-1] = np.linalg.norm(q1 - q0, axis=1) / CONTROL_DT
            v_p[-1] = v_p[-2]
        act_p = (dist_p < float(p_dist)) & (v_p < 0.08)
        if act_p.any():
            for pi_i, loc_i in enumerate(pts):
                grips.append(dict(kind='grip', body=pb, local=np.asarray(loc_i, float),
                                  active=act_p.copy(), anchor_bodies=anc_p.copy(), name=f'{prop_name}_latch_{pi_i}'))
    return grips


def _qpos_at(raw: dict, robot_name: str, q_key: str, i: int):
    from anytask.robots import ApparatusRobot
    cache = _qpos_at.__dict__.setdefault('robots', {})
    r = cache.setdefault(robot_name, ApparatusRobot(robot_name, add_spec_frames=False))
    return r.q_to_mj(raw[q_key][i])


def _point_geom_dist_pose(m, g: int, c: np.ndarray, R: np.ndarray, p: np.ndarray) -> float:
    """Unsigned distance from point p to a primitive geom surface given its world pose (c, R)."""
    import mujoco
    lp = R.T @ (p - c)
    s = m.geom_size[g]
    gt = int(m.geom_type[g])
    if gt == mujoco.mjtGeom.mjGEOM_SPHERE:
        return max(0.0, float(np.linalg.norm(lp)) - float(s[0]))
    if gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return max(0.0, float(np.linalg.norm(lp - np.array([0.0, 0.0, np.clip(lp[2], -s[1], s[1])]))) - float(s[0]))
    if gt == mujoco.mjtGeom.mjGEOM_CYLINDER:
        rr = max(0.0, float(np.hypot(lp[0], lp[1])) - float(s[0]))
        zz = max(0.0, abs(float(lp[2])) - float(s[1]))
        return float(np.hypot(rr, zz))
    if gt == mujoco.mjtGeom.mjGEOM_BOX:
        q = np.abs(lp) - s[:3]
        return float(np.linalg.norm(np.maximum(q, 0.0)))
    return max(0.0, float(np.linalg.norm(lp)) - float(m.geom_rbound[g]))


def _point_geom_dist(m, d, g: int, p: np.ndarray) -> float:
    return _point_geom_dist_pose(m, g, d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), p)


def build_reference(task: str, *, cache: bool = True, cache_dir: Path | None = None) -> Reference:
    """Build (or load the cached) 50 Hz reference for ``task``."""
    import mujoco
    meta = TASKS[task]
    xml = _scene_xml(task)
    cache_p = (cache_dir or CACHE_DIR) / task / 'reference.npz'
    src_stamp = max([Path(__file__).stat().st_mtime, Path(_reg.__file__).stat().st_mtime]
                    + [p.stat().st_mtime for p in default_out_dir(task).glob('*.npz')])
    m = mujoco.MjModel.from_xml_path(str(xml))
    if cache and cache_p.is_file() and cache_p.stat().st_mtime > src_stamp:
        z = np.load(cache_p, allow_pickle=True)
        grips = list(z['grips']) if 'grips' in z.files else []
        return Reference(task, xml, z['t'], z['qpos'], z['qvel'], z['tau_ff'], z['body_pos'], z['body_ids'],
                         z['root_qadr'], z['root_vadr'], grips, json.loads(str(z['meta'])))
    t250, q250, raw = _qpos_250(task)
    assert q250.shape[1] == m.nq, (task, q250.shape, m.nq)
    t = np.arange(0.0, float(t250[-1]) + 1e-9, CONTROL_DT)
    qpos, qvel = _resample(m, t250, q250, t)
    tau_j, names = _tau_ff_joint_250(task, raw)
    tau_ff = np.zeros((len(t), m.nu))
    t_tau = np.asarray(raw[meta.time_key], float)
    if tau_j is not None:
        for a in range(m.nu):
            jn = m.joint(int(m.actuator_trnid[a, 0])).name
            if jn in names:
                tau_ff[:, a] = np.interp(t, t_tau, tau_j[:, names.index(jn)])
    body_ids = _key_bodies(m, task)
    data = mujoco.MjData(m)
    body_pos = np.zeros((len(t), len(body_ids), 3))
    for k in range(len(t)):
        data.qpos[:] = qpos[k]
        mujoco.mj_kinematics(m, data)
        body_pos[k] = data.xpos[body_ids]
    grips = _grip_schedule(task, m, qpos, raw)
    for gdef in grips:
        if gdef['kind'] == 'tether':
            gdef['active'] = np.interp(t, gdef.pop('t250'), gdef.pop('active250').astype(float)) > 0.5
    act_roots = sorted({int(m.body_rootid[m.jnt_bodyid[m.actuator_trnid[a, 0]]]) for a in range(m.nu)})
    grip_roots = sorted({int(m.body_rootid[int(b)]) for gdef in grips for b in np.unique(gdef.get('anchor_bodies', [])) if int(b) > 0} - set(act_roots))
    free_act = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and int(m.jnt_bodyid[j]) in act_roots]
    free_prop = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and int(m.jnt_bodyid[j]) in grip_roots]
    free = free_act + free_prop
    root_qadr = np.array([m.jnt_qposadr[j] for j in free], int)
    root_vadr = np.array([m.jnt_dofadr[j] for j in free], int)
    ref_meta = dict(task=task, scene_xml=str(xml.relative_to(ROOT)), n=len(t), duration_s=float(t[-1]),
                    has_tau_ff=tau_j is not None, n_grips=len(grips), source_rate_hz=round(1.0 / float(np.median(np.diff(t250))), 1))
    ref = Reference(task, xml, t, qpos, qvel, tau_ff, body_pos, body_ids, root_qadr, root_vadr, grips, ref_meta)
    if cache:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_p, t=t, qpos=qpos, qvel=qvel, tau_ff=tau_ff, body_pos=body_pos, body_ids=body_ids,
                            root_qadr=root_qadr, root_vadr=root_vadr, grips=np.array(grips, dtype=object), meta=json.dumps(ref_meta))
    return ref
