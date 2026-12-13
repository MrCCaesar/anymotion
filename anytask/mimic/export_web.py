"""Export trained AnyTask BlinkMimic 2 policies to standalone FP32 ONNX + stripped MuJoCo XML + CPU audit.

Outputs under ``outputs/anytask/mimic/<task>/web_mimic/``:
  - ``policy.onnx``: FP32 ONNX graph ``obs (1, obs_dim) -> action (1, nu)``
  - ``scene.xml``: collision-exact stripped MuJoCo arena XML (zero external mesh dependencies)
  - ``policy_spec.json``: joint indices, PD/velocity gains, grip specs, reference trajectory & parity diff
  - ``cpu_eval.json``: pure CPU MuJoCo + ONNX Runtime closed-loop audit (tracking, PMSM envelope, self-collision, grips)

    python -m anytask.mimic.export_web wallflip
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn as nn

from anyto.math import MOTOR_KNEE
from anytask.registry import TASKS
from anytask.robots import ROOT

from .reference import CACHE_DIR, build_reference
from .sim import configure_mimic_model, grip_connect_specs, grip_wrap_exclude_pairs, load_scene_model, self_col_exclude_pairs
from .wm import Policy


class BlinkMimicWebPolicy(nn.Module):
    """Single-pass FP32 ONNX wrapper: obs (1, D) -> clamped residual action (1, nu)."""

    def __init__(self, pi: Policy):
        super().__init__()
        self.net = pi.net
        self.register_buffer('mean', pi.obs_norm.mean.clone().float())
        self.register_buffer('std', pi.obs_norm.std().clone().float())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = torch.clamp((obs - self.mean) / self.std, -10.0, 10.0)
        return torch.clamp(self.net(x), -4.0, 4.0)


def _strip_and_bake_scene_xml(scene_xml: Path, task: str, kp_scale: float = 1.0, physics_dt: float = 0.005,
                              qpos0: np.ndarray | None = None, grips=None) -> tuple[str, dict]:
    """Strip visual meshes from arena XML and bake exact solver + torque-limited PD/velocity servos & armature."""
    m_ref = load_scene_model(scene_xml, grips=grips)
    ex_pairs = sorted(set(grip_wrap_exclude_pairs(m_ref, grips)) | set(self_col_exclude_pairs(m_ref)))
    cinfo = configure_mimic_model(m_ref, task, kp_scale=kp_scale)
    nu = m_ref.nu
    jid, tau, w_max, wheel, kp, kd, kv, arm = (
        cinfo['jid'], cinfo['tau'], cinfo['w_max'], cinfo['wheel'], cinfo['kp'], cinfo['kd'], cinfo['kv'], cinfo['arm']
    )
    arm_by_jname = {m_ref.joint(int(jid[a])).name: float(arm[a]) for a in range(nu)}

    root = ET.fromstring(scene_xml.read_text())
    defaults = {}

    def walk_def(node, inh):
        attrs = dict(inh)
        for g in node.findall('geom'):
            attrs.update(g.attrib)
        defaults[node.get('class')] = attrs
        for sub in node.findall('default'):
            walk_def(sub, attrs)

    for top in root.findall('default'):
        walk_def(top, {})
    base_def = defaults.get(None, {})

    def geom_eff(g, cc):
        return {**defaults.get(g.get('class') or cc, base_def), **g.attrib}

    def strip_body(elem, cc):
        cc = elem.get('childclass') or cc
        for ch in list(elem):
            if ch.tag == 'joint':
                jn = ch.get('name')
                if jn in arm_by_jname:
                    ch.set('armature', f'{arm_by_jname[jn]:.15g}')
            elif ch.tag == 'geom':
                eff = geom_eff(ch, cc)
                gname = (ch.get('name') or '').lower()
                if gname.startswith(('hold', 'rung_')):
                    ch.set('contype', '1')
                    ch.set('conaffinity', '1')
                    eff['contype'], eff['conaffinity'] = '1', '1'
                if (eff.get('type') == 'mesh' or eff.get('mesh')) and eff.get('contype') == '0' and eff.get('conaffinity') == '0':
                    elem.remove(ch)
                else:
                    ch.attrib.pop('material', None)
                    if eff.get('contype', '1') != '0' or eff.get('conaffinity', '1') != '0':
                        ch.set('contype', '1')
                        ch.set('conaffinity', '1')
            elif ch.tag == 'body':
                strip_body(ch, cc)

    for wb in root.findall('worldbody'):
        strip_body(wb, None)
    for a_el in root.findall('asset'):
        for ch in list(a_el):
            if ch.tag in ('mesh', 'texture', 'material', 'hfield'):
                a_el.remove(ch)
    for el in list(root.findall('visual')):
        root.remove(el)
    opt = root.find('option')
    if opt is None:
        opt = ET.SubElement(root, 'option')
    opt.attrib.update(timestep=str(physics_dt), integrator='implicitfast', cone='pyramidal', solver='Newton', iterations='10', ls_iterations='20')
    for act_el in list(root.findall('actuator')):
        root.remove(act_el)
    act_el = ET.SubElement(root, 'actuator')
    for a in range(nu):
        jn = m_ref.joint(int(jid[a])).name
        aname = m_ref.actuator(a).name or f'act_{a}'
        g0 = float(kv[a] if wheel[a] else kp[a])
        b1 = float(0.0 if wheel[a] else -kp[a])
        b2 = float(-kv[a] if wheel[a] else -kd[a])
        ET.SubElement(act_el, 'general', {
            'name': aname, 'joint': jn,
            'gaintype': 'fixed', 'biastype': 'affine', 'dyntype': 'none',
            'gainprm': f'{g0:.15g} 0 0', 'biasprm': f'0 {b1:.15g} {b2:.15g}',
            'ctrllimited': 'false', 'forcelimited': 'true', 'forcerange': f'{-tau[a]:.15g} {tau[a]:.15g}',
        })
    if ex_pairs:
        con_el = root.find('contact')
        if con_el is None:
            con_el = ET.SubElement(root, 'contact')
        for b1, b2 in ex_pairs:
            ET.SubElement(con_el, 'exclude', {'body1': b1, 'body2': b2})
    cspecs = grip_connect_specs(m_ref, grips)
    if cspecs:
        eq_el = root.find('equality')
        if eq_el is None:
            eq_el = ET.SubElement(root, 'equality')
        for gi, ab, b1_nm, b2_nm, loc in cspecs:
            ET.SubElement(eq_el, 'connect', {
                'name': f'grip_{gi}_{ab}', 'body1': b1_nm, 'body2': b2_nm,
                'anchor': f'{loc[0]:.15g} {loc[1]:.15g} {loc[2]:.15g}',
                'active': 'false', 'solref': '0.004 1.0', 'solimp': '0.95 0.99 0.001 0.5 2.0',
            })
    xml_str = ET.tostring(root, encoding='unicode')

    m_ref.opt.timestep = physics_dt
    m_ref.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m_ref.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    m_ref.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    m_ref.opt.iterations, m_ref.opt.ls_iterations = 10, 20
    m_new = mujoco.MjModel.from_xml_string(xml_str)
    for k in ('nq', 'nv', 'nu', 'nbody', 'njnt'):
        assert getattr(m_ref, k) == getattr(m_new, k), f'stripped XML differs in {k}'
    da, db = mujoco.MjData(m_ref), mujoco.MjData(m_new)
    if qpos0 is not None:
        da.qpos[:] = db.qpos[:] = qpos0
        mujoco.mj_forward(m_ref, da)
        mujoco.mj_forward(m_new, db)
    rng = np.random.default_rng(0)
    for _ in range(80):
        u = rng.uniform(-0.3, 0.3, nu)
        da.ctrl[:] = db.ctrl[:] = u
        mujoco.mj_step(m_ref, da)
        mujoco.mj_step(m_new, db)
    diff = float(np.max(np.abs(da.qpos - db.qpos)))
    assert diff < 1e-6, f'stripped scene dynamics mismatch: {diff}'
    return xml_str, dict(m_new=m_new, jid=jid, tau=tau, w_max=w_max, wheel=wheel, kp=kp, kd=kd, kv=kv)


def _build_display_actors(m: mujoco.MjModel, task: str, root_qadr: np.ndarray) -> list[dict]:
    robots = [(rb, pref) for rb, pref, _ in TASKS[task].actor_specs]
    j_qadr = {m.joint(j).name: int(m.jnt_qposadr[j]) for j in range(m.njnt)}
    out = []
    for k, (rob, pref) in enumerate(robots):
        cfg = json.loads((ROOT / f'assets/{rob}/robot.json').read_text())
        qadrs = [j_qadr[pref + nm] for nm in cfg['joints']]
        out.append(dict(robot=rob, root_qpos_adr=int(root_qadr[k]), joint_qpos_adr=qadrs))
    return out


def _self_collision_audit(m: mujoco.MjModel, qpos_traj: np.ndarray, robot_roots: set[int]) -> dict:
    ct_orig, ca_orig = m.geom_contype.copy(), m.geom_conaffinity.copy()
    bct_orig, bca_orig = m.body_contype.copy(), m.body_conaffinity.copy()
    d = mujoco.MjData(m)
    max_pen, n_over_5, worst_pair = 0.0, 0, ''
    try:
        m.body_contype[:] = 0
        m.body_conaffinity[:] = 0
        for g in range(m.ngeom):
            b = int(m.geom_bodyid[g])
            rb = int(m.body_rootid[b])
            if rb in robot_roots and (ct_orig[g] or ca_orig[g]):
                m.geom_contype[g], m.geom_conaffinity[g] = 1, 1
                w = int(m.body_weldid[b])
                m.body_contype[b] |= 1
                m.body_conaffinity[b] |= 1
                m.body_contype[w] |= 1
                m.body_conaffinity[w] |= 1
            else:
                m.geom_contype[g], m.geom_conaffinity[g] = 0, 0
        for qpos in qpos_traj:
            d.qpos[:] = qpos
            mujoco.mj_forward(m, d)
            f_pen = 0.0
            for ci in range(d.ncon):
                con = d.contact[ci]
                if con.dist >= 0.0:
                    continue
                b1, b2 = int(m.geom_bodyid[con.geom1]), int(m.geom_bodyid[con.geom2])
                if b1 <= 0 or b2 <= 0 or b1 == b2 or int(m.body_rootid[b1]) != int(m.body_rootid[b2]):
                    continue
                pen = -float(con.dist)
                if pen > f_pen:
                    f_pen = pen
                if pen > max_pen:
                    max_pen = pen
                    worst_pair = f'{m.body(b1).name}:{m.body(b2).name}'
            if f_pen > 0.005:
                n_over_5 += 1
    finally:
        m.geom_contype[:] = ct_orig
        m.geom_conaffinity[:] = ca_orig
        m.body_contype[:] = bct_orig
        m.body_conaffinity[:] = bca_orig
    return dict(max_self_pen_mm=round(max_pen * 1000.0, 3), n_frames_over_5mm=n_over_5, worst_pair=worst_pair)


def export_mimic_web(task: str, *, verify: bool = True, output_dir: str | Path | None = None) -> dict:
    """Export a trained BlinkMimic 2 policy to outputs/anytask/mimic/<task>/web_mimic/ and verify on CPU ONNX."""
    import onnxruntime as ort
    out_dir = Path(output_dir) if output_dir is not None else CACHE_DIR / task
    ck_p = out_dir / 'mimic_policy.pt'
    if not ck_p.is_file():
        raise FileNotFoundError(f'Missing {ck_p}')
    ck = torch.load(ck_p, map_location='cpu', weights_only=False)
    ref = build_reference(task, cache=False)
    hist = int(ck.get('hist', 1))
    pi = Policy(ck['obs_dim'], ck['act_dim'], hidden=tuple(ck.get('hidden', (512, 512, 256))), hist=hist)
    pi.load_state_dict(ck['model'])
    pi.eval()
    wrap = BlinkMimicWebPolicy(pi).eval()

    physics_dt = float(ck.get('physics_dt', 0.005))
    decimation = int(ck.get('decimation', 4))
    grip_k = float(ck.get('grip_k', 8000.0))
    grip_c = float(ck.get('grip_c', 150.0))
    xml_str, sinfo = _strip_and_bake_scene_xml(ref.scene_xml, task, physics_dt=physics_dt, qpos0=ref.qpos[0], grips=ref.grips)
    m = sinfo['m_new']
    nu, jid = m.nu, sinfo['jid']
    a_qadr = [int(m.jnt_qposadr[j]) for j in jid]
    a_vadr = [int(m.jnt_dofadr[j]) for j in jid]
    j_names = [m.joint(int(j)).name for j in jid]
    kp, kd, kv, tau, w_max, wheel = sinfo['kp'], sinfo['kd'], sinfo['kv'], sinfo['tau'], sinfo['w_max'], sinfo['wheel']
    act_scale = np.where(wheel, np.minimum(12.0, 0.25 * tau / np.maximum(kv, 1e-4)), 0.25 * tau / np.maximum(kp, 1e-3))

    web_dir = out_dir / 'web_mimic'
    web_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = web_dir / 'policy.onnx'

    in_dim = hist * int(ck['obs_dim'])
    dummy = torch.zeros(1, in_dim, dtype=torch.float32)
    torch.onnx.export(
        wrap, dummy, str(onnx_path), opset_version=17,
        input_names=['obs'], output_names=['action'],
        do_constant_folding=True, dynamo=False,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(7)
    t_in = rng.normal(0, 0.3, (1, in_dim)).astype(np.float32)
    with torch.no_grad():
        pt_act = wrap(torch.from_numpy(t_in)).numpy()
    ort_act = sess.run(['action'], {'obs': t_in})[0]
    max_onnx_diff = float(np.max(np.abs(pt_act - ort_act)))
    assert max_onnx_diff < 1e-4, f'BlinkMimic2 ONNX parity diff {max_onnx_diff}'

    actors = _build_display_actors(m, task, ref.root_qadr)
    moving_props = [dict(name=bn, body_id=int(bid))
                    for bn, _ in TASKS[task].props
                    if (bid := mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bn)) > 0]

    grips_out, grip_fmax = [], 0.0
    if ref.grips:
        d_kin = mujoco.MjData(m)
        grip_fmax_mg = float(ck.get('grip_fmax_mg', 2.0))
        grip_fmax = float(m.body_subtreemass[int(m.body_rootid[int(ref.grips[0]['body'])])]) * 9.81 * grip_fmax_mg
        for gdef in ref.grips:
            b = int(gdef['body'])
            b_fmax = float(m.body_subtreemass[int(m.body_rootid[b])]) * 9.81 * grip_fmax_mg
            loc = np.asarray(gdef['local'], float)
            rp = np.zeros((ref.n, 3))
            ral = np.zeros((ref.n, 3))
            anc_b = np.asarray(gdef.get('anchor_bodies', np.zeros(ref.n, int)), int)
            for k in range(ref.n):
                d_kin.qpos[:] = ref.qpos[k]
                mujoco.mj_kinematics(m, d_kin)
                p_k = d_kin.xpos[b] + d_kin.xmat[b].reshape(3, 3) @ loc
                rp[k] = p_k
                ab = int(anc_b[k])
                ral[k] = d_kin.xmat[ab].reshape(3, 3).T @ (p_k - d_kin.xpos[ab]) if ab > 0 else p_k
            grips_out.append(dict(
                kind=str(gdef['kind']), body=b, local=[round(float(x), 5) for x in loc],
                active=[int(bool(x)) for x in gdef['active']],
                anchor_bodies=[int(x) for x in anc_b],
                length=[round(float(x), 5) for x in gdef.get('length', np.zeros(ref.n))],
                anchor_world=[round(float(x), 5) for x in gdef.get('anchor_world', np.zeros(3))],
                ref_pt=np.round(rp, 5).tolist(),
                ref_anc_local=np.round(ral, 5).tolist(),
                fmax=round(b_fmax, 2),
            ))

    connects_out = []
    if ref.grips:
        for gi, ab, _, _, _ in grip_connect_specs(m, ref.grips):
            eid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, f'grip_{gi}_{ab}'))
            if eid >= 0:
                connects_out.append([int(gi), int(ab), eid])

    root_body = int(m.body_rootid[int(m.jnt_bodyid[jid[0]])])
    spec = dict(
        task=task, algorithm='BlinkMimic2-WM', robot=TASKS[task].robot,
        timing=dict(physics_dt=physics_dt, decimation=decimation, control_dt=round(physics_dt * decimation, 6)),
        obs_dim=int(ck['obs_dim']), nu=int(nu), hist=hist, frames=int(ref.n), ff_scale=1.0,
        pmsm_clip=True, motor_knee=float(MOTOR_KNEE),
        display=list(range(nu)),
        joints=dict(
            names=j_names, qpos_adr=a_qadr, dof_adr=a_vadr,
            velocity_joints=[j_names[i] for i, is_wheel in enumerate(wheel) if is_wheel],
            root_qpos_adr=[int(x) for x in ref.root_qadr],
            root_dof_adr=[int(x) for x in ref.root_vadr],
            root_body=root_body,
            wheel=[bool(w) for w in wheel],
            kp=[round(float(x), 4) for x in kp],
            kd=[round(float(x), 4) for x in kd],
            kv=[round(float(x), 4) for x in kv],
            effort_limit=[round(float(x), 4) for x in tau],
            velocity_limit=[None if not np.isfinite(x) else round(float(x), 4) for x in w_max],
            act_scale=[round(float(x), 5) for x in act_scale],
            pmsm_clip=True, motor_knee=float(MOTOR_KNEE),
        ),
        actors=actors, moving_props=moving_props, body_ids=[int(b) for b in ref.body_ids],
        grips=dict(items=grips_out, k=grip_k, c=grip_c, capture_m=0.10, fmax=round(grip_fmax, 2), connects=connects_out),
        termination=dict(pos_m=0.5, ori_rad=0.9, body_m=0.5),
        qpos0=[round(float(x), 6) for x in ref.qpos[0]],
        qvel0=[round(float(x), 6) for x in ref.qvel[0]],
        ref_qpos=np.round(ref.qpos, 6).tolist(),
        ref_qvel=np.round(ref.qvel, 5).tolist(),
        ref_tau_ff=np.round(ref.tau_ff, 4).tolist(),
        ref_body_pos=np.round(ref.body_pos, 5).tolist(),
        onnx_parity_diff=round(max_onnx_diff, 7),
    )
    (web_dir / 'scene.xml').write_text(xml_str)
    (web_dir / 'policy_spec.json').write_text(json.dumps(spec))

    cpu_res = None
    if verify:
        cpu_res = verify_cpu_mimic_onnx(web_dir)
        (web_dir / 'cpu_eval.json').write_text(json.dumps(cpu_res, indent=2) + '\n')
    return dict(web_dir=str(web_dir), onnx_mb=round(onnx_path.stat().st_size / 1e6, 2),
                onnx_parity_diff=max_onnx_diff, cpu_eval=cpu_res)


def verify_cpu_mimic_onnx(web_dir: Path) -> dict:
    """Pure CPU MuJoCo + ONNX Runtime verification with Galilean-invariant grips, PMSM & self-collision audits."""
    import onnxruntime as ort
    spec = json.loads((web_dir / 'policy_spec.json').read_text())
    m = mujoco.MjModel.from_xml_string((web_dir / 'scene.xml').read_text())
    d = mujoco.MjData(m)
    sess = ort.InferenceSession(str(web_dir / 'policy.onnx'), providers=['CPUExecutionProvider'])
    j = spec['joints']
    a_qadr = np.array(j['qpos_adr'], int)
    a_vadr = np.array(j['dof_adr'], int)
    root_q = [int(x) for x in j['root_qpos_adr']]
    root_v = [int(x) for x in j['root_dof_adr']]
    wheel = np.array(j['wheel'], bool)
    w_mask = (~wheel).astype(np.float32)
    kp, kd, kv = np.array(j['kp'], np.float32), np.array(j['kd'], np.float32), np.array(j['kv'], np.float32)
    tau_max = np.array(j.get('effort_limit', [abs(m.actuator_forcerange[a, 1]) for a in range(m.nu)]), np.float64)
    w_max = np.array([np.inf if x is None else float(x) for x in j.get('velocity_limit', [None] * m.nu)], np.float64)
    act_scale = np.array(j['act_scale'], np.float32)
    ff_scale = float(spec.get('ff_scale', 1.0))
    body_ids = np.array(spec['body_ids'], int)
    r_qpos, r_qvel = np.array(spec['ref_qpos'], np.float32), np.array(spec['ref_qvel'], np.float32)
    r_tau, r_body = np.array(spec['ref_tau_ff'], np.float32), np.array(spec['ref_body_pos'], np.float32)
    nu, L = int(spec['nu']), int(spec['frames'])
    decim, dt = int(spec['timing']['decimation']), float(spec['timing']['physics_dt'])
    ginfo = spec['grips']
    gitems = ginfo['items']
    ng = len(gitems)

    def q2R(q):
        q = q / max(float(np.linalg.norm(q)), 1e-6)
        w, x, y, z = q
        return np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ], np.float32)

    r_rootR = [[q2R(r_qpos[t, rq + 3:rq + 7]) for t in range(L)] for rq in root_q]
    d.qpos[:] = spec['qpos0']
    d.qvel[:] = spec['qvel0']
    d.ctrl[:] = 0.0
    mujoco.mj_forward(m, d)

    g_on = np.zeros(ng, bool)
    g_anc_body = np.zeros(ng, int)
    g_anc_local = np.zeros((ng, 3), np.float32)
    g_prev = np.zeros((ng, 3), np.float32)
    g_anc_prev = np.zeros((ng, 3), np.float32)
    peak_grip_f = 0.0

    def grip_pts():
        pts = np.zeros((ng, 3), np.float32)
        for i, gi in enumerate(gitems):
            b = int(gi['body'])
            pts[i] = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array(gi['local'], np.float32)
        return pts

    def anchor_pts():
        anc = np.zeros((ng, 3), np.float32)
        for i, gi in enumerate(gitems):
            if gi['kind'] == 'tether':
                anc[i] = np.array(gi['anchor_world'], np.float32)
            else:
                ab = int(g_anc_body[i])
                anc[i] = d.xpos[ab] + d.xmat[ab].reshape(3, 3) @ g_anc_local[i]
        return anc

    def grip_latch(frame_idx: int):
        if not ng:
            return
        ff = min(frame_idx, L - 1)
        pts = grip_pts()
        is_new_arr = np.zeros(ng, bool)
        for i, gi in enumerate(gitems):
            act = bool(gi['active'][ff])
            ab = int(gi['anchor_bodies'][ff])
            if ab > 0 and 'ref_anc_local' in gi:
                tgt = d.xpos[ab].astype(np.float32) + d.xmat[ab].reshape(3, 3).astype(np.float32) @ np.array(gi['ref_anc_local'][ff], np.float32)
            else:
                tgt = np.array(gi['ref_pt'][ff], np.float32)
            near = float(np.linalg.norm(pts[i] - tgt)) < ginfo['capture_m']
            is_new = act and (not g_on[i]) and (near or gi['kind'] == 'tether')
            is_new_arr[i] = is_new
            if is_new:
                xb = d.xpos[ab].astype(np.float32)
                Rb = d.xmat[ab].reshape(3, 3).astype(np.float32)
                g_anc_body[i] = ab
                g_anc_local[i] = Rb.T @ (pts[i] - xb)
            g_on[i] = (g_on[i] or is_new) and act
        anc = anchor_pts()
        for i in range(ng):
            if is_new_arr[i] or not g_on[i]:
                g_prev[i] = pts[i]
                g_anc_prev[i] = anc[i]

        connects = ginfo.get('connects', [])
        if connects:
            for gi_c, ab_c, eq_id in connects:
                on_i = bool(g_on[gi_c]) and int(g_anc_body[gi_c]) == int(ab_c)
                d.eq_active[int(eq_id)] = 1 if on_i else 0
                if on_i:
                    m.eq_data[int(eq_id), 3:6] = g_anc_local[gi_c]

    def grip_forces(frame_idx: int):
        nonlocal peak_grip_f
        if not ng:
            return
        has_conn = bool(ginfo.get('connects'))
        ff = min(frame_idx, L - 1)
        pts, ancs = grip_pts(), anchor_pts()
        d.xfrc_applied[:] = 0.0
        for i, gi in enumerate(gitems):
            p, anc = pts[i], ancs[i]
            v_rel = ((p - g_prev[i]) - (anc - g_anc_prev[i])) / dt
            g_prev[i] = p
            g_anc_prev[i] = anc
            if not g_on[i] or (has_conn and gi['kind'] != 'tether'):
                continue
            dvec = anc - p
            if gi['kind'] == 'tether':
                dist = max(float(np.linalg.norm(dvec)), 1e-6)
                u = dvec / dist
                stretch = dist - float(gi['length'][ff])
                F = max(0.0, ginfo['k'] * stretch - ginfo['c'] * float(np.dot(v_rel, u))) * u
            else:
                F = ginfo['k'] * dvec - ginfo['c'] * v_rel
            fmax_i = float(gi.get('fmax', ginfo['fmax']))
            fn = float(np.linalg.norm(F))
            if fn > fmax_i:
                F = F * (fmax_i / fn)
                fn = fmax_i
            if fn > peak_grip_f:
                peak_grip_f = fn
            b = int(gi['body'])
            d.xfrc_applied[b, :3] += F
            d.xfrc_applied[b, 3:] += np.cross(p - d.xipos[b], F)
            if gi['kind'] != 'tether' and g_anc_body[i] > 0:
                ab = int(g_anc_body[i])
                Fo = -F
                d.xfrc_applied[ab, :3] += Fo
                d.xfrc_applied[ab, 3:] += np.cross(anc - d.xipos[ab], Fo)

    grip_latch(0)
    H = int(spec.get('hist', 1))
    pmsm_clip = bool(spec.get('pmsm_clip', j.get('pmsm_clip', True)))
    motor_knee = float(spec.get('motor_knee', j.get('motor_knee', MOTOR_KNEE)))
    k_m = 1.0 - motor_knee
    fin_w = np.isfinite(w_max) & (w_max > 0.0)
    inv_wmax = np.where(fin_w, 1.0 / np.where(fin_w, w_max, 1.0), 0.0)
    obs_hist = None
    a_prev = np.zeros(nu, np.float32)
    pos_errs, ori_errs, body_errs, taus, qds, qpos_traj = [], [], [], [], [], [d.qpos.copy()]
    failed_at = -1

    for f in range(L - 1):
        f1, f4 = min(f + 1, L - 1), min(f + 4, L - 1)
        parts, Rt0 = [], None
        for k, (rq, rv) in enumerate(zip(root_q, root_v)):
            p = d.qpos[rq:rq + 3].astype(np.float32)
            R = q2R(d.qpos[rq + 3:rq + 7])
            Rt = R.T
            if k == 0:
                Rt0 = Rt
            v_w, w_b = d.qvel[rv:rv + 3].astype(np.float32), d.qvel[rv + 3:rv + 6].astype(np.float32)
            for ff in (f1, f4):
                parts.append(Rt @ (r_qpos[ff, rq:rq + 3] - p))
                parts.append((Rt @ r_rootR[k][ff])[:, :2].reshape(-1))
            parts.extend([np.array([p[2]], np.float32), R[2, :], Rt @ v_w, w_b, Rt @ r_qvel[f1, rv:rv + 3], r_qvel[f1, rv + 3:rv + 6]])
        q, qd = d.qpos[a_qadr].astype(np.float32), d.qvel[a_vadr].astype(np.float32)
        parts.extend([w_mask * (q - r_qpos[f, a_qadr]), w_mask * (r_qpos[f1, a_qadr] - q),
                      w_mask * (r_qpos[f4, a_qadr] - q), 0.1 * qd, 0.1 * r_qvel[f1, a_vadr], a_prev])
        parts.append(((r_body[f1] - d.xpos[body_ids].astype(np.float32)) @ Rt0.T).reshape(-1))
        ph = float(f) / max(L - 1, 1)
        parts.append(np.array([ph, math.sin(2 * math.pi * ph), math.cos(2 * math.pi * ph)], np.float32))
        if ng:
            parts.append(g_on.astype(np.float32))
            parts.append(np.array([float(gi['active'][f1]) for gi in gitems], np.float32))
        ob = np.clip(np.nan_to_num(np.concatenate(parts).astype(np.float32)), -100.0, 100.0)
        if H > 1:
            obs_hist = np.repeat(ob[None], H, axis=0) if obs_hist is None else np.concatenate((obs_hist[1:], ob[None]), axis=0)
            obs_in = obs_hist.reshape(1, -1)
        else:
            obs_in = ob[None, :]
        a = np.clip(sess.run(['action'], {'obs': obs_in})[0][0], -4.0, 4.0)

        tau_ff_f = ff_scale * r_tau[f]
        pos_tgt = r_qpos[f1, a_qadr] + act_scale * a + (tau_ff_f + kd * r_qvel[f1, a_vadr]) / np.maximum(kp, 1e-6)
        vel_tgt = r_qvel[f1, a_vadr] + act_scale * a + tau_ff_f / np.maximum(kv, 1e-6)
        u_des = np.where(wheel, vel_tgt, pos_tgt).astype(np.float64)
        for _ in range(decim):
            q_now = d.qpos[a_qadr].copy()
            qd_now = d.qvel[a_vadr].copy()
            if pmsm_clip:
                w_r = qd_now * inv_wmax
                t_lo = tau_max * np.clip((-1.0 - w_r) / k_m, -1.0, 1.0)
                t_hi = tau_max * np.clip((1.0 - w_r) / k_m, -1.0, 1.0)
                p_lo = q_now + (t_lo + kd * qd_now) / np.maximum(kp, 1e-6)
                p_hi = q_now + (t_hi + kd * qd_now) / np.maximum(kp, 1e-6)
                v_lo = qd_now + t_lo / np.maximum(kv, 1e-6)
                v_hi = qd_now + t_hi / np.maximum(kv, 1e-6)
                u_lo = np.where(wheel, v_lo, p_lo)
                u_hi = np.where(wheel, v_hi, p_hi)
                d.ctrl[:] = np.clip(u_des, u_lo, u_hi)
            else:
                d.ctrl[:] = u_des
            if ng:
                grip_latch(f)
                grip_forces(f)
            qds.append(qd_now)
            mujoco.mj_step(m, d)
            if ng and ginfo.get('connects') and d.nefc > 0:
                grip_eq_ids = {int(c[2]) for c in ginfo['connects']}
                eq_rows = np.where((d.efc_type[:d.nefc] == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY))
                                   & np.isin(d.efc_id[:d.nefc], list(grip_eq_ids)))[0]
                for k_e in range(0, len(eq_rows) - 2, 3):
                    fn_e = float(np.linalg.norm(d.efc_force[eq_rows[k_e:k_e + 3]]))
                    if fn_e > peak_grip_f:
                        peak_grip_f = fn_e
            if ng:
                mujoco.mj_kinematics(m, d)
            taus.append(d.actuator_force.copy())
        if not ng:
            mujoco.mj_kinematics(m, d)
        qpos_traj.append(d.qpos.copy())
        a_prev = a
        grip_latch(f + 1)

        pe = max(float(np.linalg.norm(d.qpos[rq:rq + 3] - r_qpos[f + 1, rq:rq + 3])) for rq in root_q)
        oe = max(float(math.acos(max(-1.0, min(1.0, 0.5 * (float(np.trace(r_rootR[k][f + 1].T @ q2R(d.qpos[rq + 3:rq + 7]))) - 1.0)))))
                 for k, rq in enumerate(root_q))
        bd = np.linalg.norm(d.xpos[body_ids] - r_body[f + 1], axis=-1)
        pos_errs.append(pe)
        ori_errs.append(math.degrees(oe))
        body_errs.append(float(np.mean(bd)))
        T_cfg = spec['termination']
        if (not np.isfinite(pe)) or pe > T_cfg['pos_m'] or oe > T_cfg['ori_rad'] or float(np.max(bd)) > T_cfg['body_m']:
            failed_at = f + 1
            break

    tau_a, qd_a = np.asarray(taus, np.float64), np.asarray(qds, np.float64)
    u = tau_a / np.maximum(tau_max, 1e-6)
    fin = np.isfinite(w_max) & (w_max > 0.0)
    w = np.where(fin, qd_a / np.where(fin, w_max, 1.0), 0.0)
    pmsm_env = np.abs(k_m * u + w)
    robot_roots = {int(m.body_rootid[m.jnt_bodyid[int(m.actuator_trnid[k, 0])]]) for k in range(m.nu)}
    sc = _self_collision_audit(m, np.asarray(qpos_traj, np.float64), robot_roots)
    steps = len(pos_errs)
    tracked_full = failed_at < 0 and steps >= L - 1
    return dict(
        task=spec['task'], algorithm='BlinkMimic2-WM', tracked_full=tracked_full, failed_at=failed_at,
        steps=steps, total_steps=L - 1, completion_pct=round(100.0 * steps / max(L - 1, 1), 2),
        mean_pos_err_m=round(float(np.mean(pos_errs)), 4), max_pos_err_m=round(float(np.max(pos_errs)), 4),
        mean_ori_err_deg=round(float(np.mean(ori_errs)), 2), mean_body_err_m=round(float(np.mean(body_errs)), 4),
        max_tau_ratio=round(float(np.abs(u).max()), 4) if u.size else 0.0,
        max_pmsm_ratio=round(float(pmsm_env.max()), 4) if pmsm_env.size else 0.0,
        p99_pmsm_ratio=round(float(np.percentile(pmsm_env, 99)), 4) if pmsm_env.size else 0.0,
        max_self_pen_mm=sc['max_self_pen_mm'],
        n_self_col_over_5mm=sc['n_frames_over_5mm'],
        worst_self_pair=sc['worst_pair'],
        peak_grip_force_n=round(float(peak_grip_f), 2),
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('tasks', nargs='+')
    ap.add_argument('--no-verify', action='store_true')
    args = ap.parse_args()
    for t in args.tasks:
        print(json.dumps(export_mimic_web(t, verify=not args.no_verify), indent=2))
