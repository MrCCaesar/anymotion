"""Pillar 3 (AnyTask) portal data builder: 15 3D parkour, apparatus & coupled multi-body tasks; Stage-2 BlinkMimic 2 (SuperMimic-based Differentiable World-Model BPTT), strict 100% pass gate, FP32 ONNX."""
from __future__ import annotations
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import numpy as np
from .anyflip_data import FPS, ROOT, UNITS, _hex, _pack_vis, asset, b64, js, pack_tn, unified_tn_defaults

_ROBOT_CACHE: dict[str, object] = {}
_ROBOT_LOCK = threading.Lock()


def _cached_robot(name: str):
    with _ROBOT_LOCK:
        if name not in _ROBOT_CACHE:
            from anyto.robot import Robot, load_robot_spec
            _ROBOT_CACHE[name] = Robot(load_robot_spec(ROOT / f'assets/{name}/robot.json'))
        return _ROBOT_CACHE[name]

_GH = 'https://github.com/fan-ziqi/anymotion/blob/main/anytask/tasks/'
_ext = lambda i, dom, t, s, x, c, sm, **kw: {**dict(
    id=i, domain=dom, dirs=[f'{dom}/{i}'], title=t, short=s, robots=['g1'], robotLabel='Unitree G1',
    badge='G1', xml=x, npz='trajectory_250hz.npz', cameras=dict(iso=c[0], profile=c[1]),
    codeUrl=f'{_GH}{dom}/{i}.py', summary=sm), **kw}

DOMAINS = [
    dict(id='parkour', title='Parkour & 3D Terrain', short='Parkour',
         blurb='Run-ups, wall plants, vaults, poles and overhanging holds: contact sequences on non-flat 3D terrain with friction cones on every surface.'),
    dict(id='apparatus', title='3D Apparatus & Non-Classical Physics', short='Apparatus',
         blurb='High bars, ladders, loops, cables and platforms: grasp constraints, unilateral tethers, centrifugal wheel loads and multi-revolution aerials.'),
    dict(id='multibody', title='Coupled Multi-Body & Multi-Robot', short='Multi-Body',
         blurb="One NLP over several floating bases: exact Newton's third-law hand forces between robots, ladders and trapeze rigs."),
]

EXT_SPECS = [
    _ext('twinbar', 'apparatus', 'Twin High-Bar Kovacs', 'Twin High-Bar', 'twinbar_arena.xml', ([-1.15, 0.20], [-1.57, 0.06]), 'Single-call cold-start giant whip, 2.30 m Kovacs transfer, rigid Bar 2 regrasp, and 720° double backflip + 360° twist to deep-knee V-salute.'),
    _ext('ladder', 'apparatus', 'Inverted 4-Limb Ladder Climb', 'Inverted Ladder', 'g1_ladder_scene.xml', ([-1.05, 0.16], [-1.57, 0.05]), 'Periodic 8-phase upside-down ascent up an 11-rung 79.7° steep ladder with asymmetric heel-hook and palm-hook force cones, C¹-tiled across 4 cycles.', npz='packet.npz'),
    _ext('halfpipe', 'apparatus', '360° Vertical Loop & Gap Backflip', '360° Loop-the-Loop', 'halfpipe_arena.xml', ([-1.22, 0.22], [-1.57, 0.04]), 'Wheeled quadruped accelerates into a 3.30 m vertical helical loop, drives completely inverted under 72 N apex normal load, then launches into a 2.71 m gap 360° backflip.', robots=['l2w'], robotLabel='L2-W', badge='L2-W'),
    _ext('poles', 'parkour', 'Plum-Blossom Poles Parkour', 'Plum-Blossom Poles', 'poles_arena.xml', ([-1.15, 0.22], [-1.57, 0.06]), 'High-altitude Meihuazhuang course across 4 staggered 32 cm cylindrical poles with strict circular CoP containment, a mid-course pole-to-pole 360° backflip, and a 360°/180° twisting dismount.'),
    _ext('tosscatch', 'multibody', 'Coupled G1 + Beni 1080° Toss & Catch', '1080° Toss & Catch', 'tosscatch_arena.xml', ([-1.05, 0.16], [-1.57, 0.05]), "Single coupled multi-robot NLP enforcing exact Newton's 3rd-law palm forces: G1 launches 1.68 kg Open-Beni 2.82 m high for a 1080° triple backflip, tracks the arc, and cushions the catch.", robots=['g1', 'beni'], robotLabel='Unitree G1 + Open-Beni', badge='G1 + Beni'),
    _ext('spiderman', 'apparatus', 'Spider-Man Web-Swing & Hero Landing', 'Spider-Man Swing', 'spiderman_arena.xml', ([-1.18, 0.18], [-1.57, 0.05]), 'Rooftop leap into a unilateral taut-cable spider-web pendulum swing, explosive aerial backflip release, and iconic three-point fist-on-ground superhero landing.'),
    _ext('hookladder', 'multibody', 'Firefighter Hook-Ladder Tower Climb', 'Hook-Ladder Tower', 'hookladder_arena.xml', ([-1.05, 0.16], [-1.57, 0.05]), 'Authentic firefighter Pompier scaling-ladder ascent: G1 climbs rung-by-rung, straddles each windowsill with zero artificial rails, hoists the 2.8 kg ladder hand-over-hand to the next story, and side-mounts C¹-continuously across 3 floors.', robotLabel='Unitree G1 + Scaling Ladder', badge='G1 + Ladder'),
    _ext('trapeze', 'multibody', 'Dual-G1 Flying Trapeze Aerial Catch', 'Flying Trapeze', 'trapeze_arena.xml', ([-1.22, 0.16], [-1.57, 0.04]), "Coupled 58-DoF two-humanoid circus flying trapeze: Flyer G1 swings off the pedestal into a 360° frontflip, meets inverted Catcher G1 wrist-to-wrist with exact Newton's 3rd law for a 70 kg big swing, then launches into a 360° flyaway backflip to stick the landing.", robotLabel='Dual Unitree G1 (Flyer + Catcher)', badge='2× G1'),
    _ext('diving', 'apparatus', '10 m Platform 5355B Fancy Dive', '10 m Platform Dive', 'diving_arena.xml', ([-1.15, 0.16], [-1.57, 0.04]), 'Olympic 10 m concrete platform dive: G1 launches off the edge into 4.95 full 3D somersault + twist revolutions with tight mid-air tuck, then opens into a razor-straight locked-arms vertical head-first rip entry into the pool.'),
    _ext('wallflip', 'parkour', 'Parkour Run-Up Wall-Kick Backflip', 'Wall-Kick Backflip', 'wallflip_arena.xml', ([-1.15, 0.18], [-1.57, 0.05]), 'Parkour 2-step running approach with natural contralateral arm swing, explosive 1.24 m vertical wall plant under an 8-sided 3D friction cone, full 360° backflip away from the wall, and clean standing absorb.'),
    _ext('webster', 'parkour', 'In-Place Webster to Superhero Landing', 'Webster Frontflip', 'webster_arena.xml', ([-1.12, 0.18], [-1.57, 0.05]), 'Pure sagittal in-place single-leg Webster frontflip with zero torso twist: G1 swings its right leg forward to load, then whips it explosively backward into a 360° frontflip and 3-point fist-on-mat superhero landing.'),
    _ext('thomas', 'apparatus', 'Continuous Gymnastics Thomas Flair', 'Thomas Flair', 'thomas_arena.xml', ([-0.85, 0.34], [-1.57, 0.55]), 'Smooth C¹-periodic 4-phase gymnastics Thomas Flair tiled continuously across 3 full 360° revolutions (1080°): rhythmic dual-hand and single-hand palm support with wide-straddled legs clearing the mat throughout.'),
    _ext('wallbounce', 'parkour', 'Parkour Chimney Wall-to-Wall Bounce', 'Wall-to-Wall Bounce', 'wallbounce_arena.xml', ([-1.15, 0.14], [-1.57, 0.04]), 'Authentic urban chimney wall-bounce up a 1.56 m alley: G1 faces each wall cleanly on arrival with dual-palm and alternating-foot catch, releases hands to drive four alternating 180° mid-air turns across the alley, and vaults cleanly onto the 2.38 m rooftop.'),
    _ext('climb', 'parkour', 'Overhanging Bouldering & Dyno Climb', 'Bouldering & Dyno', 'climb_arena.xml', ([-0.82, 0.18], [-1.57, 0.05]), 'Sport bouldering on an 8° overhanging climbing wall: G1 executes four technical 3-limb hold transfers with realistic jug and foothold cones, then coils for an all-limbs-off mid-air dyno leap to catch the 2.74 m gold top-out jugs.'),
    _ext('vault', 'parkour', 'PUBG Multi-Height Wall Vaulting', 'Multi-Height Vault', 'vault_arena.xml', ([-1.18, 0.18], [-1.57, 0.05]), 'Non-stop 3-wall parkour sprint and vaulting course (8 alternating running strides, 2.60 m wall spacing): 0.58 m waist-high wall via one-hand hips-high speed vault, 0.88 m chest-high wall via upright two-hand + foot step-vault, and 1.36 m over-head high wall via low-pelvis ledge grab, vertical front-wall kick climb, mantle pull-up, and top-of-wall step-over.'),
]

def _extract_geoms(xml_path, body_name=None):
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    tmap = {int(mujoco.mjtGeom.mjGEOM_BOX): 'box', int(mujoco.mjtGeom.mjGEOM_CYLINDER): 'cyl', int(mujoco.mjtGeom.mjGEOM_CAPSULE): 'cap', int(mujoco.mjtGeom.mjGEOM_SPHERE): 'sph'}
    if body_name is not None:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if bid < 0: return []
        target_bodies, d = {bid}, None
    else:
        d = mujoco.MjData(m); mujoco.mj_forward(m, d); target_bodies = set()
        for b in range(m.nbody):
            cur, dyn = b, False
            while cur > 0:
                if m.body_jntnum[cur] > 0: dyn = True; break
                cur = int(m.body_parentid[cur])
            if not dyn: target_bodies.add(b)
    props, floor_z, bmin, bmax, q_buf = [], 0.0, np.full(3, np.inf), np.full(3, -np.inf), np.zeros(4)
    for g in range(m.ngeom):
        if int(m.geom_bodyid[g]) not in target_bodies: continue
        gt = int(m.geom_type[g])
        if body_name is None and gt == int(mujoco.mjtGeom.mjGEOM_PLANE): floor_z = float(d.geom_xpos[g][2]); continue
        if m.geom_group[g] == 3 or gt not in tmap: continue
        mid = int(m.geom_matid[g]); rgba = m.mat_rgba[mid] if mid >= 0 else m.geom_rgba[g]
        if float(rgba[3]) <= 0.01: continue
        tcode, sz = tmap[gt], m.geom_size[g]; s_out = [round(float(sz[i]), 4) for i in range(1 if tcode == 'sph' else 2 if tcode in ('cyl', 'cap') else 3)]
        if body_name is None: pos = d.geom_xpos[g]; mujoco.mju_mat2Quat(q_buf, d.geom_xmat[g].ravel()); quat_v = q_buf; spec, shin = (float(m.mat_specular[mid]), float(m.mat_shininess[mid])) if mid >= 0 else (0.15, 0.35)
        else: pos, quat_v = m.geom_pos[g], m.geom_quat[g]; spec, shin = (float(m.mat_specular[mid]), float(m.mat_shininess[mid])) if mid >= 0 else (0.25, 0.45)
        props.append(dict(t=tcode, p=[round(float(x), 4) for x in pos], q=[round(float(x), 5) for x in quat_v], s=s_out, c=_hex(rgba[:3]),
                          a=round(float(rgba[3]), 2), m=round(min(0.65, 0.55 * spec), 2), r=round(max(0.18, 0.72 - 0.50 * shin), 2)))
        if body_name is None and not (m.geom(g).name or '').lower().startswith('guy_'):
            ext = sz if tcode == 'box' else np.full(3, float(sz[0]) if tcode == 'sph' else float(sz[0] + sz[1]))
            bmin, bmax = np.minimum(bmin, pos - ext), np.maximum(bmax, pos + ext)
    return props if body_name is not None else (props, round(floor_z, 4), [bmin.tolist(), bmax.tolist()] if np.all(np.isfinite(bmin)) else None)

def _resample_actor(t_src, xyz, quat_wxyz, joints, fps):
    t0, t1 = float(t_src[0]), float(t_src[-1]); t_out = np.linspace(t0, t1, max(2, int(round(max(0.0, t1 - t0) * fps)) + 1))
    ih = np.clip(np.searchsorted(t_src, t_out, side='right'), 1, len(t_src) - 1); il = ih - 1
    al = np.clip((t_out - t_src[il]) / np.maximum(t_src[ih] - t_src[il], 1e-12), 0.0, 1.0)[:, None]
    q0, q1 = quat_wxyz[il], quat_wxyz[ih]; q1 = np.where(np.sum(q0 * q1, axis=1, keepdims=True) < 0, -q1, q1)
    qo = (1 - al) * q0 + al * q1; qo /= np.maximum(np.linalg.norm(qo, axis=1, keepdims=True), 1e-12)
    return t_out, (1 - al) * xyz[il] + al * xyz[ih], qo, (1 - al) * joints[il] + al * joints[ih]

def _quantize_ext(xyz, quat_wxyz, joints, tag):
    max_abs = float(np.max(np.abs(xyz))) if xyz.size else 0.0
    ps = UNITS['position'] if max_abs <= 7.8 else max(1, int(30000.0 / max_abs))
    return _pack_vis(xyz, quat_wxyz, joints, ps, tag, 'Extension'), ps

def _first_num(d, *keys):
    for k in keys:
        if (v := d.get(k)) is not None:
            return float(v)
    return None

def _ext_metrics(ext_id, rec):
    sol, aud = rec.get('solver', {}), rec.get('audit_250hz', {}); g = lambda k, d=0: aud.get(k, d); head = [['Cold-start IPOPT', f"{sol.get('iters', '—')} iters"]]
    if ext_id == 'tosscatch':
        return head + [['Base residual (G1 / Beni)', f"{g('g1_max_base_wrench_mg'):.4f} / {g('beni_max_base_wrench_mg'):.4f} mg"], ['Peak torque (G1 / Beni)', f"{g('g1_max_tau_ratio'):.2f}× / {g('beni_max_tau_ratio'):.2f}×"],
                       ['Beni triple flip · apex', f"{g('beni_unwrapped_pitch_total_deg'):.0f}° · {g('beni_peak_z_m'):.2f} m"], ['Newton 3rd-law error', f"{g('newton_3rd_law_max_res_n'):.1f} N"], ['Cradle drift', f"{g('max_cradle_drift_mm'):.2f} mm"]]
    if ext_id == 'hookladder':
        return head + [['Base residual (G1 / Lad)', f"{g('g1_max_base_wrench_mg'):.3f} / {g('lad_max_base_wrench_mg'):.3f} mg"], ['Peak torque · PMSM', f"{g('g1_max_tau_ratio'):.2f}× · {g('g1_max_pmsm_ratio'):.2f}×"],
                       ['Newton 3rd-law error', f"{g('newton_3rd_law_max_res_n'):.1f} N"], ['Hoist grip drift', f"{g('max_hoist_grip_drift_mm'):.2f} mm"], ['Hoist force · 3-floor climb', f"{g('peak_hoist_force_total_n'):.0f} N · +{g('total_climb_m', 4.32):.2f} m"]]
    if ext_id == 'trapeze':
        return head + [['Base residual (Fly / Cat)', f"{g('flyer_max_base_wrench_mg'):.3f} / {g('catcher_max_base_wrench_mg'):.3f} mg"], ['Peak torque (Fly / Cat)', f"{g('flyer_max_tau_ratio'):.2f}× · {g('catcher_max_tau_ratio'):.2f}×"],
                       ['Peak PMSM · 3rd-law err', f"{g('max_pmsm_ratio'):.2f}× · {g('newton_3rd_law_max_res_n'):.1f} N"], ['Mid-air catch drift', f"{g('max_catch_grip_drift_mm'):.2f} mm"], ['70 kg catch · span', f"{g('peak_catch_force_n'):.0f} N · {g('flyer_horizontal_span_m', 9.5):.2f} m"]]
    env_pen = _first_num(aud, 'max_mujoco_env_pen_mm', 'max_env_pen_mm', 'max_mujoco_tower_pen_mm', 'max_mujoco_floor_pen_mm', 'max_mujoco_bar_pen_mm', 'mujoco_max_pen_mm', 'max_mujoco_pen_mm')
    self_pen = _first_num(aud, 'max_mujoco_self_pen_mm', 'max_self_pen_mm')
    if env_pen is not None and self_pen is not None:
        clr = ['MuJoCo pen (env / self)', f"{env_pen:.1f} / {self_pen:.1f} mm"]
    elif env_pen is not None:
        clr = ['MuJoCo env pen', f"{env_pen:.2f} mm"]
    elif self_pen is not None:
        clr = ['MuJoCo self pen', f"{self_pen:.2f} mm"]
    elif (mc := _first_num(aud, 'min_body_clear_mm', 'min_self_clear_mm')) is not None:
        clr = ['Min body clearance', f"{mc:.1f} mm"]
    else:
        clr = ['MuJoCo pen (env / self)', '—']
    extras = {
        'halfpipe': ['Apex centrifugal Fn', f"{g('min_apex_total_fn_n'):.0f} N ({g('apex_speed_m_s'):.1f} m/s)"], 'poles': ['Max pole CoP radius', f"{1000 * g('max_pole_cop_radius_m'):.0f} / {1000 * g('pole_cap_radius_m', 0.16):.0f} mm"],
        'twinbar': ['Peak height · Bar 2 catch', f"{g('max_pelvis_z_m'):.2f} m · {g('max_grip_pos_err_mm'):.1f} mm"], 'ladder': ['Contact drift · cycles', f"{g('max_contact_pos_err_mm'):.2f} mm · {rec.get('tile', 4)}× tiled"],
        'spiderman': ['Web tension · peak z', f"{g('max_web_tension_n'):.0f} N · {g('max_pelvis_z_m'):.2f} m"], 'diving': ['10 m spin · entry tilt', f"{g('total_3d_revolutions'):.2f} rev ({g('twist_revolutions'):.2f} tw) · {g('entry_vertical_tilt_deg'):.1f}°"],
        'wallflip': ['2-step run · Wall Fn', f"{g('approach_arm_swing_deg', 72):.0f}° swing · {g('peak_wall_normal_force_n'):.0f} N"], 'webster': ['In-place · Hero fist', f"{g('max_takeoff_waist_yaw_deg', 0):.1f}° yaw · {g('peak_hero_fist_force_n', 0):.0f} N"],
        'thomas': ['Flair revs · min foot z', f"{g('total_flair_revolutions'):.2f} rev · {g('min_foot_z_m'):.2f} m"], 'wallbounce': ['4× wall kicks · rooftop', f"{g('peak_wall_normal_force_n'):.0f} N · +{g('rooftop_height_m', 2.38):.2f} m"],
        'climb': ['8° overhang · dyno top', f"{g('top_hold_z_m', 2.74):.2f} m · {g('dyno_air_time_s', 0):.2f} s air"], 'vault': ['Parkour run + 3 walls', f"{g('n_run_strides', 8):.0f} strides · 0.58 / 0.88 / 1.36 m"],
    }
    return head + [['Base residual', f"{g('max_base_wrench_mg'):.3f} mg"], ['Peak torque', f"{g('max_tau_ratio'):.2f}×"], ['Peak PMSM', f"{g('max_pmsm_ratio'):.2f}×"], clr] + ([extras[ext_id]] if ext_id in extras else [])

def _ext_tn(ext_root: Path, src: Path, sp: dict, phases_out: list):
    """Torque-speed (T-N) envelope packet for the primary robot, from the task's 250 Hz packet.npz."""
    pkt_p = next((p for p in (src / 'packet.npz', ext_root.parent / 'benchmarks' / 'runs' / sp['domain'] / sp['id'] / 'packet.npz') if p.is_file()), None)
    if pkt_p is None: return None
    with np.load(pkt_p, allow_pickle=False) as pz:
        if not {'time_s', 'joint_names', 'joint_torque_ff', 'joint_velocity'}.issubset(pz.files): return None
        rob_t = _cached_robot(sp['robots'][0]); pjn = [str(x) for x in pz['joint_names']]
        idx_j = [i for i, n in enumerate(pjn) if n in rob_t.names]
        if not idx_j: return None
        jn_use = [pjn[i] for i in idx_j]; r_idx = [rob_t.names.index(n) for n in jn_use]
        t_p, tau_p, vel_p = np.asarray(pz['time_s'], float), np.asarray(pz['joint_torque_ff'], float)[:, idx_j], np.asarray(pz['joint_velocity'], float)[:, idx_j]
    fps_p = round(1.0 / max(float(np.median(np.diff(t_p))) if len(t_p) > 1 else 0.02, 1e-6), 2)
    if fps_p > 60.0:
        step = max(1, int(round(fps_p / FPS))); t_p, tau_p, vel_p = t_p[::step], tau_p[::step], vel_p[::step]
        fps_p = round(1.0 / max(float(np.median(np.diff(t_p))), 1e-6), 2) if len(t_p) > 1 else float(FPS)
    lim, knee = unified_tn_defaults()
    raw = js(pack_tn(jn_use, tau_p, vel_p, np.asarray(rob_t.tau_max, float)[r_idx], np.asarray(rob_t.w_max, float)[r_idx], fps_p, phases=phases_out, lim=lim, knee=knee, who=sp['robotLabel'])).encode()
    return f"extensions/tn_{sp['id']}_{asset(raw)[:10]}.js", ('(SiteData.tn=SiteData.tn||{})[' + js('ext:' + sp['id']) + ']=' + raw.decode() + ';\n').encode()

def _build_one_ext(ext_root: Path, sp: dict):
    src = next((ext_root / c for c in sp['dirs'] if (ext_root / c / 'receipt.json').is_file()), None)
    if src is None: return None
    rec = json.loads((src / 'receipt.json').read_text()); sol = rec.get('solver', {}); xml_p, npz_p = src / sp['xml'], src / sp['npz']
    if not xml_p.is_file() or not npz_p.is_file(): return None
    from anytask.registry import TASKS
    meta = TASKS[sp['id']]
    z = np.load(npz_p, allow_pickle=True); props, floor_z, prop_bounds = _extract_geoms(xml_p)
    ts = np.asarray(z[meta.time_key], float)
    raw_actors = [(rb, ts, Q[:, :3], Q[:, [6, 3, 4, 5]], Q[:, 7:])
                  for rb, _, qk in meta.actor_specs for Q in (np.asarray(z[qk], float),)]
    fps = 100 if any(len(ts) >= 2 and len(jts) > (s50 := max(1, int(round((1 / FPS) / max(float(ts[-1] - ts[0]) / max(1, len(ts) - 1), 1e-6))))) and float(np.max(np.abs(jts[s50:] - jts[:-s50]))) > 2.4 for _, ts, _, _, jts in raw_actors) else FPS
    actors_out, duration, trail_pts = [], 0.0, []
    for rob, ts, xyz, qw, jts in raw_actors:
        t_rs, p_rs, q_rs, j_rs = _resample_actor(ts, xyz, qw, jts, fps); packed, ps = _quantize_ext(p_rs, q_rs, j_rs, f"{sp['id']}:{rob}")
        duration = max(duration, float(t_rs[-1] - t_rs[0])); actors_out.append(dict(robot=rob, frames=len(t_rs), joints=int(j_rs.shape[1]), posScale=ps, b64=b64(packed)))
        pts = [[round(float(v), 3) for v in row] for row in p_rs[::max(1, len(p_rs) // 140)]]
        if len(p_rs) > 1: pts.append([round(float(v), 3) for v in p_rs[-1]])
        trail_pts.append(pts)
    phases_out, pdur = [], sol.get('phase_durations', {})
    if sp['id'] == 'ladder':
        t_cur = 0.0
        for cyc in range(int(rec.get('tile', 4))):
            for pn, dp in pdur.items(): phases_out.append(dict(name=f"Cycle {cyc + 1} · {pn.replace('_', ' ').strip()}", t0=round(t_cur, 3), t1=round(t_cur + float(dp), 3))); t_cur += float(dp)
    elif 'phase_edges' in z.files and pdur:
        edges, pnames = np.asarray(z['phase_edges'], float), list(pdur.keys()); n_seg, n_cyc = len(edges) - 1, len(pnames)
        for pi in range(n_seg):
            rn = pnames[pi % n_cyc].replace('_', ' '); lbl = 'Floor' if sp['id'] == 'hookladder' else 'Cycle'
            phases_out.append(dict(name=f"{lbl} {pi // n_cyc + 1} · {rn}" if n_seg > n_cyc else rn, t0=round(float(edges[pi]), 3), t1=round(float(edges[pi + 1]), 3)))
    tether_out = None
    if {'web_active', 'web_anchor', 'web_hand_pos'}.issubset(z.files):
        ts = np.asarray(z['t'], float); idx = np.clip(np.searchsorted(ts, np.linspace(ts[0], ts[-1], actors_out[0]['frames']), side='left'), 0, len(ts) - 1)
        tether_out = dict(anchor=[round(float(x), 4) for x in np.asarray(z['web_anchor'], float).ravel()[:3]],
                          active=[int(bool(x)) for x in np.asarray(z['web_active'])[idx]], hand=[[round(float(v), 3) for v in row] for row in np.asarray(z['web_hand_pos'], float)[idx]])
    moving_props = []
    for bname, k_npz in meta.props:
        if k_npz in z.files and (pg := _extract_geoms(xml_p, bname)):
            Qp = np.asarray(z[k_npz], float)
            _, pl, ql, _ = _resample_actor(ts, Qp[:, :3], Qp[:, [6, 3, 4, 5]], np.zeros((len(ts), 0)), fps)
            lp, lps = _quantize_ext(pl, ql, np.zeros((len(pl), 0)), f"{sp['id']}:{bname}")
            moving_props.append(dict(name=bname, geoms=pg, frames=len(pl), joints=0, posScale=lps, b64=b64(lp)))
    tn_out = _ext_tn(ext_root, src, sp, phases_out)
    payload = dict(id=sp['id'], fps=fps, duration=round(duration, 4), floorZ=floor_z, propBounds=prop_bounds, props=props, movingProps=moving_props, actors=actors_out, trails=trail_pts, phases=phases_out, tether=tether_out)
    raw_js = ('SiteData.extData[' + js(sp['id']) + ']=' + js(payload) + ';\n').encode(); ext_path = f"extensions/{sp['id']}_{asset(raw_js)[:10]}.js"
    item = {k: sp[k] for k in ('id', 'domain', 'title', 'short', 'robots', 'robotLabel', 'badge', 'summary', 'cameras', 'codeUrl')}
    mdir = ext_root.parent / 'mimic' / sp['id']
    mimic_ev = json.loads((mdir / 'mimic_eval.json').read_text()) if (mdir / 'mimic_eval.json').is_file() else None
    if mimic_ev and mimic_ev.get('steps') is not None and mimic_ev.get('dt_s'):
        surv = float(mimic_ev['steps']) * float(mimic_ev['dt_s'])
        comp = float(mimic_ev['completion_pct']) / 100.0 if mimic_ev.get('completion_pct') is not None else min(1.0, surv / max(duration, 1e-6))
        mimic_ev = {**mimic_ev, 'survivedS': round(surv, 2), 'completion': round(comp, 4)}
    live_files, wdir = {}, mdir / 'web_mimic'
    cpu_ev = json.loads((wdir / 'cpu_eval.json').read_text()) if (wdir / 'cpu_eval.json').is_file() else None
    mimic_live_info = None
    # Strict 100% pass gate: only policies whose CPU FP32 ONNX closed loop tracks the full reference ship live.
    if all((wdir / f).is_file() for f in ('policy.onnx', 'policy_spec.json', 'scene.xml')) and isinstance(cpu_ev, dict) and cpu_ev.get('tracked_full') is True:
        gz_b = gzip.compress((wdir / 'policy.onnx').read_bytes(), 9, mtime=0)
        spec = json.loads((wdir / 'policy_spec.json').read_text())
        if not isinstance(spec.get('hist'), int) or spec['hist'] < 1: raise ValueError(f"{wdir / 'policy_spec.json'}: no 'hist' (stale pack); re-export with anytask/mimic/export_web.py")
        meta_b = js(dict(spec=spec, xml=(wdir / 'scene.xml').read_text())).encode()
        base = f"live/mimic/{sp['id']}/"; live_files = {base + 'meta.json': meta_b, base + 'policy.onnx.gz': gz_b}
        mimic_live_info = dict(base=base, mb=round((len(gz_b) + len(meta_b)) / 1e6, 2), onnx='fp32', cpuEval=cpu_ev)
    telem = sol.get('telemetry') if isinstance(sol.get('telemetry'), dict) else {}
    n_custom = telem.get('n_custom_constraints', sol.get('n_custom_constraints', rec.get('n_custom_constraints')))
    is_unified = rec.get('unified', sol.get('unified'))
    item.update(duration=round(duration, 2), metrics=_ext_metrics(sp['id'], rec), script=ext_path, mimic=mimic_ev, mimicEval=mimic_ev, mimicLive=mimic_live_info)
    if is_unified is not None: item['unified'] = bool(is_unified)
    if n_custom is not None: item['customConstraints'] = int(n_custom)
    if tn_out is not None: item['tn'] = tn_out[0]
    return ext_path, raw_js, tn_out, live_files, item

def bench_inputs(ext_root: Path | None):
    if not ext_root: return []
    out = [p for sp in EXT_SPECS for p in (
        ext_root.parent / 'mimic' / sp['id'] / 'mimic_eval.json',
        ext_root.parent / 'mimic' / sp['id'] / 'web_mimic' / 'policy.onnx',
        ext_root.parent / 'mimic' / sp['id'] / 'web_mimic' / 'policy_spec.json',
        ext_root.parent / 'mimic' / sp['id'] / 'web_mimic' / 'cpu_eval.json',
    )]
    bd = ext_root.parent / 'benchmarks'
    return out + (sorted(bd.glob('*.json')) if bd.is_dir() else [])

def collect_anytask_meta(ext_root: Path | None, items: list):
    """Domain grouping plus optional Stage-2 BlinkMimic 2 (SuperMimic-based Differentiable World-Model BPTT) benchmarks (picked up automatically once outputs/anytask/benchmarks exists)."""
    doms = [dict(d, count=sum(i['domain'] == d['id'] for i in items)) for d in DOMAINS]
    bd = ext_root.parent / 'benchmarks' if ext_root else None
    bench = {f.stem: json.loads(f.read_text()) for f in sorted(bd.glob('*.json'))} if bd and bd.is_dir() else {}
    evals = [i for i in items if i.get('mimicEval')]
    passed = sum(1 for i in evals if i['mimicEval'].get('tracked_full'))
    live_cnt = sum(1 for i in items if i.get('mimicLive'))
    return dict(domains=doms, bench=bench or None, mimicCount=len(evals), mimicPassed=passed, mimicLiveCount=live_cnt, mimicFinal=passed >= len(items) and len(items) > 0,
                benchUrl='https://github.com/fan-ziqi/anymotion/blob/main/anytask/BENCHMARK.md' if (ROOT / 'anytask/BENCHMARK.md').is_file() else None,
                codeUrl='https://github.com/fan-ziqi/anymotion/tree/main/anytask')

def collect_anytask(ext_root: Path | None):
    if not ext_root or not ext_root.is_dir(): return {}, []
    files, items = {}, []
    with ThreadPoolExecutor(max_workers=min(len(EXT_SPECS), 8)) as ex:
        for res in ex.map(lambda sp: _build_one_ext(ext_root, sp), EXT_SPECS):
            if res is not None:
                p, raw, tn_out, live_files, item = res; files[p] = raw; items.append(item)
                if tn_out is not None: files[tn_out[0]] = tn_out[1]
                if live_files: files.update(live_files)
    return files, items
