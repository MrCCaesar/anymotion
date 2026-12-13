"""Pillar 2 (AnyFlip) portal data builder: 8-robot meshes, 489 TO packets, and live WASM/ONNX bundles."""
from __future__ import annotations
import base64, gzip, hashlib, io, json, os, re, sys, tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
UNITS, FPS, CREASE_DEG = {'position': 4000, 'quaternion': 32767, 'angle': 10000}, 50, 35.0
OK = ('Solve_Succeeded', 'Solved_To_Acceptable_Level')
DISPLAY = {'l2w': 'L2-W', 'as2w': 'As2-W', 'as2': 'As2', 'l2': 'L2', 'beni': 'Beni', 'tron2_wf': 'TRON 2-WF', 'tron2_sf': 'TRON 2-SF', 'g1': 'G1'}
_TEX_ATTRS = ('file', 'filegrid', 'fileright', 'fileleft', 'fileup', 'filedown', 'filefront', 'fileback')
js = lambda v: json.dumps(v, ensure_ascii=True, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
b64 = lambda data: base64.b64encode(data).decode('ascii')
asset = lambda packed: hashlib.sha256(packed).hexdigest()[:20]
tile = lambda m: m['direction'] if m['action'] == 'pitch' else m['action']
_hex = lambda rgb: '#' + ''.join(f'{int(round(255 * float(np.clip(c, 0, 1)))):02x}' for c in rgb)

def _morphology(cfg):
    ee_n, has_w = len(cfg.get('end_effectors', [])), bool(cfg.get('continuous'))
    if len(cfg.get('joints', [])) > 16: return 'humanoid'
    if ee_n == 4: return 'quad_wheel' if has_w else 'quad_point'
    if ee_n == 2: return 'biped_wheel' if has_w else ('biped_sole' if any(e.get('kind') in ('foot', 'line') for e in cfg.get('end_effectors', [])) else 'biped_point')
    return 'humanoid'

def creased_mesh(verts, faces):
    p = verts[faces]; fn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]); un = fn / np.maximum(np.linalg.norm(fn, axis=1), 1e-20)[:, None]
    corners, order = faces.size, np.argsort(faces.ravel(), kind='stable'); sv, sf = faces.ravel()[order], np.repeat(np.arange(len(faces)), 3)[order]
    _, start, count = np.unique(sv, return_index=True, return_counts=True); k = np.repeat(count, count); me = np.repeat(np.arange(corners), k)
    partner = np.repeat(np.repeat(start, count), k) + np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
    keep = np.einsum('ij,ij->i', un[sf[me]], un[sf[partner]]) > np.cos(np.radians(CREASE_DEG)); me, partner = me[keep], partner[keep]
    n = np.stack([np.bincount(me, weights=fn[sf[partner], a], minlength=corners) for a in range(3)], 1)
    n = np.clip(np.round(127 * n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]), -127, 127).astype(np.int64)
    _, first, inverse = np.unique(sv * (1 << 24) + ((n[:, 0] + 128) << 16) + ((n[:, 1] + 128) << 8) + (n[:, 2] + 128), return_index=True, return_inverse=True)
    new = np.empty(corners, np.int64); new[order] = inverse
    return verts[sv[first]], n[first].astype(np.int8), new.reshape(-1, 3), sv[first]

def decimate_mesh(verts, faces, target_faces=0):
    if not target_faces or target_faces <= 0 or len(faces) <= target_faces: return verts, faces
    import fast_simplification
    _, first, inv = np.unique(np.round(verts * 1e6).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    wv, wf = verts[first].astype(np.float32), inv[faces].astype(np.int32)
    wf = wf[(wf[:, 0] != wf[:, 1]) & (wf[:, 1] != wf[:, 2]) & (wf[:, 2] != wf[:, 0])]
    if len(wf) <= target_faces: return wv.astype(float), wf.astype(np.int64)
    sv, sf = fast_simplification.simplify(wv, wf, target_reduction=float(np.clip(1.0 - target_faces / len(wf), 0.05, 0.90)), agg=5, preserve_border=True)
    return (sv.astype(float), sf.astype(np.int64)) if len(sf) >= 24 else (verts, faces)

def pack_mesh(verts, faces, target_faces=0, uv=None, face_uv=None):
    if uv is not None:
        _, first, inv = np.unique((faces.astype(np.int64) * (len(uv) + 1) + face_uv).ravel(), return_index=True, return_inverse=True)
        verts, uv, faces = verts[faces.ravel()[first]], uv[face_uv.ravel()[first]], inv.reshape(-1, 3)
    else: verts, faces = decimate_mesh(verts, faces, target_faces)
    v, n, f, src = creased_mesh(verts, faces); lo, hi = v.min(0), v.max(0); center, scale = (lo + hi) / 2, float((hi - lo).max() / 2) or 1.0
    q = np.round((v - center) / scale * 32767).astype('<i2').view(np.uint8).reshape(-1, 2)
    d = np.diff(f.ravel(), prepend=0); u = ((d << 1) ^ (d >> 63)).astype('<u4'); z = u.view(np.uint8).reshape(-1, 4)
    wide = bool(len(v) >= 65536 or int(u.max()) >= 65536)
    data = q[:, 0].tobytes() + q[:, 1].tobytes() + n.tobytes() + b''.join(z[:, b].tobytes() for b in range(4 if wide else 2))
    meta = dict(vertices=len(v), faces=len(f), center=center.tolist(), scale=scale, wide=wide)
    if uv is not None:
        t = uv[src].astype(float); tlo, span = t.min(0), np.maximum(np.ptp(t, 0), 1e-9)
        tq = np.round((t - tlo) / span * 65535).astype('<u2').view(np.uint8).reshape(-1, 2, 2)
        data += b''.join(tq[:, c, b].tobytes() for c in range(2) for b in range(2)); meta['uv'] = [*tlo.tolist(), *span.tolist()]
    return data, meta

def _texture_uri(m, tex):
    from PIL import Image
    w, h, c = int(m.tex_width[tex]), int(m.tex_height[tex]), int(m.tex_nchannel[tex]); buf = io.BytesIO()
    Image.fromarray(np.asarray(m.tex_data[m.tex_adr[tex]:m.tex_adr[tex] + w * h * c], np.uint8).reshape(h, w, c)[..., :3]).save(buf, format='JPEG', quality=86)
    return 'data:image/jpeg;base64,' + b64(buf.getvalue())

def _geom_color(m, g):
    mat = int(m.geom_matid[g])
    if mat >= 0:
        tex = int(np.atleast_1d(m.mat_texid[mat])[1 if np.ndim(m.mat_texid) > 1 else 0])
        if tex >= 0:
            adr, n = int(m.tex_adr[tex]), int(m.tex_width[tex] * m.tex_height[tex] * m.tex_nchannel[tex])
            rgb = np.asarray(m.tex_data[adr:adr + n], float).reshape(-1, int(m.tex_nchannel[tex]))[:, :3].mean(0) / 255 * m.mat_rgba[mat, :3]
        else: rgb = m.mat_rgba[mat, :3]
    else:
        if np.allclose(m.geom_rgba[g], 0.5): return None
        rgb = m.geom_rgba[g, :3]
    return _hex(rgb)

def build_model(cfg, dec_faces=0):
    import mujoco
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    from anyflip import load_robot
    m = mujoco.MjModel.from_xml_path(str(ROOT / cfg['mjcf'])); bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
    base = next(b for b in range(1, m.nbody) if bname(b) == cfg['base_link'])
    order, depth, links, joints, meshes, data, packed, textures = cfg['joints'], {base: 0}, [], [], [], bytearray(), {}, {}
    for b in range(base, m.nbody):
        if b != base: depth[b] = depth[m.body_parentid[b]] + 1
        jn = [j for j in range(m.njnt) if m.jnt_bodyid[j] == b and m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE]
        if len(jn) > 1 or any(m.jnt_pos[j].any() for j in jn): raise ValueError(f'Unsupported joint layout on {bname(b)}')
        leaf = not np.any(m.body_parentid[b + 1:] == b)
        material = 'wheel' if (leaf and jn and not m.jnt_limited[jn[0]]) else ('axle' if depth[b] == 1 else 'body')
        visuals, seen = [], set()
        for g in np.flatnonzero((m.geom_bodyid == b) & (m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (m.geom_contype == 0) & (m.geom_conaffinity == 0)):
            key = (int(m.geom_dataid[g]), *np.round(m.geom_pos[g], 6), *np.round(m.geom_quat[g], 6))
            if key in seen: continue
            seen.add(key); mid = int(m.geom_dataid[g])
            v0, nv, f0, nf = m.mesh_vertadr[mid], m.mesh_vertnum[mid], m.mesh_faceadr[mid], m.mesh_facenum[mid]
            verts, faces = m.mesh_vert[v0:v0 + nv].astype(float), m.mesh_face[f0:f0 + nf].astype(np.int64)
            digest = hashlib.sha256(verts.astype('<f4').tobytes() + faces.astype('<u4').tobytes()).hexdigest()
            mat = int(m.geom_matid[g]); roles = np.atleast_1d(m.mat_texid[mat]) if mat >= 0 else np.array([-1])
            tc_adr, tc_n = int(m.mesh_texcoordadr[mid]), int(m.mesh_texcoordnum[mid])
            textured = (mat >= 0 and len(roles) > 1 and int(roles[1]) >= 0) and tc_n > 0
            if textured: digest += ':uv'
            if digest not in packed:
                blob, meta = (pack_mesh(verts, faces, dec_faces, uv=m.mesh_texcoord[tc_adr:tc_adr + tc_n].astype(float), face_uv=m.mesh_facetexcoord[f0:f0 + nf].astype(np.int64)) if textured else pack_mesh(verts, faces, dec_faces))
                packed[digest] = len(meshes); meshes.append(dict(offset=len(data), size=len(blob), **meta)); data.extend(blob)
            vis = dict(mesh=packed[digest], xyz=m.geom_pos[g].tolist(), quat=m.geom_quat[g].tolist())
            if textured:
                for role, k_ in ((1, 'map'), (7, 'emissiveMap')):
                    if len(roles) > role and int(roles[role]) >= 0: tid = int(roles[role]); textures.setdefault(tid, _texture_uri(m, tid)); vis[k_] = str(tid)
                vis['color'] = _hex(m.mat_rgba[mat, :3])
            elif col := _geom_color(m, g): vis['color'] = col
            visuals.append(vis)
        links.append(dict(name=b - base, material=material, visuals=visuals))
        if b != base:
            jname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jn[0]) if jn else None
            joints.append(dict(parent=int(m.body_parentid[b]) - base, child=b - base, axis=m.jnt_axis[jn[0]].tolist() if jn else [1., 0., 0.],
                               xyz=m.body_pos[b].tolist(), quat=m.body_quat[b].tolist(), index=order.index(jname) if jname in order else -1))
    rob = load_robot(cfg['name'])
    nodes = {k: dict(position=[0., 0., float(rob.stance_q(k)[2])], quaternion=[np.cos(st['pitch'] / 2), 0., np.sin(st['pitch'] / 2), 0.],
                     joints=[st['joints'][n] for n in order]) for k, st in cfg['stances'].items()}
    act = [j for j in order if j not in cfg.get('continuous', [])]
    spec = dict(mass=round(float(m.body_subtreemass[base]), 1), legJoints=len(act), wheels=len(cfg.get('continuous', [])), dof=len(order),
                morphology=_morphology(cfg), wheelRadius=round(1000 * max((e.get('radius', 0.) for e in cfg['end_effectors']), default=0.)),
                torque=round(float(max((abs(m.actuator_forcerange[a]).max() for a in range(m.nu)), default=float(np.max(rob.tau_max)))), 1),
                adapter=f"assets/{cfg['name']}/robot.json", adapterLines=len((ROOT / f"assets/{cfg['name']}/robot.json").read_text().splitlines()))
    return dict(root=0, links=links, joints=joints, meshes=meshes, jointCount=len(order), nodes=nodes, textures={str(k): v for k, v in textures.items()}), gzip.compress(bytes(data), 9, mtime=0), spec

def _pack_vis(xyz, quat, joints, ps, tag, kind='Display'):
    vis = np.rint(np.column_stack((xyz * ps, quat * UNITS['quaternion'], ((joints + np.pi) % (2 * np.pi) - np.pi) * UNITS['angle'])))
    if not np.isfinite(vis).all() or np.any(np.abs(vis) > 32767): raise ValueError(f'{kind} pose out of range for {tag}')
    return vis.astype('<i2').tobytes()

def parse_id(tid):
    head, _, mid = tid.partition('_'); start, sep, end = head.partition('2'); end = end if sep else start
    if not mid: return dict(id=tid, start=start, end=end, middle=dict(action='none'))
    if m := re.fullmatch(r'jump(?:_yaw(\d+))?', mid): return dict(id=tid, start=start, end=end, middle=dict(action='jump', yaw=float(m[1] or 0)))
    m = re.fullmatch(r'(back|front|left|right)(\d+)(?:_twist(\d+))?(?:_approx)?', mid)
    if not m: raise ValueError(f'Cannot parse task id {tid}')
    md = dict(action='roll' if m[1] in ('left', 'right') else ('twist' if m[3] else 'pitch'), direction=m[1], winding=max(0, (int(m[2]) + 180) // 360 - 1))
    if m[3]: md['yaw'] = float(m[3])
    return dict(id=tid, start=start, end=end, middle=md)

TN_SCALE = 16000

def unified_tn_defaults():
    """Return unified compiler PMSM envelope margins and motor knee from anyto.unified.spec."""
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    from anyto.unified.spec import DimensionlessCostCfg
    c = DimensionlessCostCfg()
    return dict(tau=float(c.tau_margin), vel=float(c.vel_margin), env=float(c.env_margin)), float(c.motor_knee)


def pack_tn(joints, tau, vel, tau_max, w_max, fps, *, phases=None, lim=None, knee=None, who=None):
    """Quantize normalized torque (u = tau/tau_max) and speed (w = vel/w_max) for web/src/tn.js."""
    def_lim, def_knee = unified_tn_defaults()
    lim_use = lim if lim is not None else def_lim
    knee_use = def_knee if knee is None else float(knee)
    tau = np.asarray(tau, np.float64); vel = np.asarray(vel, np.float64)
    tm = np.maximum(np.asarray(tau_max, np.float64), 1e-6); wm = np.maximum(np.asarray(w_max, np.float64), 1e-6)
    u, w = tau / tm[None, :], vel / wm[None, :]
    e = np.abs((1.0 - knee_use) * u + w)
    raw = np.clip(np.rint(np.stack((u, w), -1) * TN_SCALE), -32767, 32767).astype('<i2').tobytes()
    rec = dict(fps=round(float(fps), 3), n=int(len(u)), joints=list(joints),
               tauMax=[round(float(x), 3) for x in tm], wMax=[round(float(x), 3) for x in wm],
               knee=round(knee_use, 3), lim=lim_use,
               phases=phases or [],
               peak=dict(u=[round(float(x), 3) for x in np.max(np.abs(u), 0)],
                         w=[round(float(x), 3) for x in np.max(np.abs(w), 0)],
                         e=[round(float(x), 3) for x in np.max(e, 0)]),
               b64=b64(raw))
    if who: rec['who'] = who
    return rec

def to_rows(directory, targets, cfg):
    from anyflip import load_robot
    order, known = cfg['joints'], {t['id'] for t in targets}; extra = sorted(p.parent.name for p in directory.glob('*/packet.npz') if p.parent.name not in known)
    rob = load_robot(cfg['name'])
    r_idx = [rob.names.index(n) for n in order]
    tm_ord, wm_ord = np.asarray(rob.tau_max, float)[r_idx], np.asarray(rob.w_max, float)[r_idx]
    rows, clips, tn_files, receipts = [], {}, {}, []
    for target in list(targets) + [parse_id(tid) for tid in extra]:
        tid = target['id']
        if not ((directory / tid / 'packet.npz').is_file() and (directory / tid / 'receipt.json').is_file()): continue
        receipt = json.loads((directory / tid / 'receipt.json').read_text()); receipts.append(receipt)
        with np.load(directory / tid / 'packet.npz', allow_pickle=False) as z:
            jn, time = [str(n) for n in z['joint_names']], z['time_s']
            if sorted(jn) != sorted(order) or not len(time) or time[0] != 0 or not np.allclose(np.diff(time), 1 / FPS): raise ValueError(f'Invalid packet {tid}')
            perm = [jn.index(n) for n in order]
            packed = _pack_vis(z['root_position'], z['root_quaternion_wxyz'], z['joint_position'][:, perm], UNITS['position'], tid)
            has_fl = 'takeoff_t' in z.files and 'touchdown_t' in z.files and float(z['touchdown_t']) > float(z['takeoff_t'])
            flight = float(z['touchdown_t'] - z['takeoff_t']) if has_fl else 0.0
            tn_key = None
            if 'joint_torque_ff' in z.files and 'joint_velocity' in z.files:
                dur_t = float(time[-1])
                if has_fl:
                    t0, t1 = round(float(z['takeoff_t']), 3), round(float(z['touchdown_t']), 3)
                    ph = [dict(name='Push', t0=0.0, t1=t0), dict(name='Flight', t0=t0, t1=t1), dict(name='Land', t0=t1, t1=round(dur_t, 3))]
                else:
                    ph = [dict(name='Stance', t0=0.0, t1=round(dur_t, 3))]
                rec = pack_tn(order, z['joint_torque_ff'][:, perm], z['joint_velocity'][:, perm], tm_ord, wm_ord, FPS, phases=ph)
                raw_json = js(rec).encode(); tn_key = asset(raw_json)[:12]
                tn_files[f'clips/tn_{tn_key}.js'] = ('(SiteData.tn=SiteData.tn||{})[' + js(tn_key) + ']=' + raw_json.decode() + ';\n').encode()
        middle = {k: target['middle'][k] for k in ('action', 'direction', 'yaw', 'winding') if k in target['middle']}
        row = dict(id=tid, start=target['start'], end=target['end'], middle=middle, tile=tile(middle), asset=asset(packed),
                   frames=len(time), duration=round(float(time[-1]), 6), solve=round(receipt['solve_s'], 1), iters=receipt['iters'], converged=receipt['status'] in OK)
        if 'unified' in receipt: row['unified'] = bool(receipt['unified'])
        if receipt.get('n_custom_constraints') is not None: row['customConstraints'] = int(receipt['n_custom_constraints'])
        if tn_key: row['tn'] = tn_key
        if m := re.search(r'(?:back|front|left|right)(\d+)', tid): row['angle'] = int(m[1])
        if flight > 0: row['flight'] = round(flight, 3)
        rows.append(row); clips[row['asset']] = packed
    solve = [r['solve_s'] for r in receipts]
    return rows, clips, tn_files, dict(tasks=len(known | set(extra)), solved=len(rows), converged=sum(r['status'] in OK for r in receipts),
                              optimal=sum(r['status'] == 'Solve_Succeeded' for r in receipts), solveMin=round(float(np.min(solve)), 1) if solve else None,
                              solveMedian=round(float(np.median(solve)), 1) if solve else None, solveMax=round(float(np.max(solve)), 1) if solve else None,
                              itersMedian=int(np.median([r['iters'] for r in receipts])) if receipts else None)

def _first(table, *keys):
    names = table.files if hasattr(table, 'files') else table
    for k in keys:
        if names is not None and k in names: v = table[k]; return v.item() if hasattr(v, 'item') else v
    return None

def _train_curve(run, max_pts=32):
    p = run / 'train_log.csv'
    if not p.is_file() or len(lines := p.read_text().strip().splitlines()) < 3: return []
    hdr = lines[0].split(','); col = 'imag_rew' if 'imag_rew' in hdr else ('ep_ret_norm' if 'ep_ret_norm' in hdr else '')
    if not col or 'wall_h' not in hdr: return []
    iw, ir = hdr.index('wall_h'), hdr.index(col)
    pts = [(round(float(c[iw]) * 60.0, 2), round(min(1.0, float(c[ir])), 4)) for ln in lines[1:] if len(c := ln.split(',')) > max(iw, ir)]
    return pts if len(pts) <= max_pts else [pts[int(i)] for i in np.unique(np.round(np.linspace(0, len(pts) - 1, max_pts)).astype(int))]

def tracker_stats(run, rows):
    idx_p = run / 'rollouts' / 'index.json'
    if not idx_p.is_file(): return set(), None
    index = json.loads(idx_p.read_text()); raw = index.get('clips', index) if isinstance(index, dict) else index
    by_id = {c.get('id') or c.get('clip'): c for c in raw} if isinstance(raw, list) else raw
    matched = [(row, by_id[row['id']]) for row in rows if row['id'] in by_id]; fam, rots, joints, ok = {}, [], [], set()
    for row, meta in matched:
        succ = bool(_first(meta, 'success_strict', 'task_success'))
        if succ: ok.add(row['id'])
        po, pn = fam.get(row['tile'], (0, 0)); fam[row['tile']] = (po + int(succ), pn + 1)
        if (rot := _first(meta, 'drot_deg', 'drot')) is not None: rots.append(abs(float(rot)))
        if (jq := _first(meta, 'leg_q_err_deg', 'q_mean')) is not None: joints.append(float(jq))
    ms = json.loads((run / 'min_strict.json').read_text()) if (run / 'min_strict.json').is_file() else {}
    ce_p = run / 'web' / 'cpu_eval.json'; ce = json.loads(ce_p.read_text()) if ce_p.is_file() else {}
    v_min = _first(index, 'train_minutes', 'training_minutes')
    if v_min is None and (ts := _first(index, 'train_time_s', 'training_time_s')) is not None: v_min = ts / 60
    if v_min is None and (run / 'time.txt').is_file() and (hit := re.search(r'(\d+)\s*min\s*(\d+)\s*s', (run / 'time.txt').read_text())): v_min = int(hit[1]) + int(hit[2]) / 60
    ori_p = [abs(float(m['ori_max_deg'])) for _, m in matched if m.get('ori_max_deg') is not None]
    ori_e = [abs(float(m['ori_end_deg'])) for _, m in matched if m.get('ori_end_deg') is not None]
    z_m = [100.0 * float(m['z_max_m']) for _, m in matched if m.get('z_max_m') is not None]
    cdiff = [abs(float(c['drot']) - float(c['gpu_drot_deg'])) for c in (ce.get('clips') or {}).values() if 'drot' in c and 'gpu_drot_deg' in c]
    med = lambda xs, nd=1: round(float(np.median(xs)), nd) if xs else None
    return ok, dict(run=run.name, clips=len(matched), success=len(ok), cpuSuccess=int(ce.get('cpu_success_strict', len(ok))), agree=int(ce.get('agree', len(matched))),
                    cpuRotDiffMedian=med(cdiff, 2), minutes=round(v_min) if v_min is not None else None, minMinutes=round(float(ms['min_minutes']), 1) if 'min_minutes' in ms else None,
                    minMinutesRaw=round(float(ms['min_minutes']), 3) if 'min_minutes' in ms else None, minIter=int(ms['min_iter']) if 'min_iter' in ms else None,
                    curve=_train_curve(run), families={k: list(v) for k, v in fam.items()}, rotMedian=med(rots), rotMax=round(float(max(rots)), 1) if rots else None,
                    oriMaxMedian=med(ori_p), oriEndMedian=med(ori_e), jointMedian=med(joints), zMedianCm=med(z_m), zMedianRawCm=med(z_m, 3), zMaxCm=round(float(max(z_m)), 1) if z_m else None)

def quat_mat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)

def heading(goal, quat, K):
    L = len(goal); t = np.minimum(np.arange(L)[:, None] + np.arange(1, K + 1)[None], L - 1)
    R, m = quat_mat(quat.astype(float))[t], goal.reshape(L, K, -1)[..., 3:7].astype(float)
    A = np.stack([np.stack([R[..., 0, 0], R[..., 1, 0]], -1), np.stack([R[..., 0, 1], R[..., 1, 1]], -1),
                  np.stack([R[..., 1, 0], -R[..., 0, 0]], -1), np.stack([R[..., 1, 1], -R[..., 0, 1]], -1)], -2).reshape(L, 4 * K, 2)
    b = m.reshape(L, 4 * K); cs = np.linalg.solve(np.einsum('lki,lkj->lij', A, A), np.einsum('lki,lk->li', A, b)[..., None])[..., 0]
    if (err := np.abs(np.einsum('lki,li->lk', A, cs) - b).max()) > 1e-5: raise ValueError(f'heading fit residual {err:.2e}')
    return cs

def compact_policy_bytes(src: Path, mode: str = 'int8', block: int = 64) -> bytes:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    model = onnx.load(str(src)); g, nodes = model.graph, []
    for init in list(g.initializer):
        a = numpy_helper.to_array(init)
        if a.dtype != np.float32 or a.size < 4096: continue
        name = init.name; g.initializer.remove(init)
        if mode == 'fp16':
            half = numpy_helper.from_array(a.astype(np.float16), f'{name}__fp16'); g.initializer.append(half)
            nodes.append(helper.make_node('Cast', [half.name], [name], to=TensorProto.FLOAT, name=f'{name}__cast')); continue
        blocked = a.size % block == 0; arr = a.reshape(-1, block) if blocked else a
        mx = np.maximum(np.max(np.abs(arr), axis=1, keepdims=True) if blocked else np.array(float(np.max(np.abs(arr))), np.float32), 1e-8)
        scale = (mx / 127.0).astype(np.float16).astype(np.float32); q = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)
        q_i, s_i = numpy_helper.from_array(q, f'{name}__i8'), numpy_helper.from_array(scale.astype(np.float16), f'{name}__sc16')
        g.initializer.extend([q_i, s_i]); mul_out = f'{name}__m' if blocked else name
        nodes.extend([helper.make_node('Cast', [q_i.name], [f'{name}__f'], to=TensorProto.FLOAT, name=f'{name}__c1'),
                      helper.make_node('Cast', [s_i.name], [f'{name}__sf'], to=TensorProto.FLOAT, name=f'{name}__c2'),
                      helper.make_node('Mul', [f'{name}__f', f'{name}__sf'], [mul_out], name=f'{name}__mul')])
        if blocked:
            sh_i = numpy_helper.from_array(np.array(a.shape, dtype=np.int64), f'{name}__sh'); g.initializer.append(sh_i)
            nodes.append(helper.make_node('Reshape', [mul_out, sh_i.name], [name], name=f'{name}__rsh'))
    for node in reversed(nodes): g.node.insert(0, node)
    onnx.checker.check_model(model)
    with tempfile.NamedTemporaryFile(suffix='.onnx', delete=True) as tf:
        onnx.save(model, tf.name); return Path(tf.name).read_bytes()

def strip_visual(xml_text):
    root, defaults = ET.fromstring(xml_text), {}
    def walk_def(node, inh):
        attrs = dict(inh)
        for g in node.findall('geom'): attrs.update(g.attrib)
        defaults[node.get('class')] = attrs
        for sub in node.findall('default'): walk_def(sub, attrs)
    for top in root.findall('default'): walk_def(top, {})
    base_def = defaults.get(None, {}); geom_eff = lambda g, cc: {**defaults.get(g.get('class') or cc, base_def), **g.attrib}
    def strip_body(elem, cc):
        cc = elem.get('childclass') or cc
        for ch in list(elem):
            if ch.tag == 'geom':
                eff = geom_eff(ch, cc)
                if (eff.get('type') == 'mesh' or eff.get('mesh')) and eff.get('contype') == '0' and eff.get('conaffinity') == '0': elem.remove(ch)
            elif ch.tag == 'body': strip_body(ch, cc)
    for wb in root.findall('worldbody'): strip_body(wb, None)
    if used_m := {g.get('mesh') for wb in root.findall('worldbody') for g in wb.iter('geom') if g.get('mesh')}: raise ValueError(f'collision meshes: {sorted(used_m)}')
    for a_el in root.findall('asset'):
        for m in [c for c in a_el if c.tag == 'mesh']: a_el.remove(m)
    used_mats = set()
    def col_mats(elem, cc):
        cc = elem.get('childclass') or cc
        for ch in elem:
            if ch.tag == 'geom':
                if mt := geom_eff(ch, cc).get('material'): used_mats.add(mt)
            else:
                if ch.get('material'): used_mats.add(ch.get('material'))
                if ch.tag == 'body': col_mats(ch, cc)
                else: used_mats.update(s.get('material') for s in ch.iter() if s.get('material'))
    for top in root:
        if top.tag == 'worldbody': col_mats(top, None)
        elif top.tag not in ('default', 'asset'): used_mats.update(s.get('material') for s in top.iter() if s.get('material'))
    used_tex = {t for a_el in root.findall('asset') for mt in a_el.findall('material') if mt.get('name') in used_mats
                for t in ([mt.get('texture')] + [l.get('texture') for l in mt.findall('layer')]) if t}
    rem_tex, rem_mats = set(), set()
    for a_el in root.findall('asset'):
        for tx in [c for c in a_el if c.tag == 'texture' and any(c.get(a) for a in _TEX_ATTRS) and c.get('name') not in used_tex]: rem_tex.add(tx.get('name')); a_el.remove(tx)
        for mt in [c for c in a_el if c.tag == 'material']:
            if (({mt.get('texture')} if mt.get('texture') else set()) | {l.get('texture') for l in mt.findall('layer') if l.get('texture')}) & rem_tex: rem_mats.add(mt.get('name')); a_el.remove(mt)
    for el in root.iter():
        if el.get('material') in rem_mats: del el.attrib['material']
    return ET.tostring(root, encoding='unicode')

def _check_stripped(web, stripped):
    import mujoco
    a, b = mujoco.MjModel.from_xml_path(str(web / 'scene.xml')), mujoco.MjModel.from_xml_string(stripped)
    for k in ('nq', 'nv', 'nu', 'nbody', 'njnt'):
        if getattr(a, k) != getattr(b, k): raise ValueError(f'stripped scene differs in {k}')
    da, db, rng = mujoco.MjData(a), mujoco.MjData(b), np.random.default_rng(0)
    for _ in range(100): da.ctrl[:] = db.ctrl[:] = rng.uniform(-1, 1, a.nu) * 0.3; mujoco.mj_step(a, da); mujoco.mj_step(b, db)
    if not np.array_equal(da.qpos, db.qpos): raise ValueError(f'stripped scene changes dynamics: {np.abs(da.qpos - db.qpos).max()}')

def clip_current(run, to_dir, tid, tol=0.02, tol_q=0.30, continuous=()):
    rp, pp = run / 'rollouts' / f'{tid}.npz', to_dir / tid / 'packet.npz'
    if not (rp.is_file() and pp.is_file()): return True
    cont = set(continuous)
    with np.load(rp) as z, np.load(pp) as k:
        a, b = z['ref_root_pos'], k['root_position']
        n_cmp = max(5, min(len(b), int(float(k['takeoff_t']) * FPS))) if 'takeoff_t' in k.files else len(b)
        if 'tracked_to_end' in z.files and not bool(z['tracked_to_end']):  # early-terminated rollout: its reference is a truncated prefix
            errs = [np.abs(a[o:o + m] - b[:m]).max() for o in range(len(a)) if (m := min(n_cmp, len(a) - o)) >= 5]
            return bool(errs) and float(min(errs)) <= tol
        if len(a) < n_cmp or np.abs(a[-1] - b[-1]).max() > tol or min(np.abs(a[o:o + n_cmp] - b[:n_cmp]).max() for o in range(len(a) - n_cmp + 1)) > tol: return False
        if 'ref_joint_pos' in z.files and 'joint_position' in k.files:
            aj, bj, zn, kn = z['ref_joint_pos'], k['joint_position'], [str(x) for x in z['joint_names']], [str(x) for x in k['joint_names']]
            fin_idx = [i for i, n in enumerate(zn) if n not in cont]
            seg = bj[int(np.searchsorted(k['time_s'], float(k['touchdown_t']))) if 'touchdown_t' in k.files else 0:, [kn.index(zn[i]) for i in fin_idx]]
            if len(aj) < len(seg) or min(float(np.abs(aj[o:o + len(seg), fin_idx] - seg).max()) for o in range(len(aj) - len(seg) + 1)) > tol_q: return False
    return True

def live_files(run, rows, robot_name, cfg, to_dir=None, onnx_mode='int8'):
    web = run / 'web'
    if not (web / 'policy_spec.json').is_file(): return {}, None
    spec = json.loads((web / 'policy_spec.json').read_text()); scene = strip_visual((web / 'scene.xml').read_text()); _check_stripped(web, scene)
    ref_cols = sum(c['size'] for c in spec['reference']['columns'])
    if spec['reference']['columns'][0]['name'] != 'goal' or ref_cols - spec['goal']['dim'] != 13 + 2 * len(spec['joints']['names']): raise ValueError(f'unexpected reference layout in {web}')
    files, clips, cont, G = {}, {}, set(cfg.get('continuous', ())), spec['goal']['dim']
    for row in rows:
        path = web / 'reference' / f"{row['id']}.bin"
        if not path.is_file() or (to_dir is not None and not clip_current(run, to_dir, row['id'], continuous=cont)): continue
        table = np.fromfile(path, '<f4').reshape(-1, ref_cols)
        ref_bytes = np.concatenate((heading(table[:, :G], table[:, G + 3:G + 7], spec['goal']['frames']), table[:, G:]), 1).astype('<f4').tobytes()
        files[f"live/{robot_name}/ref/{row['id']}.js"] = f"globalThis.__ANYFLIP_LIVE_REF({js(robot_name)},{js(row['id'])},{js(b64(ref_bytes))});\n".encode(); clips[row['id']] = len(table)
    j, act = spec['joints'], spec['action']
    slim = dict(robot=spec['robot'], run=run.name, onnx=dict(inputs=spec['onnx']['inputs'], outputs=spec['onnx']['outputs']), timing=spec['timing'],
                joints={k: j[k] for k in ('names', 'qpos_adr', 'dof_adr', 'actuator', 'root_qpos_adr', 'root_dof_adr', 'velocity_joints')},
                action={k: act[k] for k in ('default_q', 'action_scale', 'velocity_limit')}, obs_dim=spec['observation']['dim'], hist=spec['history']['length'],
                goal_frames=spec['goal']['frames'], goal_dim=G, termination={k: spec['termination'].get(k, 0) for k in ('height_m', 'tilt', 'ori_rad')},
                clips=clips, display=[j['names'].index(n) for n in cfg['joints']], ref_layout=['heading_c', 'heading_s'] + [c['name'] for c in spec['reference']['columns'][1:]])
    if spec.get('init_height_m') is not None: slim['h0'] = float(spec['init_height_m'])
    if spec.get('pmsm_clip') is not None: slim['pmsm_clip'] = spec['pmsm_clip']
    onnx_bytes = compact_policy_bytes(web / 'policy.onnx', onnx_mode); gz = gzip.compress(onnx_bytes, 9, mtime=0)
    files[f'live/{robot_name}/meta.json'] = js(dict(spec=slim, xml=scene)).encode(); files[f'live/{robot_name}/policy.onnx.gz'] = gz
    return files, dict(base=f'live/{robot_name}/', mb=round((len(gz) + len(files[f'live/{robot_name}/meta.json'])) / 1e6, 1), clips=len(clips), ids=sorted(clips), onnx=onnx_mode)

def to_study(receipt_dir, flagged, n_targets):
    recs = [json.loads(p.read_text()) for p in sorted(receipt_dir.glob('*/receipt.json'))]
    if not recs: return None
    conv = [r for r in recs if r.get('converged', r.get('status') in OK)]; kept = [r for r in conv if r['id'] not in flagged]
    agg = lambda fn, key, rows, k=1.0: round(float(fn([r[key] for r in rows if r.get(key) is not None])) * k, 2) if any(r.get(key) is not None for r in rows) else None
    n_custom_vals = [int(r['n_custom_constraints']) for r in recs if r.get('n_custom_constraints') is not None]
    out = dict(dir=os.path.relpath(receipt_dir, ROOT), tasks=max(n_targets, len(recs)), solved=len(recs), converged=len(conv),
               flagged=len([r for r in conv if r['id'] in flagged]), kept=len(kept), residualMedianPct=agg(np.median, 'base_resid_mg', kept, 100),
               residualMaxPct=agg(np.max, 'base_resid_mg', kept, 100), torqueMedianPct=agg(np.median, 'tau_ratio_max', kept, 100),
               torqueMaxPct=agg(np.max, 'tau_ratio_max', kept, 100), solveMedian=agg(np.median, 'solve_s', conv), solveMax=agg(np.max, 'solve_s', conv), itersMedian=agg(np.median, 'iters', conv))
    if any(r.get('unified') is not None for r in recs):
        out['unifiedCount'] = sum(1 for r in recs if r.get('unified'))
    if n_custom_vals:
        out['customConstraintsMax'] = max(n_custom_vals)
    return out

def _collect_one_robot(args):
    name, directory, tracker, target_path, receipt_dir, flagged_ids, lib_ls, onnx_mode, dec_faces = args
    if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))
    from anyflip import load_spec
    cfg = load_spec(name); targets = json.loads(target_path.read_text()) if target_path else cfg['targets']
    model, mesh, spec = build_model(cfg, dec_faces); rows, to_clips, tn_files, to_stats = to_rows(directory, targets, cfg); stances = list(cfg['stances'].keys())
    if rows: used = {k for r in rows for k in (r['start'], r['end'])}; stances = [k for k in stances if k in used] + sorted(used - set(stances))
    ok, tr_stats = tracker_stats(tracker, rows) if tracker else (set(), None)
    live_out, live_info = live_files(tracker, rows, name, cfg, to_dir=directory, onnx_mode=onnx_mode) if tracker else ({}, None)
    live_out.update(tn_files)
    if tr_stats:
        cont = cfg.get('continuous', ())
        checked = [clip_current(tracker, directory, r['id'], continuous=cont) for r in rows if (tracker / 'rollouts' / f"{r['id']}.npz").is_file() and (directory / r['id'] / 'packet.npz').is_file()]
        tr_stats['current'] = bool(checked) and all(checked)
        for row in rows: row['tracked'] = row['id'] in ok
    study = to_study(receipt_dir or directory, set(flagged_ids), len(targets))
    if study and lib_ls:
        study.update(optimal=int(lib_ls.get('optimal', study['converged'])), solveMin=round(float(lib_ls['solve_min']), 1) if 'solve_min' in lib_ls else None,
                     solveP90=round(float(lib_ls['solve_p90']), 0) if 'solve_p90' in lib_ls else None, totalMinutes=round(float(lib_ls['cpu_min'])) if 'cpu_min' in lib_ls else None,
                     envPeakPct=round(float(lib_ls['env_peak']) * 100, 1) if 'env_peak' in lib_ls else None, envOver=int(lib_ls.get('env_over', 0)), tauOver=int(lib_ls.get('tau_over', 0)),
                     replayRotMedian=round(float(lib_ls['rot_med']), 1) if 'rot_med' in lib_ls else None, replayRotRaw=round(float(lib_ls['rot_med']), 3) if 'rot_med' in lib_ls else None,
                     replayPosMedianCm=round(float(lib_ls['pos_med_cm']), 1) if 'pos_med_cm' in lib_ls else None)
    return name, dict(name=DISPLAY.get(name, name.upper()), stances=stances, spec=spec, to=to_stats, tracker=tr_stats, live=live_info, toDir=os.path.relpath(directory, ROOT), study=study), dict(model=model, stances=stances, rows=rows), to_clips, live_out, mesh

def collect_anyflip(robots, trackers, target_paths, receipts=None, flagged=None, onnx_mode='int8', dec_faces=0):
    receipts, flagged, fig_dir = receipts or {}, flagged or {}, ROOT / 'paper/figures'
    lib = json.loads((fig_dir / 'library_stats.json').read_text()) if (fig_dir / 'library_stats.json').is_file() else {}
    abl = json.loads((fig_dir / 'ablation_stats.json').read_text()) if (fig_dir / 'ablation_stats.json').is_file() else {}
    if (fig_dir / 'numbers_proj.tex').is_file(): abl['projection'] = {m[1]: m[2] for m in re.finditer(r'\\newcommand\{\\(\w+)\}\{((?:[^{}]|\{[^{}]*\})*)\}', (fig_dir / 'numbers_proj.tex').read_text())}
    site = dict(order=list(robots), units=UNITS, fps=FPS, summary={}, robots={}, clips={}, ablations=abl); per_robot, clips, live, meshes = {}, {}, {}, {}
    jobs = [(nm, d, trackers.get(nm), target_paths.get(nm), receipts.get(nm), flagged.get(nm, []), lib.get(nm), onnx_mode, dec_faces) for nm, d in robots.items()]
    if jobs:
        with ProcessPoolExecutor(max_workers=min(len(jobs), 8)) as ex:
            for nm, summ, prob, tclips, lout, msh in ex.map(_collect_one_robot, jobs):
                site['summary'][nm], per_robot[nm], meshes[nm] = summ, prob, msh; clips.update(tclips); live.update(lout)
    return site, per_robot, clips, live, meshes

def _csv(path: Path):
    import csv
    if not path.is_file(): return []
    with path.open(newline='') as f: return list(csv.DictReader(f))

def _wall_minutes(run: Path):
    """iteration -> wall-clock minutes from a tracker's train_log.csv."""
    return {int(float(row['iteration'])): float(row['wall_h']) * 60.0 for row in _csv(run / 'train_log.csv')}

def bench_inputs(bench_dir: Path | None):
    return [bench_dir / n for n in ('bench_to.json', 'bench_mimic.json', 'convergence_summary.json', 'anyflip_mimic_convergence.csv')] if bench_dir else []

def collect_anyflip_bench(bench_dir: Path | None, site: dict, trackers: dict):
    """Attach Stage-1 TO / Stage-2 BlinkMimic 2 (SuperMimic-based Differentiable World-Model BPTT) benchmarks and per-checkpoint strict curves to the site summary."""
    if not bench_dir or not bench_dir.is_dir(): return {}
    load = lambda n: json.loads((bench_dir / n).read_text()) if (bench_dir / n).is_file() else {}
    to, mimic, conv = load('bench_to.json'), load('bench_mimic.json'), load('convergence_summary.json')
    curves = {}
    for row in _csv(bench_dir / 'anyflip_mimic_convergence.csv'):
        curves.setdefault(row['robot'], []).append((int(row['iteration']), int(row['n_strict']), int(row['clips']), float(row['norm_return'])))
    for nm, s in site.get('summary', {}).items():
        tr, mb = s.get('tracker'), (mimic.get('robots') or {}).get(nm)
        if not tr: continue
        run = trackers.get(nm); wall = _wall_minutes(run) if run else {}
        to_min = lambda it: round(wall[it], 2) if it in wall else (round(it / mb['steady_it_per_s'] / 60.0, 2) if mb and mb.get('steady_it_per_s') else None)
        pts = sorted(curves.get(nm, []))
        tr['strictCurve'] = [[it, to_min(it), k, n, r] for it, k, n, r in pts] if pts else []
        if mb:
            first = mb.get('first_100_strict_iter')
            tr.update(firstStrictIter=first, convergedIter=mb.get('converged_iter'), maxIters=mb.get('recommended_max_iters'), runIters=mb.get('run_iters'),
                      itPerS=mb.get('steady_it_per_s'), trainS=mb.get('train_s'), baselineTrainS=mb.get('baseline_train_s'), vramMiB=mb.get('peak_vram_mib'),
                      trackingScore=mb.get('tracking_score'), benchGpuStrict=mb.get('gpu_strict'), benchCpuStrict=mb.get('cpu_onnx_strict'), benchAgree=mb.get('gpu_cpu_agree'))
            if tr.get('minMinutes') is None and first is not None and (m := to_min(first)) is not None:
                tr['minMinutes'], tr['minMinutesRaw'], tr['minIter'] = round(m, 1), round(m, 3), first
            if tr.get('minutes') is None and mb.get('train_s'): tr['minutes'] = round(mb['train_s'] / 60)
    tot = mimic.get('totals') or {}
    m_robs = mimic.get('robots') or {}
    env = to.get('env') or to.get('environment') or mimic.get('env') or mimic.get('environment') or {}
    run_iters_tot = tot.get('run_iters') or (sum(int(v.get('run_iters') or 0) for v in m_robs.values()) or None)
    max_iters_tot = tot.get('recommended_max_iters') or (sum(int(v.get('recommended_max_iters') or 0) for v in m_robs.values()) or None)
    # Prefer live outputs/anyflip/to receipts when newer than bench_to.json (strict single-provenance parity).
    to_root = ROOT / 'outputs/anyflip/to'
    bto_p = bench_dir / 'bench_to.json'
    live_recs = sorted(to_root.glob('*/*/receipt.json')) if to_root.is_dir() else []
    use_live_to = bool(live_recs) and (not bto_p.is_file() or max(p.stat().st_mtime for p in live_recs) > bto_p.stat().st_mtime + 1.0)
    if use_live_to:
        per_robot, tot_tasks, tot_conv, tot_q, tot_cpu = {}, 0, 0, 0, 0.0
        for nm in site.get('order', ()):
            rdir = to_root / nm
            rps = sorted(rdir.glob('*/receipt.json'))
            if not rps:
                continue
            recs = [json.loads(p.read_text()) for p in rps]
            vmap = {}
            for vp in sorted(rdir.glob('*/verify.json')):
                vmap[vp.parent.name] = json.loads(vp.read_text())
            ss = np.asarray([float(r['solve_s']) for r in recs], float)
            its = np.asarray([float(r['iters']) for r in recs], float)
            res = np.asarray([float(r['base_resid_mg']) for r in recs], float)
            conv_n = sum(1 for r in recs if r.get('converged', r.get('status') in OK))
            q_n = sum(1 for r in recs if vmap.get(r['id'], {}).get('quality_ok', False))
            per_robot[nm] = dict(
                n=len(recs), converged=conv_n, quality_ok=q_n,
                median_solve_s=round(float(np.median(ss)), 2), p95_solve_s=round(float(np.percentile(ss, 95)), 2),
                max_solve_s=round(float(np.max(ss)), 2), sum_solve_s=round(float(np.sum(ss)), 2),
                median_iters=int(round(float(np.median(its)))), median_base_resid_mg=round(float(np.median(res)), 4),
            )
            tot_tasks += len(recs); tot_conv += conv_n; tot_q += q_n; tot_cpu += float(np.sum(ss))
        to_out = dict(
            tasks=tot_tasks, converged=tot_conv, wallS=None, verifyS=None, exportS=None, totalS=None,
            cpuS=round(tot_cpu, 1), workers=to.get('workers'), cap=to.get('cap'),
            peakRamMiB=None, peakWorkerMiB=None, cacheMiB=None, cacheFiles=None, jitDefault=1,
            unified=True, customConstraints=0, qualityOk=tot_q, perRobot=per_robot,
        )
    else:
        to_out = dict(tasks=to.get('total_tasks'), converged=to.get('total_converged'), wallS=to.get('to_wall_s'), verifyS=to.get('verify_wall_s'), exportS=to.get('export_wall_s'),
                totalS=to.get('total_wall_s'), cpuS=to.get('total_cpu_solve_s'), workers=to.get('workers'), cap=to.get('cap'), peakRamMiB=to.get('peak_sys_used_mib'),
                peakWorkerMiB=to.get('peak_worker_rss_mib'), cacheMiB=to.get('cache_mib'), cacheFiles=to.get('cache_files'), jitDefault=to.get('anyto_jit_default'),
                unified=to.get('unified'), customConstraints=to.get('n_custom_constraints'),
                qualityOk=sum(int(v.get('quality_ok', 0)) for v in (to.get('per_robot') or {}).values()) or None,
                perRobot={k: {kk: v.get(kk) for kk in ('n', 'converged', 'quality_ok', 'median_solve_s', 'p95_solve_s', 'max_solve_s', 'sum_solve_s', 'median_iters', 'median_base_resid_mg')}
                          for k, v in (to.get('per_robot') or {}).items()}) if to else None
    return dict(
        to=to_out,
        mimic=dict(clips=tot.get('clips'), gpuStrict=tot.get('gpu_strict'), cpuStrict=tot.get('cpu_onnx_strict'), agree=tot.get('gpu_cpu_agree'), trainS=tot.get('train_s'),
                   baselineTrainS=tot.get('baseline_train_s'), runIters=run_iters_tot, maxIters=max_iters_tot, iterSavingsPct=tot.get('iter_savings_vs_run_pct'),
                   peakVramMiB=tot.get('peak_vram_mib'), peakRamMiB=tot.get('peak_sys_ram_mib'), ckpts=sum(len(v) for v in curves.values()) or None) if tot else None,
        conv=conv or None,
        env={k: env.get(k) for k in ('os', 'cpu', 'physical_cores', 'logical_threads', 'ram_gib', 'gpu', 'cuda', 'python', 'casadi', 'ipopt', 'linear_solver', 'mujoco', 'pytorch', 'git_head', 'date_utc')} if env else None,
        benchUrl='https://github.com/fan-ziqi/anymotion/blob/main/anyflip/BENCHMARK.md',
    )
