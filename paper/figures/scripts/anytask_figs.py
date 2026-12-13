"""Publication figures for Paper 3 (AnyTask) from the solved tasks on disk. CPU only (matplotlib Agg + PIL).

anytask_overview.pdf        three-domain taxonomy with real MuJoCo renders of all 15 tasks
anytask_filmstrips.pdf      motion sequences cropped from the rendered filmstrips of 13 representative tasks
anytask_physics_audit.pdf   actuator ratios, residuals/penetration, contact-force time series, phase schedules, NLP size
anytask_sweep.pdf           poles friction sweep: three solved variants (friction demand vs. mu, solver/audit receipts)
Data: outputs/anytask/benchmarks/runs/<domain>/<task>/{bench.json,receipt.json,trajectory_250hz.npz,*.jpg,filmstrip_*.png},
      outputs/anytask/sweeps/poles/sweep.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
ROOT = HERE.parents[2]
OUT = ROOT / 'outputs/anytask'
RUNS = OUT / 'tasks'  # canonical promoted unified-compiler tasks
PENDING = ()
DOM_C = {'parkour': '#0072B2', 'apparatus': '#D55E00', 'multibody': '#009E73'}
DOM_L = {'parkour': 'Parkour & 3D terrain', 'apparatus': 'Apparatus & non-classical contact',
         'multibody': 'Coupled multi-body & multi-robot'}
ORDER = {'parkour': ['poles', 'climb', 'wallbounce', 'wallflip', 'webster', 'vault'],
         'apparatus': ['twinbar', 'thomas', 'diving', 'ladder', 'spiderman', 'halfpipe'],
         'multibody': ['tosscatch', 'hookladder', 'trapeze']}
DOMAIN = {t: d for d, ts in ORDER.items() for t in ts}
NICE = {'poles': 'Plum-blossom poles', 'climb': 'Overhang dyno', 'wallbounce': 'Chimney wall-bounce',
        'wallflip': 'Wall-kick backflip', 'webster': 'Webster', 'vault': 'Multi-wall vault',
        'twinbar': 'Twin high bar', 'thomas': 'Thomas flair', 'diving': '10 m platform dive',
        'ladder': 'Inverted ladder climb', 'spiderman': 'Web swing', 'halfpipe': 'Wheeled loop',
        'tosscatch': 'G1 + Beni toss-catch', 'hookladder': 'Pompier hook ladder', 'trapeze': 'Dual-G1 trapeze'}
MG_G1 = 33.34 * 9.81
INK, GREY = '#222222', '#8a8f98'


def setup():
    matplotlib.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 7, 'axes.labelsize': 6.8,
        'axes.titlesize': 7.2, 'legend.fontsize': 5.6, 'xtick.labelsize': 5.8, 'ytick.labelsize': 5.8,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'lines.linewidth': 0.9,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavuserif'})


def tdir(t):
    return RUNS / DOMAIN[t] / t


def receipt(t):
    return json.loads((tdir(t) / 'receipt.json').read_text())


def first(a, *keys, default=np.nan):
    for k in keys:
        if k in a:
            return a[k]
    return default


# ----------------------------------------------------------------------------- image helpers
def tiles(path, cols, rows):
    im = np.asarray(Image.open(path).convert('RGB'))
    h, w = im.shape[0] // rows, im.shape[1] // cols
    return [im[r * h:(r + 1) * h, c * w:(c + 1) * w] for r in range(rows) for c in range(cols)]


def motion_bbox(ts, pick, band=0.11, thr=38):
    """Union bounding box of the moving robot in fixed-camera tiles (median background subtraction)."""
    stack = np.stack(ts).astype(np.int16)
    bg = np.median(stack, axis=0)
    H, W = ts[0].shape[:2]
    boxes = []
    for i in pick:
        d = np.abs(stack[i] - bg).max(axis=2)
        d[:int(band * H)] = 0
        ys, xs = np.nonzero(d > thr)
        if len(xs) < 30:
            continue
        boxes.append((np.percentile(xs, 0.5), np.percentile(ys, 0.5), np.percentile(xs, 99.5), np.percentile(ys, 99.5)))
    if not boxes:
        return 0, 0, W, H
    b = np.array(boxes)
    return b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()


def fit_box(box, W, H, aspect, pad=0.10, min_h=0.30):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bw, bh = bw * (1 + 2 * pad), bh * (1 + 2 * pad)
    bh = max(bh, min_h * H)
    if bw / bh < aspect:
        bw = bh * aspect
    else:
        bh = bw / aspect
    if bw > W:
        bw, bh = W, W / aspect
    if bh > H:
        bh, bw = H, H * aspect
    x0 = int(np.clip(cx - bw / 2, 0, W - bw)); y0 = int(np.clip(cy - bh / 2, 0, H - bh))
    return x0, y0, int(x0 + bw), int(y0 + bh)


def crop_border(im, frac):
    h, w = im.shape[:2]
    return im[int(frac * h):h - int(frac * h), int(frac * w):w - int(frac * w)]


# ----------------------------------------------------------------------------- overview
HERO = {  # (file, crop box as fractions x0,y0,x1,y1)
    'poles': ('poles_iso.jpg', (0.02, 0.10, 0.98, 0.92)), 'climb': ('climb_iso.jpg', (0.18, 0.02, 0.92, 0.80)),
    'wallbounce': ('wallbounce_iso.jpg', (0.10, 0.0, 0.95, 0.85)), 'wallflip': ('wallflip_iso.jpg', (0.05, 0.10, 0.95, 0.95)),
    'webster': ('webster_iso.jpg', (0.10, 0.25, 0.90, 0.95)), 'vault': ('vault_iso.jpg', (0.0, 0.25, 1.0, 0.85)),
    'thomas': ('thomas_iso.jpg', (0.10, 0.05, 0.90, 0.85)), 'diving': ('diving_iso.jpg', (0.10, 0.0, 0.85, 0.90)),
    'ladder': ('inverted_4limb_iso.jpg', (0.15, 0.0, 0.85, 0.92)), 'spiderman': ('spiderman_iso.jpg', (0.05, 0.05, 0.95, 0.90)),
    'halfpipe': ('halfpipe_iso.jpg', (0.0, 0.10, 1.0, 0.85)), 'tosscatch': ('tosscatch_iso.jpg', (0.15, 0.0, 0.85, 0.95)),
    'hookladder': ('hookladder_iso.jpg', (0.15, 0.0, 0.85, 0.95)), 'trapeze': ('trapeze_iso.jpg', (0.0, 0.05, 1.0, 0.90)),
}


def render_dir(t):
    d = tdir(t)
    if (d / 'receipt.json').is_file() and (list(d.glob('*.jpg')) or list(d.glob('filmstrip_*.png'))):
        return d
    return OUT / 'tasks' / DOMAIN[t] / t


def hero(t):
    d = render_dir(t)
    if t == 'tosscatch':  # throw / triple flip / catch, side by side
        ts = tiles(d / 'filmstrip_profile.png', 4, 3)
        out = []
        for i in (1, 5, 10):
            im = ts[i]; h, w = im.shape[:2]
            out.append(im[int(0.10 * h):int(0.97 * h), int(0.30 * w):int(0.70 * w)])
        return np.concatenate(out, axis=1)
    if t == 'twinbar':
        fp = d / 'filmstrip_iso.png' if (d / 'filmstrip_iso.png').is_file() else d / 'twinbar_iso_filmstrip.png'
        ts = tiles(fp, 4, 3)
        im = ts[5]
        return crop_border(im, 0.04)[int(0.06 * im.shape[0]):]
    f, (a, b, c, d_f) = HERO[t]
    im = np.asarray(Image.open(d / f).convert('RGB'))
    h, w = im.shape[:2]
    return im[int(b * h):int(d_f * h), int(a * w):int(c * w)]


def keystat(t, a, s):
    k = {
        'poles': f"CoP {1000*a.get('max_pole_cop_radius_m', 0):.0f}/{1000*a.get('pole_cap_radius_m', 0):.0f} mm",
        'climb': f"{a.get('overhang_deg', 0):.0f} deg overhang",
        'wallbounce': f"{a.get('n_wall_kicks', 0)} wall kicks",
        'wallflip': f"{a.get('backflip_pitch_deg', 0):.0f} deg flip",
        'webster': f"{a.get('frontflip_pitch_deg', 0):.0f} deg flip",
        'vault': f"{a.get('n_walls', 0)} walls, {a.get('travel_x_m', 0):.1f} m",
        'twinbar': f"grip {a.get('max_grip_force_n', 0):.0f} N",
        'thomas': f"{a.get('total_flair_revolutions', 0):.0f} flair revs",
        'diving': f"{a.get('total_3d_revolutions', 0):.2f} revs",
        'ladder': f"{a.get('duration_s', 0):.1f} s periodic",
        'spiderman': f"web {a.get('min_web_tension_n', 0):.0f}-{a.get('max_web_tension_n', 0):.0f} N",
        'halfpipe': f"loop {a.get('max_loop_z_m', 0):.2f} m",
        'tosscatch': f"Beni {a.get('beni_unwrapped_pitch_total_deg', 0):.0f} deg",
        'hookladder': f"climb {a.get('total_climb_m', 0):.2f} m",
        'trapeze': f"58 DoF, {a.get('flyer_horizontal_span_m', 0):.1f} m",
    }
    return k[t]


def fig_overview(out):
    fig = plt.figure(figsize=(7.16, 4.25))
    gs = fig.add_gridspec(3, 6, hspace=0.42, wspace=0.05, left=0.005, right=0.995, top=0.94, bottom=0.01,
                          height_ratios=[1, 1, 1.3])
    for r, dom in enumerate(ORDER):
        ts = ORDER[dom]
        if dom == 'multibody':
            cells = [gs[r, 0:2], gs[r, 2:4], gs[r, 4:6]]
        else:
            cells = [gs[r, i] for i in range(6)]
        for cell, t in zip(cells, ts):
            ax = fig.add_subplot(cell)
            im = hero(t)
            if dom == 'multibody':
                h, w = im.shape[:2]
                tgt = 1.72  # two-column cell of a 1.3x taller row
                if w / h > tgt:
                    nw = int(h * tgt); x0 = (w - nw) // 2; im = im[:, x0:x0 + nw]
                else:
                    nh = int(w / tgt); y0 = (h - nh) // 2; im = im[y0:y0 + nh]
            else:
                h, w = im.shape[:2]
                tgt = 0.92
                if w / h > tgt:
                    nw = int(h * tgt); x0 = (w - nw) // 2; im = im[:, x0:x0 + nw]
                else:
                    nh = int(w / tgt); y0 = (h - nh) // 2; im = im[y0:y0 + nh]
            ax.imshow(im, aspect='auto', interpolation='lanczos')
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color(DOM_C[dom]); sp.set_linewidth(0.9)
            rc = json.loads((render_dir(t) / 'receipt.json').read_text())
            ax.set_title(NICE[t], fontsize=6.0, pad=1.5, color=INK)
            ax.text(0.03, 0.04, keystat(t, rc.get('audit_250hz', {}), rc.get('solver', {})), transform=ax.transAxes,
                    fontsize=4.9, color='white', va='bottom',
                    bbox=dict(fc=DOM_C[dom], ec='none', alpha=0.85, boxstyle='round,pad=0.18'))
        y = gs[r, 0].get_position(fig).y1
        fig.text(0.006, y + 0.035, f"({'abc'[r]}) {DOM_L[dom]}  [{len(ts)} tasks]", fontsize=7, weight='bold',
                 color=DOM_C[dom], va='bottom')
    fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------- filmstrips
STRIPS = [  # task, file, (cols, rows), picks, mode, label-bar band (fraction of tile height)
    ('poles', 'filmstrip_profile.png', (4, 3), [0, 2, 5, 8, 11], 'follow', 0.0),
    ('climb', 'filmstrip_iso.png', (4, 3), [0, 3, 5, 8, 11], 'diff', 0.08),
    ('wallbounce', 'filmstrip_profile.png', (4, 3), [0, 3, 5, 8, 11], 'follow', 0.08),
    ('wallflip', 'filmstrip_profile.png', (4, 3), [1, 4, 6, 8, 11], 'diff', 0.08),
    ('twinbar', 'filmstrip_profile.png', (4, 3), [0, 2, 5, 8, 11], 'follow', 0.08),
    ('diving', 'filmstrip_follow.png', (4, 3), [0, 3, 5, 8, 11], 'center', 0.0),
    ('ladder', 'filmstrip_profile.png', (4, 3), [0, 3, 5, 8, 11], 'follow', 0.08),
    ('spiderman', 'filmstrip_profile.png', (4, 3), [0, 3, 5, 8, 11], 'follow', 0.0),
    ('halfpipe', 'filmstrip_profile.png', (4, 3), [0, 3, 5, 8, 11], 'follow', 0.08),
    ('trapeze', 'filmstrip_profile.png', (4, 3), [0, 3, 4, 7, 11], 'diff', 0.08),
]
SHORT = {'wallbounce': 'Chimney bounce', 'wallflip': 'Wall-kick flip', 'diving': '10 m dive', 'ladder': 'Inverted ladder',
         'tosscatch': 'Toss-catch', 'hookladder': 'Hook ladder', 'poles': 'Plum poles', 'halfpipe': 'Wheeled loop',
         'trapeze': 'Dual-G1 trapeze', 'spiderman': 'Web swing', 'twinbar': 'Twin high bar', 'climb': 'Overhang dyno'}


def tile_boxes(ts, pick, band, thr=38):
    stack = np.stack(ts).astype(np.int16)
    bg = np.median(stack, axis=0)
    H = ts[0].shape[0]
    out = []
    for i in pick:
        d = np.abs(stack[i] - bg).max(axis=2)
        d[:int(max(band, 0.02) * H) + 2] = 0
        ys, xs = np.nonzero(d > thr)
        out.append(None if len(xs) < 30 else (np.percentile(xs, 1), np.percentile(ys, 1), np.percentile(xs, 99), np.percentile(ys, 99)))
    return out


def follow_crops(ts, pick, band, aspect, pad=0.25, min_h=0.42):
    """Same-size window per tile, centred on that tile's moving robot (fixed camera, so scale is preserved)."""
    H, W = ts[0].shape[:2]
    bx = tile_boxes(ts, pick, band)
    good = [b for b in bx if b is not None]
    need_h = max(max((b[3] - b[1]) * (1 + 2 * pad), (b[2] - b[0]) * (1 + 2 * pad) / aspect) for b in good)
    wh = int(np.clip(max(need_h, min_h * H), 0, H * (1 - band)))
    ww = int(min(W, wh * aspect)); wh = int(ww / aspect)
    crops, last = [], good[0]
    for i, b in zip(pick, bx):
        b = b or last; last = b
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        x0 = int(np.clip(cx - ww / 2, 0, W - ww)); y0 = int(np.clip(cy - wh / 2, band * H, H - wh))
        crops.append(ts[i][y0:y0 + wh, x0:x0 + ww])
    return crops


def fig_filmstrips(out, ncol=5):
    rows = []
    aspect = 1.35
    for t, f, (c, r), pick, mode, band in STRIPS:
        ts = tiles(tdir(t) / f, c, r)
        H, W = ts[0].shape[:2]
        if mode == 'follow':
            rows.append((t, follow_crops(ts, pick, band, aspect)))
            continue
        if mode == 'diff':
            box = fit_box(motion_bbox(ts, pick, band=max(band, 0.02)), W, H, aspect)
            if box[1] < band * H:  # keep the burnt-in label bar out of the crop
                dy = int(band * H) - box[1]
                box = (box[0], box[1] + dy, box[2], min(H, box[3] + dy))
        else:
            bw = int(min(W, 0.80 * H * aspect)); bh = int(bw / aspect)
            box = ((W - bw) // 2, int(0.08 * H), (W - bw) // 2 + bw, int(0.08 * H) + bh)
        x0, y0, x1, y1 = box
        rows.append((t, [ts[i][y0:y1, x0:x1] for i in pick]))
    fig = plt.figure(figsize=(7.16, len(rows) * 0.60 + 0.1))
    gs = fig.add_gridspec(len(rows), ncol + 1, width_ratios=[0.78] + [1] * ncol, hspace=0.06, wspace=0.025,
                          left=0.0, right=1.0, top=1.0, bottom=0.0)
    for i, (t, ims) in enumerate(rows):
        dom = DOMAIN[t]
        ax = fig.add_subplot(gs[i, 0]); ax.axis('off')
        ax.add_patch(plt.Rectangle((0.0, 0.04), 0.045, 0.92, transform=ax.transAxes, color=DOM_C[dom], lw=0))
        ax.text(0.10, 0.64, SHORT.get(t, NICE[t]), transform=ax.transAxes, fontsize=6.2, weight='bold', color=INK, va='center')
        b = bench(t)
        ax.text(0.10, 0.36, f"{b['duration_s']:.2f} s, {len(receipt(t)['solver'].get('phase_durations', {}))} phases",
                transform=ax.transAxes, fontsize=5.4, color=GREY, va='center')
        for j, im in enumerate(ims):
            ax = fig.add_subplot(gs[i, j + 1])
            ax.imshow(im, aspect='auto', interpolation='lanczos')
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color('#cfd3d8'); sp.set_linewidth(0.4); sp.set_visible(True)
    fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)


# ----------------------------------------------------------------------------- physics audit
def all_tasks():
    return [t for d in ORDER for t in ORDER[d] if t not in PENDING]


_BENCH_CACHE = None


def bench(t):
    global _BENCH_CACHE
    if _BENCH_CACHE is None:
        _BENCH_CACHE = {r['task']: r for r in json.loads((OUT / 'benchmarks/anytask_to_bench.json').read_text())['tasks']}
    return _BENCH_CACHE[t]


def norm_sum(F):
    F = np.asarray(F)
    if F.ndim == 1:
        return np.abs(F)
    return np.linalg.norm(F.reshape(len(F), -1, 3), axis=2).sum(axis=1)


def shade_phases(ax, z, t):
    if 'phase_edges' not in z.files:
        return
    e = np.asarray(z['phase_edges'], float)
    for k in range(len(e) - 1):
        if k % 2 == 0:
            ax.axvspan(e[k], e[k + 1], color='#eef0f3', lw=0, zorder=0)


def poles_nominal():
    sw = json.loads((OUT / 'sweeps/poles/sweep.json').read_text())
    return next(r for r in sw['results'] if r['value'] == 0.85)['audit_250hz']


def fig_physics(out):
    ts = all_tasks()
    fig = plt.figure(figsize=(7.16, 4.25))
    gs = fig.add_gridspec(2, 6, hspace=0.62, wspace=1.15, height_ratios=[1, 1.0], left=0.06, right=0.99, top=0.95, bottom=0.10)
    # (a) actuator ratios (strict parity with tab_anytask_body.tex / anytask_to_bench.json)
    ax = fig.add_subplot(gs[0, 0:3])
    x = np.arange(len(ts))
    tau, pm, vel = [], [], []
    for t in ts:
        b = bench(t)
        a, a250 = b['audit'], b.get('audit_250hz') or {}
        tau.append(float(a['max_tau_ratio']))
        pm.append(float(a['max_pmsm_ratio']))
        vel.append(max([float(v) for k, v in a250.items() if k.endswith('max_vel_ratio') and v is not None] or [np.nan]))
    w = 0.27
    ax.bar(x - w, tau, w, color='#0072B2', label='$|\\tau|/\\tau_{\\max}$')
    ax.bar(x, pm, w, color='#E69F00', label='PMSM envelope')
    ax.bar(x + w, vel, w, color='#9aa3ad', label='$|\\dot q|/\\dot q_{\\max}$')
    ax.axhline(1.0, color='k', lw=0.5, ls=':')
    ax.set_xticks(x); ax.set_xticklabels(ts, rotation=55, ha='right', rotation_mode='anchor', fontsize=5.2)
    for lab, t in zip(ax.get_xticklabels(), ts):
        lab.set_color(DOM_C[DOMAIN[t]])
    ax.set_ylim(0, 1.42); ax.set_ylabel('Peak ratio (250 Hz)')
    ax.legend(ncol=3, frameon=False, loc='upper left', fontsize=5.2, handlelength=1.0, columnspacing=0.8, borderaxespad=0.0)
    ax.set_title('(a) Actuator utilization', loc='left')
    # (b) residual + penetration (strict parity with tab_anytask_body.tex / anytask_to_bench.json)
    ax = fig.add_subplot(gs[0, 3:6])
    pen_keys = ('max_self_pen_mm', 'max_env_pen_mm', 'max_mujoco_self_pen_mm', 'max_mujoco_env_pen_mm')
    res, pen = [], []
    for t in ts:
        a = bench(t)['audit']
        res.append(float(a['max_base_wrench_mg']))
        pen.append(max([float(a[k]) for k in pen_keys if a.get(k) is not None] or [0.0]))
    ax.bar(x - 0.2, res, 0.38, color='#009E73', label='peak base residual [mg]')
    ax2 = ax.twinx(); ax2.spines['right'].set_visible(True)
    ax2.bar(x + 0.2, pen, 0.38, color='#CC79A7', label='max MuJoCo penetration [mm]')
    ax.set_ylabel('Base residual [mg]', color='#009E73'); ax2.set_ylabel('Penetration [mm]', color='#CC79A7')
    ax.set_ylim(0, 0.85); ax2.set_ylim(0, 145)
    ax.set_xticks(x); ax.set_xticklabels(ts, rotation=55, ha='right', rotation_mode='anchor', fontsize=5.2)
    for lab, t in zip(ax.get_xticklabels(), ts):
        lab.set_color(DOM_C[DOMAIN[t]])
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, loc='upper left', fontsize=5.2, borderaxespad=0.0)
    ax.set_title('(b) Dynamic consistency and clearance', loc='left')
    # (c)-(e) contact force time series
    series = [
        ('wallbounce', [('F_floor', 'floor', '#0072B2'), ('F_wall', 'walls', '#D55E00')]),
        ('twinbar', [('F_bar1', 'bar 1', '#0072B2'), ('F_bar2', 'bar 2', '#D55E00'), ('F_land', 'landing', '#009E73')]),
        ('trapeze', [('Fcat', 'catch (wrists)', '#882255'), ('Tc', 'catcher cable', '#0072B2'), ('Tf', 'flyer cable', '#E69F00')]),
    ]
    for k, (t, chans) in enumerate(series):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        z = np.load(tdir(t) / 'trajectory_250hz.npz', allow_pickle=True)
        tt = z['t']
        shade_phases(ax, z, tt)
        for key, lbl, c in chans:
            F = z[key]
            y = np.abs(F).sum(axis=1) if key in ('Tc', 'Tf') else norm_sum(F)
            ax.plot(tt, y / MG_G1, color=c, lw=0.8, label=lbl)
        ax.set_xlabel('Time [s]'); ax.set_ylabel('Force [body weight]' if k == 0 else '')
        ax.set_xlim(tt[0], tt[-1])
        ax.legend(frameon=False, fontsize=5.0, loc='upper right' if t != 'trapeze' else 'upper left', handlelength=1.2, borderaxespad=0.0)
        ax.set_title(f"({'cde'[k]}) {NICE[t]}", loc='left')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def fig_phases(out):
    """Phase schedule of every task, and NLP size vs. solve time."""
    ts = all_tasks()
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 1.95), gridspec_kw=dict(width_ratios=[1.75, 1], wspace=0.28))
    ax = axs[0]
    for i, t in enumerate(ts[::-1]):
        pdur = receipt(t)['solver'].get('phase_durations', {})
        left = 0.0
        c = DOM_C[DOMAIN[t]]
        for j, (name, d) in enumerate(pdur.items()):
            ax.barh(i, d, left=left, height=0.7, color=c, alpha=0.95 if j % 2 == 0 else 0.45, lw=0)
            left += d
        ax.text(left + 0.3, i, f'{len(pdur)}', va='center', fontsize=5.0, color=GREY)
    ax.set_yticks(range(len(ts))); ax.set_yticklabels(ts[::-1], fontsize=5.4)
    for lab, t in zip(ax.get_yticklabels(), ts[::-1]):
        lab.set_color(DOM_C[DOMAIN[t]])
    ax.set_xlim(0, 11.6); ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel('Time [s] (alternating shades = consecutive phases; number = phase count)')
    ax.set_title('(a) Optimized contact-phase schedules', loc='left')
    ax.tick_params(axis='y', length=0)
    ax = axs[1]
    pts = []
    for t in ts:
        b = bench(t)
        nx, wall = b['nx'] / 1e3, b['total_s'] / 60.0
        lbl = t + (f" ({b['n_ipopt_calls']} NLPs)" if b['n_ipopt_calls'] > 1 else '')
        ax.scatter(nx, wall, s=12, color=DOM_C[DOMAIN[t]], edgecolor='white', lw=0.3, zorder=3)
        pts.append([nx, wall, np.log10(nx), np.log10(wall), lbl])
    # Deterministic log-space label placement with per-side non-overlapping nudging
    left_set = {'vault', 'poles', 'wallflip', 'diving', 'thomas', 'webster'}
    pts_l, pts_r = [], []
    for p in pts:
        name = p[4].split()[0]
        if name in left_set:
            pts_l.append(p)
        else:
            pts_r.append(p)
    def _spread(group, min_dy=0.095, y_lo=np.log10(3.5), y_hi=np.log10(190.0)):
        group.sort(key=lambda p: (p[3], p[2]))
        ly = [p[3] for p in group]
        for _ in range(50):
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    if abs(group[i][2] - group[j][2]) < 0.30 and abs(ly[j] - ly[i]) < min_dy:
                        delta = 0.5 * (min_dy - abs(ly[j] - ly[i]))
                        ly[i] -= delta; ly[j] += delta
            ly = [min(max(y, y_lo), y_hi) for y in ly]
        return ly
    for p, ylog in zip(pts_l, _spread(pts_l)):
        ax.text(p[0] * 0.93, 10 ** ylog, p[4], fontsize=4.6, va='center', ha='right')
    for p, ylog in zip(pts_r, _spread(pts_r)):
        ax.text(p[0] * 1.07, 10 ** ylog, p[4], fontsize=4.6, va='center', ha='left')
    ax.set_xscale('log'); ax.set_yscale('log')
    for a_ in (ax.xaxis, ax.yaxis):
        a_.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        a_.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([10, 15, 25, 40, 70, 120, 220]); ax.set_yticks([3, 5, 10, 20, 50, 100, 180])
    max_nx = max(p[0] for p in pts)
    max_wall = max(p[1] for p in pts)
    ax.set_xlim(8.0, max(250, max_nx * 1.18)); ax.set_ylim(3.0, max(210, max_wall * 1.42))
    ax.set_xlabel('Cumulative NLP variables $n_x$ [$\\times 10^3$]'); ax.set_ylabel('Wall time [min]')
    ax.set_title('(b) NLP size vs. cold-start solve', loc='left')
    for d, c in DOM_C.items():
        ax.scatter([], [], s=8, color=c, label=d)
    ax.legend(frameon=False, loc='upper left', fontsize=5.2, handletextpad=0.2, borderaxespad=0.0)
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------- poles sweep / contact analysis
def fig_sweep(out):
    """Single-column figure: the three solved poles friction variants (mu = 0.75 / 0.85 / 0.95)."""
    sw = json.loads((OUT / 'sweeps/poles/sweep.json').read_text())
    cols = ('#D55E00', '#009E73', '#882255')
    fig, axs = plt.subplots(2, 1, figsize=(3.45, 2.95), gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.66))
    ax = axs[0]
    for r, c in zip(sw['results'], cols):
        mu = r['value']
        z = np.load(OUT / 'sweeps/poles' / f'traj_mu{mu:.2f}.npz', allow_pickle=True)
        F = z['F_foot'].reshape(len(z['t']), -1, 3)
        fz = F[..., 2]; ft = np.linalg.norm(F[..., :2], axis=2)
        with np.errstate(invalid='ignore', divide='ignore'):
            ratio = np.where(fz > 20.0, ft / fz, np.nan)  # loaded sole points only (f_z > 20 N)
        mreq = np.full(len(fz), np.nan)
        ok = np.isfinite(ratio).any(axis=1)
        mreq[ok] = np.nanmax(ratio[ok], axis=1)
        tt = z['t'] - z['t'][0]
        ax.plot(tt, mreq, color=c, lw=0.65, alpha=0.9, label=f'demand, $\\mu$ = {mu:.2f}')
        ax.axhline(mu, color=c, lw=0.6, ls='--')
    ax.set_ylim(0, 1.3); ax.set_xlim(left=0); ax.set_xlabel('Time [s]'); ax.set_ylabel('$\\max_i \\|f_{t,i}\\|/f_{z,i}$')
    ax.legend(frameon=False, loc='upper right', fontsize=4.9, ncol=3, columnspacing=0.6, handlelength=1.2, borderaxespad=0.0)
    ax.set_title(f"(a) Friction demand of each solved variant ($n_x$ = {sw['results'][0]['nx']:,})", loc='left')
    ax = axs[1]
    x = np.arange(len(sw['results']))
    a = [r['audit_250hz'] for r in sw['results']]
    mets = [('$|\\tau|/\\tau_{\\max}$', [v['max_tau_ratio'] for v in a]), ('PMSM', [v['max_pmsm_ratio'] for v in a]),
            ('CoP / cap', [v['max_pole_cop_radius_m'] / v['pole_cap_radius_m'] for v in a])]
    w = 0.26
    for k, ((lab, vals), c) in enumerate(zip(mets, ('#0072B2', '#E69F00', '#9aa3ad'))):
        ax.bar(x + (k - 1) * w, vals, w, color=c, label=lab)
    for i, r in enumerate(sw['results']):
        ax.text(i, 1.03, f"{r['iters']} it, {r['wall_s'] / 60:.1f} min", ha='center', fontsize=4.9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"$\\mu$ = {r['value']:.2f}" for r in sw['results']])
    ax.set_ylim(0, 1.48); ax.set_yticks([0, 0.5, 1.0]); ax.set_ylabel('Peak ratio (250 Hz)')
    ax.legend(frameon=False, loc='upper center', fontsize=4.9, ncol=3, borderaxespad=0.0)
    ax.set_title('(b) Cold-start solves and audit receipts', loc='left')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def main():
    import sys
    setup()
    which = set(sys.argv[1:]) or {'overview', 'filmstrips', 'physics', 'phases', 'sweep'}
    if 'overview' in which:
        fig_overview(FIG / 'anytask_overview.pdf')
    if 'filmstrips' in which:
        fig_filmstrips(FIG / 'anytask_filmstrips.pdf')
    if 'physics' in which:
        fig_physics(FIG / 'anytask_physics_audit.pdf')
    if 'phases' in which:
        fig_phases(FIG / 'anytask_phases.pdf')
    if 'sweep' in which:
        fig_sweep(FIG / 'anytask_sweep.pdf')
    print('done', sorted(which))


if __name__ == '__main__':
    main()
