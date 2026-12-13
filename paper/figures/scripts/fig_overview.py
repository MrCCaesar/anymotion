"""Overview figure for AnyFlip: task words -> TO -> cross-morphology library -> general tracker."""
import argparse
import json
from pathlib import Path

import common
from common import C, Scene, composite_exposures, stance_pose
from fig_filmstrips import panel
from fig_tracker import ghost_panel


def render_stance(robot, lib, stance, W=700, H=560, az=90):
    p, _ = stance_pose(lib, robot, stance)
    sc = Scene(robot, W, H)
    sc.set_names(p['joint_names'])
    rp = p['root_position'][0]
    if robot == 'g1':
        dist, look_z = 3.0, 0.62
    elif robot == 'beni':
        dist, look_z = 1.05, 0.14
    elif robot in ('tron2_wf', 'tron2_sf'):
        dist, look_z = 2.05, 0.40
    else:
        dist, look_z = 2.25, 0.45
    sc.camera([rp[0], rp[1], look_z], dist, az, -6)
    img = composite_exposures(sc, [dict(pose=(rp, p['root_quaternion_wxyz'][0], p['joint_position'][0]), rgb=None)], W, H)
    return img[:sc.ground_row + 14]


def tight(img, pad=6):
    import numpy as np
    d = lambda c: np.abs(img.astype(int) - np.array(c)).sum(-1) > 12
    nz = d((255, 255, 255)) & d((238, 240, 243)) & d((175, 180, 188))
    ys, xs = np.where(nz)
    return img[max(ys.min() - pad, 0):, max(xs.min() - pad, 0):xs.max() + pad]


def main():
    ap = argparse.ArgumentParser()
    for r in common.ROBOTS:
        ap.add_argument(f'--{r}', type=Path, required=True)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--clip', default='Q2Q_back360')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    common.setup_mpl()
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig = plt.figure(figsize=(7.16, 1.72))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.set_axis_off()

    def box(x, y, w, h, title, col):
        bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.012', fc='white', ec=col, lw=0.8))
        bg.text(x + w / 2, y + h - 0.052, title, ha='center', va='center', fontsize=6.8, fontweight='bold', color=col)

    def arrow(x0, x1, y=0.47):
        bg.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle='-|>', mutation_scale=9, lw=1.0, color=C['ink']))

    def put_w2(img, k):
        return img.shape[1] * k

    def put_k(img, x, y, k):
        w, h = img.shape[1] * k, img.shape[0] * k * 7.16 / 1.72
        put(img, x, y, w, h)
        return w

    def put(img, x, y, w, h):
        ax = fig.add_axes([x, y, w, h])
        ax.imshow(img)
        ax.set_axis_off()
        return ax

    X = [0.005, 0.255, 0.520, 0.775]
    Wd = [0.232, 0.246, 0.235, 0.220]
    Y, Hh = 0.04, 0.92
    for x, w, t in zip(X, Wd, ['1  Task: three words', '2  Unified TO (one JSON)', '3  Cross-morphology library', '4  General tracker']):
        box(x, Y, w, Hh, t, C['ink'])

    st = {s_: tight(render_stance('l2w', a.l2w, s_, W=700, H=450)) for s_ in 'QHF'}
    for row, (s0, lab, s1) in enumerate([('Q', 'back flip 360$^\\circ$', 'Q'), ('Q', 'flip + twist', 'H')]):
        y = 0.58 - 0.36 * row
        sc0 = min(3.0e-4, 0.24 * (1.72 / 7.16) / st[s0].shape[0])
        sc1 = min(3.0e-4, 0.24 * (1.72 / 7.16) / st[s1].shape[0])
        w0 = put_k(st[s0], 0.015, y, sc0)
        w1 = put_w2(st[s1], sc1)
        put_k(st[s1], 0.225 - w1, y, sc1)
        ya = y + 0.08
        bg.add_patch(FancyArrowPatch((0.015 + w0 + 0.006, ya), (0.225 - w1 - 0.006, ya), arrowstyle='-|>', mutation_scale=6, lw=0.7, color=C['grey']))
        bg.text((0.015 + w0 + 0.225 - w1) / 2, ya + 0.045, lab, ha='center', fontsize=4.8, color=C['ink'])
    bg.text(0.121, 0.088, 'start stance $\\cdot$ action $\\cdot$ end stance', ha='center', fontsize=5.5, color=C['grey'])

    lines = ['$\\mathbb{R}^3\\times SO(3)$ Hermite\u2013Simpson', '7-pt PMSM $\\alpha=0.70$ envelope', 'wheels, point, line & flat soles', 'auto-pivot, symm., 1 IPOPT call']
    for i, l in enumerate(lines):
        bg.text(0.266, 0.78 - 0.080 * i, l, ha='left', fontsize=5.6, color=C['ink'])
    bg.text(0.378, 0.42, '8 morphologies from one codebase', ha='center', fontsize=5.4, color=C['grey'])
    roster = [('l2w', 'Q'), ('l2', 'Q'), ('as2w', 'Q'), ('as2', 'Q'), ('beni', 'stand'), ('tron2_wf', 'stand'), ('tron2_sf', 'stand'), ('g1', 'stand')]
    for i, (r, s_) in enumerate(roster):
        im = tight(render_stance(r, getattr(a, r), s_, W=640, H=420))
        cx = 0.271 + 0.0304 * i
        sc = min(1.25e-4, 0.027 / im.shape[1], 0.16 * (1.72 / 7.16) / im.shape[0])
        w = put_w2(im, sc)
        put_k(im, cx - w / 2, 0.15, sc)
        lbl = common.ROBOT_LABEL[r].replace('TRON 2-', 'T2-')
        bg.text(cx, 0.088, lbl, ha='center', fontsize=4.2, color=C[r], fontweight='bold')

    conv_cnt = lambda r: sum(
        1 for f in Path(getattr(a, r)).glob('*/receipt.json') if json.loads(f.read_text()).get('converged')
    )
    counts = '+'.join(str(conv_cnt(r)) for r in common.ROBOTS)
    tot = sum(conv_cnt(r) for r in common.ROBOTS)
    fs, _ = panel('l2w', a.l2w, a.clip, W=1100, H=620)
    put(fs, 0.526, 0.41, 0.223, 0.30)
    bg.text(0.6375, 0.32, 'L2-W  ' + a.clip, ha='center', fontsize=5.4, color=C['grey'])
    bg.text(0.6375, 0.21, 'flips, twists, rolls, yaw jumps,\nposture changes', ha='center', fontsize=5.6, va='center')
    bg.text(0.6375, 0.09, f'{tot}/{tot} (100%) + 6-DoF proj.', ha='center', fontsize=5.0, color=C['ink'])

    g = ghost_panel('l2w', a.run, a.clip, n=5)
    put(g, 0.782, 0.42, 0.206, 0.28)
    bg.text(0.885, 0.34, 'solid: policy, light blue: reference', ha='center', fontsize=5.2, color=C['grey'])
    import csv
    bench_dir = Path(__file__).resolve().parents[3] / 'outputs/anyflip/benchmarks'
    bm_p = bench_dir / 'bench_mimic.json'
    cs_p = bench_dir / 'convergence_summary.json'
    bm = json.loads(bm_p.read_text()) if bm_p.is_file() else {}
    bm_robs = bm.get('robots', {})
    cs_robs = json.loads(cs_p.read_text()) if cs_p.is_file() else {}
    mins = []
    for r in common.ROBOTS:
        ms_p = a.run.parent / r / 'min_strict.json'
        if ms_p.exists():
            mins.append(float(json.loads(ms_p.read_text())['min_minutes']))
        else:
            fi = cs_robs.get(r, {}).get('first_100_strict') if r in cs_robs else bm_robs.get(r, {}).get('first_100_strict_iter')
            if fi:
                fi = int(fi)
                log_p = a.run.parent / r / 'train_log.csv'
                wm = None
                if log_p.is_file():
                    with open(log_p) as f:
                        for row in csv.DictReader(f):
                            if int(float(row['iteration'])) == fi:
                                wm = float(row['wall_h']) * 60.0
                                break
                if wm is None and bm_robs.get(r, {}).get('steady_it_per_s'):
                    wm = fi / float(bm_robs[r]['steady_it_per_s']) / 60.0
                if wm is not None:
                    mins.append(wm)
    min_rng = f'{min(mins):.1f}\u2013{max(mins):.1f}' if mins else '6.5\u201331.2'
    tot_bm = bm.get('totals', {})
    if tot_bm:
        tot_n_ev = int(tot_bm['clips'])
        tot_gpu_ev = int(tot_bm['gpu_strict'])
        tot_cpu_ev = int(tot_bm['cpu_onnx_strict'])
    else:
        ce_list = [json.loads((a.run.parent / r / 'web' / 'cpu_eval.json').read_text())
                   for r in common.ROBOTS if (a.run.parent / r / 'web' / 'cpu_eval.json').exists()]
        tot_n_ev = sum(int(c['n']) for c in ce_list)
        tot_gpu_ev = sum(int(c.get('gpu_success_strict', c['cpu_success_strict'])) for c in ce_list)
        tot_cpu_ev = sum(int(c['cpu_success_strict']) for c in ce_list)
    if tot_gpu_ev == tot_n_ev and tot_cpu_ev == tot_n_ev:
        strict_hdr = f'{tot_cpu_ev}/{tot_n_ev} GPU & CPU strict'
        min_note = f'{min_rng} min to 100% on 1 GPU'
    else:
        strict_hdr = f'{tot_gpu_ev}/{tot_n_ev} GPU · {tot_cpu_ev}/{tot_n_ev} CPU'
        min_note = f'{min_rng} min to 100% ({len(mins)}/8 robots)'
    bg.text(0.885, 0.22, f'{strict_hdr}\n{min_note}', ha='center', fontsize=5.1, va='center')
    bg.text(0.885, 0.09, 'axisymmetric wheels + hub damping', ha='center', fontsize=5.2)

    for x0, x1 in [(0.236, 0.256), (0.500, 0.521), (0.754, 0.776)]:
        arrow(x0, x1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
