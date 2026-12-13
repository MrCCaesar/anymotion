"""Tracker figure: ghost-overlay stills (policy rollout vs reference) and per-family results across all robots."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

import common
from common import C, Scene, cam_basis, composite_exposures, crop

FAMS = ['pitch', 'twist', 'roll', 'jump', 'transition']
FAM_LABEL = {'pitch': 'flip', 'twist': 'twist', 'roll': 'side', 'jump': 'jump', 'transition': 'trans.'}
HEX = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def ghost_panel(robot, run, clip, W=1100, H=560, n=5):
    z = np.load(Path(run) / 'rollouts' / f'{clip}.npz')
    sc = Scene(robot, W, H)
    sc.set_names(z['joint_names'])
    N = len(z['frame'])
    dz = np.abs(z['ref_root_pos'][:, 2] - z['ref_root_pos'][0, 2])
    drot = np.abs(z['ref_root_quat_wxyz'] @ z['ref_root_quat_wxyz'][0])
    act = np.where((dz > 0.02) | (drot < 0.995))[0]
    lo = max(int(act[0]) - 2, 0) if len(act) else int(0.12 * N)
    hi = min(int(act[-1]) + 2, N - 1) if len(act) else int(0.86 * N)
    ks = np.linspace(lo, hi, n).round().astype(int)
    az = 0 if ('left' in clip or 'right' in clip) else 90
    _, right, _ = cam_basis(az, 0)
    if robot == 'beni':
        step, dist, dz = (0.28 if az == 90 else 0.24), 1.45, 0.03
    elif robot in ('tron2_wf', 'tron2_sf'):
        step, dist, dz = (0.58 if az == 90 else 0.46), 3.2, 0.08
    elif robot == 'g1':
        step, dist, dz = (0.90 if az == 90 else 0.75), 4.6, 0.1
    else:
        step, dist, dz = (0.62 if az == 90 else 0.50), 3.5, 0.1
    ctr = (n - 1) / 2
    fr = []
    for i, k in enumerate(ks):
        dx = (i - ctr) * step * right
        fr.append(dict(pose=(z['root_pos'][k], z['root_quat_wxyz'][k], z['joint_pos'][k]), dx=dx, rgb=HEX('#4b5563')))
        fr.append(dict(pose=(z['ref_root_pos'][k], z['ref_root_quat_wxyz'][k], z['ref_joint_pos'][k]), dx=dx, rgb=HEX('#56B4E9'), alpha=0.5))
    top = max(z['root_pos'][:, 2].max(), z['ref_root_pos'][:, 2].max())
    c0 = z['ref_root_pos'].mean(0) * [1, 1, 0]
    sc.camera(c0 + [0, 0, 0.45 * top + dz], dist, az, -6)
    return crop(composite_exposures(sc, fr, W, H), pad=10)


def write_numbers(runs, idx, path):
    tag = dict(l2w='L', l2='Lp', as2w='A', as2='Ap', beni='B', tron2_wf='Tw', tron2_sf='Tp', g1='G')
    m = []
    tot_clips, tot_tracked, tot_strict, tot_cpu_strict, tot_agree = 0, 0, 0, 0, 0
    mins_total, mins_strict, cpu_diff_meds = [], [], []
    for r, d in runs.items():
        t, cl = tag[r], idx[r]['clips']
        ok = [c for c in cl if c['tracked_to_end']]
        e = np.array([c['ori_end_deg'] for c in ok]) if ok else np.zeros(0)
        drot_abs = np.array([abs(c['drot_deg']) for c in ok]) if ok else np.zeros(0)
        ori_m = np.array([c['ori_max_deg'] for c in ok]) if ok else np.zeros(0)
        z_cm = 100.0 * np.array([c['z_max_m'] for c in ok]) if ok else np.zeros(0)
        tot_clips += idx[r]['n_clips']
        tot_tracked += idx[r]['n_tracked_to_end']
        tot_strict += idx[r]['n_success_strict']
        put = lambda k, v: m.append(rf'\newcommand{{\trk{t}{k}}}{{{v}}}')
        put('clips', idx[r]['n_clips'])
        put('tracked', idx[r]['n_tracked_to_end'])
        put('strict', idx[r]['n_success_strict'])
        put('oriMed', f'{np.median(e):.1f}' if len(e) else '0.0')
        put('oriPninety', f'{np.percentile(e, 90):.1f}' if len(e) else '0.0')
        put('oriMax', f'{e.max():.1f}' if len(e) else '0.0')
        put('drotMed', f'{np.median(drot_abs):.1f}' if len(drot_abs) else '0.0')
        put('drotMax', f'{drot_abs.max():.1f}' if len(drot_abs) else '0.0')
        put('oriMaxMed', f'{np.median(ori_m):.1f}' if len(ori_m) else '0.0')
        put('oriMaxPninety', f'{np.percentile(ori_m, 90):.1f}' if len(ori_m) else '0.0')
        put('legMed', f"{np.median([c['leg_q_err_deg'] for c in ok]):.1f}" if ok else '0.0')
        put('zMed', f"{np.median(z_cm):.1f}" if len(z_cm) else '0.0')
        put('zMax', f"{z_cm.max():.1f}" if len(z_cm) else '0.0')
        for f_ in FAMS:
            v = idx[r]['by_family'].get(f_, {'success_strict': 0, 'clips': 0})
            put(f'{f_}OK', v['success_strict'])
            put(f'{f_}N', v['clips'])
        fails = [c['clip'].replace('_', r'\_') for c in cl if not c['success_strict']]
        put('failed', ', '.join(fails) if fails else 'none')
        tf = Path(d) / 'time.txt'
        mm = re.search(r'(\d+) min (\d+) s', tf.read_text()) if tf.exists() else None
        if mm:
            m_val = int(mm[1]) + int(mm[2]) / 60
            mins_total.append(m_val)
            put('minutes', f'{m_val:.0f}')
        else:
            put('minutes', '?')
        ms_p = Path(d) / 'min_strict.json'
        if ms_p.exists():
            ms = json.loads(ms_p.read_text())
            min_m = float(ms['min_minutes'])
            mins_strict.append(min_m)
            put('minMinutes', f'{min_m:.1f}')
            put('minIter', int(ms['min_iter']))
        else:
            put('minMinutes', '?')
            put('minIter', '?')
        ce_p = Path(d) / 'web' / 'cpu_eval.json'
        ce = json.loads(ce_p.read_text()) if ce_p.exists() else None
        cpu_ok = int(ce['cpu_success_strict']) if ce else idx[r]['n_success_strict']
        agree = int(ce['agree']) if ce else idx[r]['n_clips']
        tot_cpu_strict += cpu_ok
        tot_agree += agree
        put('cpuStrict', cpu_ok)
        put('agree', agree)
        if ce and ce.get('clips'):
            cd = sorted(abs(float(v['drot']) - float(v['gpu_drot_deg'])) for v in ce['clips'].values())
        else:
            cd = [0.0]
        cd_med = float(np.median(cd))
        cd_p90 = float(np.percentile(cd, 90))
        cpu_diff_meds.append(cd_med)
        put('cpuDrotMed', f'{cd_med:.2f}')
        put('cpuDrotPninety', f'{cd_p90:.2f}')
    m.append(rf'\newcommand{{\trkTotalClips}}{{{tot_clips}}}')
    m.append(rf'\newcommand{{\trkTotalTracked}}{{{tot_tracked}}}')
    m.append(rf'\newcommand{{\trkTotalStrict}}{{{tot_strict}}}')
    m.append(rf'\newcommand{{\trkTotalCpuStrict}}{{{tot_cpu_strict}}}')
    m.append(rf'\newcommand{{\trkTotalAgree}}{{{tot_agree}}}')
    m.append(rf"\newcommand{{\trkMinMinutesLo}}{{{f'{min(mins_strict):.1f}' if mins_strict else '?'}}}")
    m.append(rf"\newcommand{{\trkMinMinutesHi}}{{{f'{max(mins_strict):.1f}' if mins_strict else '?'}}}")
    m.append(rf"\newcommand{{\trkMinutesLo}}{{{f'{min(mins_total):.0f}' if mins_total else '?'}}}")
    m.append(rf"\newcommand{{\trkMinutesHi}}{{{f'{max(mins_total):.0f}' if mins_total else '?'}}}")
    m.append(rf"\newcommand{{\trkCpuDrotMedLo}}{{{f'{min(cpu_diff_meds):.2f}' if cpu_diff_meds else '?'}}}")
    m.append(rf"\newcommand{{\trkCpuDrotMedHi}}{{{f'{max(cpu_diff_meds):.2f}' if cpu_diff_meds else '?'}}}")
    path.write_text('% generated by fig_tracker.py\n' + '\n'.join(m) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True, help='robot=RUN_DIR')
    ap.add_argument('--ghost', action='append', default=[], help='robot:clip')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    runs = dict(x.split('=', 1) for x in a.run)
    idx = {r: json.loads((Path(d) / 'rollouts' / 'index.json').read_text()) for r, d in runs.items()}
    write_numbers(runs, idx, a.out.parent / 'numbers_tracker.tex')
    common.setup_mpl()
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7.16, 1.96))
    gs = fig.add_gridspec(2, 3, left=0.058, right=0.995, top=0.935, bottom=0.225, hspace=0.28, wspace=0.26,
                          height_ratios=[0.78, 1.18], width_ratios=[1.16, 1.0, 0.94])
    top = gs[0, :].subgridspec(1, min(3, max(2, len(a.ghost))), wspace=0.03)
    for i, g in enumerate(a.ghost[:3]):
        r, clip = g.split(':')
        ax = fig.add_subplot(top[0, i])
        ax.imshow(ghost_panel(r, runs[r], clip, n=5))
        ax.set_axis_off()
        ax.set_title(f'{common.ROBOT_LABEL[r]}  {clip.replace("_approx", "")}', fontsize=6.6, pad=1, color=C['ink'])

    keys = [r for r in common.ROBOTS if r in runs]
    ax = fig.add_subplot(gs[1, 0])
    z_lists = [[100.0 * c['z_max_m'] for c in idx[r]['clips'] if c['tracked_to_end']] for r in keys]
    pos = np.arange(len(keys))
    bp = ax.boxplot(
        z_lists, positions=pos, widths=0.58, patch_artist=True, whis=(5, 95),
        flierprops=dict(marker='.', ms=2.2, markerfacecolor=C['grey'], markeredgewidth=0, alpha=0.55),
        medianprops=dict(color=C['ink'], lw=1.0),
        whiskerprops=dict(color=C['grey'], lw=0.7),
        capprops=dict(color=C['grey'], lw=0.7),
    )
    for patch, r in zip(bp['boxes'], keys):
        patch.set_facecolor(C[r])
        patch.set_alpha(0.75)
        patch.set_edgecolor(C[r])
        patch.set_linewidth(0.7)
        ax.plot([], [], color=C[r], lw=2.0, label=common.ROBOT_LABEL[r])
    ax.axhline(10.0, color=C['v3'], ls='--', lw=0.8, zorder=1)
    ax.text(len(keys) - 0.52, 9.55, '10 cm strict limit', ha='right', va='top', fontsize=5.8, color=C['v3'])
    short_lbl = {'tron2_wf': 'T2-WF', 'tron2_sf': 'T2-SF'}
    ax.set_xticks(pos)
    ax.set_xticklabels([short_lbl.get(r, common.ROBOT_LABEL[r]) for r in keys], rotation=20, ha='right', fontsize=5.9)
    ax.tick_params(axis='x', pad=1.0)
    ax.tick_params(axis='y', labelsize=6.2)
    ax.set_ylim(0, 10.8)
    ax.set_ylabel(r'peak $e_z$ [cm]', fontsize=6.6)

    ax1 = fig.add_subplot(gs[1, 1])
    x = np.arange(len(FAMS))
    w = 0.84 / len(keys)
    for j, r in enumerate(keys):
        cl = idx[r]['clips']
        pairs = [(xi, [c['ori_end_deg'] for c in cl if c['family'] == f and c['tracked_to_end']]) for xi, f in zip(x, FAMS)]
        pairs = [(xi, d) for xi, d in pairs if d]
        if pairs:
            pos = [xi + (j - (len(keys) - 1) / 2) * w for xi, _ in pairs]
            data = [d for _, d in pairs]
            bp = ax1.boxplot(data, positions=pos, widths=w * 0.85, patch_artist=True, showfliers=True,
                             flierprops=dict(marker='.', markersize=1.4, markeredgecolor=C[r]), medianprops=dict(color='white', lw=0.7),
                             whiskerprops=dict(color=C[r], lw=0.5), capprops=dict(color=C[r], lw=0.5), boxprops=dict(lw=0))
            for b in bp['boxes']:
                b.set_facecolor(C[r])
    ax1.set_xlim(-0.5, len(FAMS) - 0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([FAM_LABEL[f] for f in FAMS], fontsize=6.2)
    ax1.tick_params(axis='y', labelsize=6.2)
    ax1.set_yscale('log')
    ax1.axhline(30, color=C['ink'], lw=0.6, ls='--')
    ax1.text(len(FAMS) - 0.5, 33, '30$^\\circ$ limit', fontsize=5.8, ha='right')
    ax1.set_ylabel('final attitude err. [deg]', fontsize=6.6)

    bench_dir = Path(__file__).resolve().parents[3] / 'outputs/anyflip/benchmarks'
    bm_p = bench_dir / 'bench_mimic.json'
    cs_p = bench_dir / 'convergence_summary.json'
    bm_robs = json.loads(bm_p.read_text()).get('robots', {}) if bm_p.is_file() else {}
    cs_robs = json.loads(cs_p.read_text()) if cs_p.is_file() else {}
    ax2 = fig.add_subplot(gs[1, 2])
    for r in keys:
        rows = list(csv.DictReader(open(Path(runs[r]) / 'train_log.csv')))
        iters = np.array([int(float(q['iteration'])) for q in rows])
        t = np.array([float(q['wall_h']) * 60 for q in rows])
        ret = np.array([float(q['ep_ret_norm']) for q in rows])
        ema = np.empty_like(ret)
        ema[0] = ret[0]
        for k in range(1, len(ret)):
            ema[k] = 0.20 * ret[k] + 0.80 * ema[k - 1]
        ax2.plot(t, ret, color=C[r], lw=0.45, alpha=0.22)
        ax2.plot(t, ema, color=C[r], lw=1.05, label=common.ROBOT_LABEL[r])
        ms_p = Path(runs[r]) / 'min_strict.json'
        first_it = None
        if ms_p.exists():
            first_it = int(json.loads(ms_p.read_text())['min_iter'])
        elif r in cs_robs:
            if cs_robs[r].get('first_100_strict'):
                first_it = int(cs_robs[r]['first_100_strict'])
        elif r in bm_robs and bm_robs[r].get('first_100_strict_iter'):
            first_it = int(bm_robs[r]['first_100_strict_iter'])
        if first_it is not None and len(t):
            k = int(np.argmin(np.abs(iters - first_it)))
            ax2.plot(t[k], ema[k], marker='o', ms=3.5, color=C[r], mec='white', mew=0.55, zorder=5)
    ax2.text(0.98, 0.04, r'$\bullet$ first 100% strict', transform=ax2.transAxes,
             ha='right', va='bottom', fontsize=5.8, color=C['ink'],
             bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.82))
    ax2.set_xlabel('training time [min]', fontsize=6.6)
    ax2.set_ylabel('norm. ep. return', fontsize=6.6)
    ax2.tick_params(labelsize=6.2)

    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=min(8, len(keys)), loc='lower center', bbox_to_anchor=(0.52, 0.005),
               fontsize=6.0, handlelength=1.0, columnspacing=0.85, handletextpad=0.35)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
