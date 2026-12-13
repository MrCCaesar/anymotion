"""Actuator torque-speed (T-N) envelope figures of the AnyMotion paper (CPU only).

  python fig_tn.py anyflip     -> anyto_tn_envelope.pdf + numbers_tn.tex
      normalized T-N density of all 489 AnyFlip TO solutions (8 robots, 250 Hz dense.npz), one joint in
      physical units, and the CDF of the per-task peak envelope ratio
  python fig_tn.py wallbounce  -> anytask_tn_wallbounce.pdf + numbers_tn_wallbounce.tex
      full T-N analysis of the G1 wall-bounce: all 29 joints in the normalized plane (phase colored), peak
      ratios over time, and physical-unit T-N plots of the eight most loaded joints. Joint torques are
      recomputed with the task's own 250 Hz audit (anytask.tasks.parkour.wallbounce.audit_trajectory) on the
      unified-compiler benchmark run (outputs/anytask/benchmarks/runs/parkour/wallbounce).

PMSM envelope, u = tau/tau_max, w = qd/qd_max, alpha = DimensionlessCostCfg().motor_knee:
|u| <= 1, |w| <= 1, |(1 - alpha) u + w| <= 1 (100% physical). The unified compiler enforces the same polygon
with the universal DimensionlessCostCfg() margins (tau_margin, vel_margin, env_margin) on every task.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from anyto.unified.spec import DimensionlessCostCfg  # noqa: E402

_CFG = DimensionlessCostCfg()
TAU_MARGIN, VEL_MARGIN, ENV_MARGIN = _CFG.tau_margin, _CFG.vel_margin, _CFG.env_margin
C = 1.0 - _CFG.motor_knee
INK, GREY, PHYS, TOC = '#222222', '#8a8f98', '#D9534F', '#3A6EA5'
ROBOTS = ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1')
LABEL = {'l2w': 'L2-W', 'l2': 'L2', 'as2w': 'As2-W', 'as2': 'As2', 'beni': 'Open-Beni',
         'tron2_wf': 'TRON 2-WF', 'tron2_sf': 'TRON 2-SF', 'g1': 'G1'}
COLOR = {'l2w': '#0072B2', 'l2': '#56B4E9', 'as2w': '#D55E00', 'as2': '#E69F00', 'beni': '#882255',
         'tron2_wf': '#CC79A7', 'tron2_sf': '#332288', 'g1': '#009E73'}
MODE = {'floor': ('floor launch', '#0072B2'), 'wall_R': ('wall kick R', '#D55E00'),
        'wall_L': ('wall kick L', '#009E73'), 'flight': ('flight', '#A8ADB4'), 'rooftop': ('rooftop landing', '#7B5EA7')}


def setup():
    matplotlib.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 7, 'axes.labelsize': 7,
        'axes.titlesize': 7.2, 'legend.fontsize': 6, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'lines.linewidth': 1.0,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavuserif'})


def envelope(tau_m=1.0, vel_m=1.0, env_m=1.0, sw=1.0, su=1.0):
    """Vertices (w, u) of {|u|<=tau_m, |w|<=vel_m, |C u + w|<=env_m}, scaled to physical units by (sw, su)."""
    poly = [(-vel_m, -tau_m), (vel_m, -tau_m), (vel_m, tau_m), (-vel_m, tau_m)]
    for n, d in (((1.0, C), env_m), ((-1.0, -C), env_m)):  # half-planes n . (w, u) <= d
        out = []
        for i in range(len(poly)):
            p, q = np.array(poly[i]), np.array(poly[(i + 1) % len(poly)])
            fp, fq = n[0] * p[0] + n[1] * p[1] - d, n[0] * q[0] + n[1] * q[1] - d
            if fp <= 0:
                out.append(tuple(p))
            if fp * fq < 0:
                out.append(tuple(p + (q - p) * fp / (fp - fq)))
        poly = out
    v = np.array(poly + [poly[0]])
    return v[:, 0] * sw, v[:, 1] * su


def draw_env(ax, to=None, sw=1.0, su=1.0, labels=False):
    hx, hy = envelope(sw=sw, su=su)
    ax.fill(hx, hy, color='#FBEAEA', lw=0, zorder=0)
    ax.plot(hx, hy, color=PHYS, lw=0.9, ls=(0, (4, 2)), zorder=1, label='100% physical PMSM envelope' if labels else None)
    if to is not None:
        tx, ty = envelope(*to, sw=sw, su=su)
        ax.fill(tx, ty, color='#EEF2F7', lw=0, zorder=0)
        ax.plot(tx, ty, color=TOC, lw=0.9, zorder=1,
                label=(r'TO constraint ($|u|\leq%.2f$, $|w|\leq%.2f$, env$\leq%.2f$)' % to) if labels else None)
    ax.axhline(0, color=GREY, lw=0.3, zorder=1); ax.axvline(0, color=GREY, lw=0.3, zorder=1)


def fmt(name):
    return name.replace('_joint', '').replace('_Joint', '').replace('_JOINT', '').replace('_', ' ')


# ---------------------------------------------------------------------------------------------- AnyFlip
def env_audit(u, w):
    """AnyTO audit ratio (anyto.audit.dense_check): motoring uses the PMSM line, braking the torque ratio."""
    return np.where(u * w > 0, C * np.abs(u) + np.abs(w), np.abs(u))


def anyflip():
    from anyflip import load_robot
    to_m = (TAU_MARGIN, VEL_MARGIN, ENV_MARGIN)
    data = {}
    for r in ROBOTS:
        rob = load_robot(r); wmax = dict(zip(rob.names, rob.w_max)); tasks = []
        for p in sorted((ROOT / 'outputs/anyflip/to' / r).glob('*/dense.npz')):
            z = np.load(p); names = [str(n) for n in z['joint_names']]; wm = np.array([wmax[n] for n in names])
            tasks.append(dict(id=p.parent.name, names=names, u=z['joint_torque_ff'] / z['tau_max'],
                              w=z['joint_velocity'] / wm, tau=z['joint_torque_ff'], qd=z['joint_velocity'],
                              tau_max=z['tau_max'], wmax=wm))
        data[r] = tasks
    fig = plt.figure(figsize=(7.0, 6.2))
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.1], hspace=0.62, wspace=0.30)
    bins = np.linspace(-1.12, 1.12, 113); peaks = {}
    for k, r in enumerate(ROBOTS):
        ax = fig.add_subplot(gs[k // 4, k % 4])
        U = np.concatenate([t['u'].ravel() for t in data[r]]); W = np.concatenate([t['w'].ravel() for t in data[r]])
        peaks[r] = np.array([env_audit(t['u'], t['w']).max() for t in data[r]])
        draw_env(ax, to_m)
        ax.hist2d(W, U, bins=[bins, bins], cmap='Blues', norm=LogNorm(vmin=1), rasterized=True, zorder=2)
        ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12); ax.set_aspect('equal')
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
        ax.set_title(f'({chr(97 + k)}) {LABEL[r]}, {len(data[r])} tasks\npeak env {peaks[r].max():.2f}', color=INK)
        if k % 4 == 0: ax.set_ylabel(r'$\tau/\tau_{\max}$')
        if k // 4 == 1: ax.set_xlabel(r'$\dot q/\dot q_{\max}$')

    r, jn = 'l2w', 'FAR_KNEE_JOINT'
    ax = fig.add_subplot(gs[2, 0:2])
    tau = np.concatenate([t['tau'][:, t['names'].index(jn)] for t in data[r]])
    qd = np.concatenate([t['qd'][:, t['names'].index(jn)] for t in data[r]])
    t0 = data[r][0]; j0 = t0['names'].index(jn); tm, wm = float(t0['tau_max'][j0]), float(t0['wmax'][j0])
    draw_env(ax, to_m, sw=wm, su=tm, labels=True)
    ax.hist2d(qd, tau, bins=[np.linspace(-1.12 * wm, 1.12 * wm, 113), np.linspace(-1.12 * tm, 1.12 * tm, 113)],
              cmap='Blues', norm=LogNorm(vmin=1), rasterized=True, zorder=2)
    ax.set_xlabel(r'joint speed $\dot q$ [rad/s]'); ax.set_ylabel(r'torque $\tau$ [N$\cdot$m]')
    ax.set_title(f'(i) {LABEL[r]} front-right knee, all {len(data[r])} tasks at 250 Hz', color=INK)
    ax.text(0.6 * wm, 0.45 * tm, 'motoring', ha='center', fontsize=5.5, color=GREY, zorder=3)
    ax.text(-0.6 * wm, 0.45 * tm, 'braking', ha='center', fontsize=5.5, color=GREY, zorder=3)
    ax.set_ylim(-1.75 * tm, 1.12 * tm); ax.set_yticks([v for v in (-75, -50, -25, 0, 25, 50, 75) if abs(v) <= 1.1 * tm])
    ax.legend(loc='lower center', frameon=False, fontsize=5.2, ncol=1, labelspacing=0.2)

    ax = fig.add_subplot(gs[2, 2:4])
    for r in ROBOTS:
        p = np.sort(peaks[r])
        ax.step(p, np.arange(1, len(p) + 1) / len(p), where='post', color=COLOR[r], lw=0.9, label=LABEL[r])
    ax.axvline(1.0, color=PHYS, lw=0.8, ls=(0, (4, 2))); ax.axvline(ENV_MARGIN, color=TOC, lw=0.8)
    ax.set_xlim(0.6, max(1.07, float(max(v.max() for v in peaks.values())) + 0.02)); ax.set_ylim(0, 1.02)
    ax.set_xlabel('per-task peak envelope ratio (250 Hz audit)'); ax.set_ylabel('fraction of tasks')
    ax.set_title('(j) envelope utilization of all 489 tasks', color=INK)
    leg = ax.legend(loc='upper left', frameon=False, fontsize=5.2, ncol=2, handlelength=1.2, columnspacing=0.8)
    ax.add_artist(leg)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=PHYS, lw=0.8, ls=(0, (4, 2)), label='physical limit 1.0'),
                       Line2D([], [], color=TOC, lw=0.8, label=f'TO margin {ENV_MARGIN}')],
              loc='center left', bbox_to_anchor=(0.0, 0.45), frameon=False, fontsize=5.2, handlelength=1.6)
    fig.savefig(FIG / 'anyto_tn_envelope.pdf', bbox_inches='tight', dpi=300); plt.close(fig)

    allp = np.concatenate([peaks[r] for r in ROBOTS])
    m = dict(tnTasks=len(allp), tnPeakMed=f'{np.median(allp):.2f}', tnPeakMax=f'{allp.max():.3f}',
             tnTasksNinety=int((allp >= 0.90).sum()), tnPctNinety=f'{100 * (allp >= 0.90).mean():.1f}',
             tnTasksAboveMargin=int((allp > ENV_MARGIN).sum()), tnTasksOverOne=int((allp > 1.0).sum()),
             tnEnvMargin=f'{ENV_MARGIN:.3f}', tnTauMargin=f'{TAU_MARGIN:.3f}', tnVelMargin=f'{VEL_MARGIN:.2f}')
    (FIG / 'numbers_tn.tex').write_text('% generated by paper/figures/scripts/fig_tn.py anyflip\n'
                                       + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in m.items()))
    for r in ROBOTS:
        print(f'{r:9s} n={len(peaks[r]):3d} med={np.median(peaks[r]):.3f} max={peaks[r].max():.3f}')
    print(m)


# ---------------------------------------------------------------------------------------------- wallbounce
def wallbounce():
    from anytask.tasks.parkour import wallbounce as wb
    W = ROOT / 'outputs/anytask/tasks/parkour/wallbounce'
    z = dict(np.load(W / 'trajectory_250hz.npz', allow_pickle=True))
    pb = wb.make_problem(); rob = pb.robot
    _, ser = wb.audit_trajectory(pb, z, W / 'wallbounce_arena.xml')
    t, ph = z['t'], np.array([str(p) for p in z['phase_names']])
    modes = np.array([str(m).replace('_catch', '').replace('_push', '') for m in z['modes']])
    names = list(rob.names); tm, wm = rob.tau_max, rob.w_max
    tau, qd = ser['tau_ff'], z['V'][:, rob.iv]
    u, w = tau / tm, qd / wm
    e = np.abs(C * u + w)  # AnyTask audit ratio
    to_m = (TAU_MARGIN, VEL_MARGIN, ENV_MARGIN)
    # contiguous segments of equal mode
    cut = np.flatnonzero(modes[1:] != modes[:-1]) + 1
    segs = [(a, b) for a, b in zip(np.r_[0, cut], np.r_[cut, len(t)])]

    fig = plt.figure(figsize=(7.0, 8.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.35, 2.25], hspace=0.42)
    top = outer[0].subgridspec(1, 2, wspace=0.25)
    bot = outer[1].subgridspec(2, 4, hspace=0.62, wspace=0.42)
    ax = fig.add_subplot(top[0, 0])
    draw_env(ax, to_m, labels=True)
    for a, b in segs:
        lab, col = MODE[modes[a]]
        ax.plot(w[a:b], u[a:b], color=col, lw=0.45, alpha=0.75, zorder=2)
    for key, (lab, col) in MODE.items():
        if key in modes: ax.plot([], [], color=col, lw=1.2, label=lab)
    pk = [(r'max $|u|$', np.abs(u)), (r'max $|w|$', np.abs(w)), ('max env', e)]
    for lab, arr in pk:
        i, j = np.unravel_index(np.argmax(arr), arr.shape)
        ax.plot(w[i, j], u[i, j], 'x', color=INK, ms=5, mew=1.1, zorder=4)
        side = -1 if w[i, j] > 0 else 1
        ax.annotate(f'{lab} {arr[i, j]:.3f}', (w[i, j], u[i, j]), xytext=(side * 6, 0), textcoords='offset points',
                    ha='left' if side > 0 else 'right', va='center', fontsize=5.4, color=INK, zorder=5,
                    bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85))
    ax.set_xlim(-1.12, 1.12); ax.set_ylim(-1.12, 1.12)
    ax.set_xlabel(r'$w=\dot q/\dot q_{\max}$'); ax.set_ylabel(r'$u=\tau/\tau_{\max}$')
    ax.set_title(f'(a) all {len(names)} joints, {len(t)} samples at 250 Hz', color=INK)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=5.2, ncol=2,
              handlelength=1.8, columnspacing=1.0, labelspacing=0.25)

    ax = fig.add_subplot(top[0, 1])
    short = {'floor_launch': 'floor', 'kick_R1': 'R1', 'kick_L2': 'L2', 'kick_R3': 'R3', 'kick_L4': 'L4',
             'rooftop_land': 'roof'}
    for name, lab in short.items():
        msk = np.char.startswith(ph, name)
        if msk.any():
            col = MODE[modes[np.flatnonzero(msk)[0]]][1]
            ax.axvspan(t[msk][0], t[msk][-1], color=col, alpha=0.12, lw=0)
            ax.text(0.5 * (t[msk][0] + t[msk][-1]), 1.07, lab, ha='center', fontsize=5.5, color=col)
    ax.plot(t, np.abs(u).max(axis=1), color='#D55E00', lw=0.9, label=r'max$_j\,|u|$ (peak %.3f)' % np.abs(u).max())
    ax.plot(t, e.max(axis=1), color='#009E73', lw=0.9, label=r'max$_j\,|%.2fu+w|$ (peak %.3f)' % (C, e.max()))
    ax.plot(t, np.abs(w).max(axis=1), color='#7B5EA7', lw=0.9, label=r'max$_j\,|w|$ (peak %.3f)' % np.abs(w).max())
    ax.axhline(1.0, color=PHYS, lw=0.8, ls=(0, (4, 2)), label='100% physical limit')
    ax.axhline(TAU_MARGIN, color=TOC, lw=0.6, ls=':', label=r'TO margins ($u\leq%.2f$, env$\leq%.2f$)' % (TAU_MARGIN, ENV_MARGIN))
    ax.axhline(ENV_MARGIN, color=TOC, lw=0.6, ls=':')
    ax.set_xlim(t[0], t[-1]); ax.set_ylim(0, 1.13)
    ax.set_xlabel('time [s]'); ax.set_ylabel('peak ratio over 29 joints')
    ax.set_title('(b) peak torque, speed, and envelope ratios over time', color=INK)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=5.2, ncol=2,
              handlelength=1.8, columnspacing=1.0, labelspacing=0.25)

    load = np.maximum(np.abs(u).max(axis=0), e.max(axis=0))
    top = sorted(np.argsort(-load)[:8])
    for k, j in enumerate(top):
        ax = fig.add_subplot(bot[k // 4, k % 4])
        draw_env(ax, to_m, sw=wm[j], su=tm[j])
        for a, b in segs:
            ax.plot(qd[a:b, j], tau[a:b, j], color=MODE[modes[a]][1], lw=0.6, alpha=0.85, zorder=2)
        ax.set_xlim(-1.12 * wm[j], 1.12 * wm[j]); ax.set_ylim(-1.12 * tm[j], 1.12 * tm[j])
        ax.set_title(f'({chr(99 + k)}) {fmt(names[j])}\n' + r'$|u|$ %.2f, env %.2f' % (np.abs(u[:, j]).max(), e[:, j].max()),
                     color=INK, fontsize=6.3)
        if k % 4 == 0: ax.set_ylabel(r'$\tau$ [N$\cdot$m]')
        if k // 4 == 1: ax.set_xlabel(r'$\dot q$ [rad/s]')
    fig.savefig(FIG / 'anytask_tn_wallbounce.pdf', bbox_inches='tight', dpi=300); plt.close(fig)

    jmax = int(np.argmax(e.max(axis=0))); jtau = int(np.argmax(np.abs(u).max(axis=0)))
    m = dict(tnWbTau=f'{np.abs(u).max():.3f}', tnWbVel=f'{np.abs(w).max():.3f}', tnWbEnv=f'{e.max():.3f}',
             tnWbTauJoint=fmt(names[jtau]), tnWbEnvJoint=fmt(names[jmax]), tnWbN=len(t),
             tnWbTauLim=f'{TAU_MARGIN:.2f}', tnWbVelLim=f'{VEL_MARGIN:.2f}', tnWbEnvLim=f'{ENV_MARGIN:.2f}',
             tnWbTauOverLim=f'{100 * (np.abs(u) > TAU_MARGIN + 1e-6).mean():.2f}')
    (FIG / 'numbers_tn_wallbounce.tex').write_text('% generated by paper/figures/scripts/fig_tn.py wallbounce\n'
                                                  + ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in m.items()))
    print(m, [fmt(names[j]) for j in top])


if __name__ == '__main__':
    setup()
    which = sys.argv[1:] or ['anyflip', 'wallbounce']
    for wname in which:
        {'anyflip': anyflip, 'wallbounce': wallbounce}[wname]()
