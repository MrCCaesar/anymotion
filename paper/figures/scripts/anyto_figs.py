"""Publication figures for Paper 1 (AnyTO). CPU only (matplotlib Agg).

anyto_overview.pdf  compilation pipeline: MJCF -> symbolic CasADi RNEA/FK -> R^3 x SO(3)
              Hermite-Simpson NLP -> IPOPT/MUMPS -> 250 Hz audit
anyto_scaling.pdf   250 Hz audit scaling vs DoF, per-robot solve time vs DoF, NLP size vs wall time,
              JIT vs SX-VM policy
anyto_audit.pdf     489-task physics audit: base residual, torque/PMSM margins, solve-time CDF, iterations
Data: outputs/anyto/bench/*.json, outputs/anyflip/benchmarks/{anyflip_to_tasks.csv,bench_to.json},
      outputs/anytask/tasks/*/*/receipt.json, outputs/anytask/sweeps/poles/sweep.json
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
ROOT = HERE.parents[2]
BENCH = ROOT / 'outputs/anyto/bench'
FLIP = ROOT / 'outputs/anyflip/benchmarks'
TASKS = ROOT / 'outputs/anytask/tasks'

ROBOTS = ('beni', 'tron2_wf', 'tron2_sf', 'l2', 'as2', 'l2w', 'as2w', 'g1')
LABEL = {'l2w': 'L2-W', 'l2': 'L2', 'as2w': 'As2-W', 'as2': 'As2', 'beni': 'Open-Beni',
         'tron2_wf': 'TRON 2-WF', 'tron2_sf': 'TRON 2-SF', 'g1': 'G1'}
DOF = {'l2w': 16, 'l2': 12, 'as2w': 16, 'as2': 12, 'beni': 6, 'tron2_wf': 10, 'tron2_sf': 10, 'g1': 29}
COLOR = {'l2w': '#0072B2', 'l2': '#56B4E9', 'as2w': '#D55E00', 'as2': '#E69F00', 'beni': '#882255',
         'tron2_wf': '#CC79A7', 'tron2_sf': '#332288', 'g1': '#009E73'}
INK, GREY = '#222222', '#8a8f98'


def setup():
    matplotlib.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 7, 'axes.labelsize': 7,
        'axes.titlesize': 7.5, 'legend.fontsize': 6, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
        'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5, 'lines.linewidth': 1.0,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'mathtext.fontset': 'dejavuserif'})


def load_tasks():
    to_dir = ROOT / 'outputs/anyflip/to'
    csv_p = FLIP / 'anyflip_to_tasks.csv'
    rec_paths = sorted(to_dir.glob('*/*/receipt.json')) if to_dir.is_dir() else []
    if rec_paths and (not csv_p.is_file() or max(p.stat().st_mtime for p in rec_paths) > csv_p.stat().st_mtime + 1.0):
        rows = []
        for r in ROBOTS:
            for rp in sorted((to_dir / r).glob('*/receipt.json')):
                rec = json.loads(rp.read_text())
                rows.append(dict(
                    robot=r,
                    solve_s=float(rec['solve_s']),
                    iters=float(rec['iters']),
                    tau_ratio_max=float(rec['tau_ratio_max']),
                    vel_ratio_max=float(rec.get('vel_ratio_max', 0.0)),
                    motor_env_max=float(rec.get('motor_env_max', rec['tau_ratio_max'])),
                    base_resid_mg=float(rec['base_resid_mg']),
                ))
        return rows
    with open(csv_p) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ('solve_s', 'iters', 'tau_ratio_max', 'vel_ratio_max', 'motor_env_max', 'base_resid_mg'):
            r[k] = float(r[k])
    return rows


# ----------------------------------------------------------------------------- overview
def box(ax, x, y, w, h, title, lines, fc, ec, title_c='white'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.06', fc=fc, ec=ec, lw=0.8))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.36), w, 0.36, boxstyle='round,pad=0.0,rounding_size=0.06', fc=ec, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h - 0.18, title, ha='center', va='center', color=title_c, fontsize=6.3, weight='bold')
    for i, ln in enumerate(lines):
        ax.text(x + 0.08, y + h - 0.6 - i * 0.36, ln, ha='left', va='center', fontsize=4.85, color=INK)


def arrow(ax, x0, y0, x1, y1, c=INK, txt=None, dy=0.13):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.9, color=c, mutation_scale=8))
    if txt:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, txt, ha='center', va='bottom', fontsize=5.3, color=c, style='italic')


def fig_overview(out):
    fig, ax = plt.subplots(figsize=(7.16, 2.55))
    ax.set_xlim(0, 14.4); ax.set_ylim(0, 5.05); ax.axis('off')
    W, H, Y = 2.42, 2.95, 1.55
    xs = [0.05 + i * 2.98 for i in range(5)]
    specs = [
        ('Robot description', ['MJCF single source', 'robot.json: limits, rotors', 'fixed-subtree collapse', 'L/R mirror detection', 'sphere-chain collision', 'contact frames, wheels'],
         '#eef4fb', '#0072B2'),
        ('Symbolic dynamics', ['CasADi SX Featherstone', 'RNEA, CRBA, FK, LWA J', 'reflected rotor armature', 'point / wheel / line /', '  flat-sole contacts', 'conservative SDFs'],
         '#eefaf4', '#009E73'),
        ('NLP transcription', ['$\\mathbb{R}^3\\times SO(3)$ Herm.-Simpson', '4th-order Magnus $\\mathrm{SO}(3)$', 'impacts, cones, cables', 'adaptive 4-pt INT, 2 ring', 'merged Simpson costs', 'NLP.params block hash'],
         '#fff6ea', '#D55E00'),
        ('IPOPT solve', ['IPOPT 3.14 + MUMPS 5.8', 'adaptive interior stages', 'auto C-JIT v5 (params)', 'opt-out SX VM (JIT=0)', 'disk sparsity triplets', 'nlp_grad injection'],
         '#f6f0fa', '#882255'),
        ('250 Hz audit', ['batched C-JIT RNEA', 'base residual [mg]', 'torque, PMSM ratios', 'MuJoCo replay: slip,', '  height, penetration', 'receipt.json + .npz'],
         '#f2f3f5', '#444b55'),
    ]
    for x, (t, ls, fc, ec) in zip(xs, specs):
        box(ax, x, Y, W, H, t, ls, fc, ec)
    for i in range(4):
        arrow(ax, xs[i] + W + 0.04, Y + H / 2 - 0.2, xs[i + 1] - 0.04, Y + H / 2 - 0.2)
    for i, n in enumerate('12345'):
        ax.text(xs[i] + 0.02, Y - 0.18, n, fontsize=6, color=GREY, weight='bold', va='center')
    # bottom band: consumers
    ax.add_patch(FancyBboxPatch((0.05, 0.12), 14.3, 1.05, boxstyle='round,pad=0.0,rounding_size=0.06', fc='white', ec=GREY, lw=0.6, ls='--'))
    ax.text(0.2, 0.92, 'Consumers (one engine, zero robot-specific code paths)', fontsize=6.3, weight='bold', color=INK, va='center')
    cons = [('AnyFlip', '8 robots, 489 acrobatic tasks\n6-29 DoF, flat ground', '#0072B2'),
            ('AnyTask', '15 tasks: parkour, apparatus,\ncoupled multi-body (58 DoF)', '#D55E00'),
            ('Standalone examples', 'pendulum, hopper, coupled toss\n(no external assets)', '#009E73'),
            ('Formal checks', 'SymPy I01-I34, Hypothesis\nB01-B30, 504-task IR check', '#882255')]
    for i, (t, s, c) in enumerate(cons):
        x = 0.25 + i * 3.55
        ax.text(x, 0.6, t, fontsize=6.4, weight='bold', color=c, va='center')
        ax.text(x, 0.3, s, fontsize=5.4, color=INK, va='center', linespacing=1.1)
    # feedback arrow audit -> cache
    ax.annotate('', xy=(xs[3] + W / 2, Y + H + 0.08), xytext=(xs[2] + W / 2, Y + H + 0.08),
                arrowprops=dict(arrowstyle='-|>', lw=0.7, color='#888', ls='--', connectionstyle='arc3,rad=-0.25', mutation_scale=7))
    ax.text((xs[2] + xs[3]) / 2 + W / 2, Y + H + 0.5, 'archetype hash = (SX graph, cache ver., flags)', ha='center', fontsize=5.3, color='#666', style='italic')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------- scaling
def fig_scaling(rows, out):
    rs = {r['robot']: r for r in json.loads((BENCH / 'robot_scaling.json').read_text())['robots']}
    order = sorted(rs, key=lambda r: (rs[r]['nj'], r))
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.95), gridspec_kw=dict(wspace=0.55, width_ratios=[1.05, 1.05, 1.05, 1.0]))
    # (a) kernel timings vs DoF (250-sample batch), RNEA + CRBA
    ax = axs[0]
    dof = np.array([rs[r]['nj'] for r in order])
    ud = np.unique(dof)
    gm = lambda y: np.array([np.mean(y[dof == d]) for d in ud])
    for kern, mk in (('rnea', 'o'), ('crba', 's')):
        for key, c, lbl in (('scalar_ms', GREY, 'SX VM loop'), ('vm_map_ms', '#E69F00', 'SX map(250)'), ('jit_ms', '#0072B2', 'C-JIT batch')):
            y = np.array([rs[r][kern][key] for r in order])
            ax.plot(dof, y, mk, color=c, ms=2.4, mfc=c if kern == 'rnea' else 'white', mew=0.6)
            ax.plot(ud, gm(y), '-' if kern == 'rnea' else '--', color=c, lw=0.8, label=lbl if kern == 'rnea' else None)
    ax.set_yscale('log'); ax.set_xlabel('Actuated DoF'); ax.set_ylabel('250 samples [ms]')
    ax.set_xticks([6, 12, 16, 29]); ax.set_xticks([10], minor=True)
    ax.set_title('(a) RNEA (filled), CRBA', loc='left')
    ax.legend(frameon=False, fontsize=5, loc='center right', handlelength=1.3, borderaxespad=0.1)
    g = rs['g1']['rnea']
    ax.text(29.2, g['jit_ms'] * 0.30, f"{g['jit_ms']*1000/250:.2f} \u00b5s/call", fontsize=4.8, ha='right', color='#0072B2')
    # (b) AD block size vs DoF
    ax = axs[1]
    for key, c, mk, lbl in (('jac_nnz', '#009E73', 'o', 'Jacobian nnz'), ('hess_nnz', '#882255', 's', 'Hessian nnz'),
                            ('jac_instr', '#009E73', 'o', 'Jacobian instr.'), ('hess_instr', '#882255', 's', 'Hessian instr.')):
        y = np.array([rs[r]['ad'][key] for r in order])
        ax.plot(dof, y, mk, color=c, ms=2.4, mfc=c if 'nnz' in key else 'white', mew=0.6)
        ax.plot(ud, gm(y), '-' if 'nnz' in key else ':', color=c, lw=0.8, marker=mk, ms=0, label=lbl)
    ax.set_yscale('log'); ax.set_xlabel('Actuated DoF'); ax.set_ylabel('Inverse-dynamics block size')
    ax.set_xticks([6, 12, 16, 29]); ax.set_xticks([10], minor=True)
    ax.set_title('(b) AD of one node', loc='left')
    ax.legend(frameon=False, fontsize=4.8, loc='center right', handlelength=1.3, borderaxespad=0.0, labelspacing=0.2)
    # (c) solve time vs DoF per robot
    ax = axs[2]
    rng = np.random.default_rng(0)
    offs = {'tron2_wf': -0.6, 'tron2_sf': 0.6, 'l2': -0.6, 'as2': 0.6, 'l2w': -0.6, 'as2w': 0.6}
    for r in sorted(ROBOTS, key=lambda r: (DOF[r], r)):
        s = np.array([x['solve_s'] for x in rows if x['robot'] == r])
        xx = DOF[r] + offs.get(r, 0) + rng.uniform(-0.22, 0.22, len(s))
        ax.scatter(xx, s, s=1.6, color=COLOR[r], alpha=0.45, lw=0)
        ax.plot(DOF[r] + offs.get(r, 0), np.median(s), '_', ms=8, mew=1.4, color=COLOR[r])
    ax.set_yscale('log'); ax.set_xlabel('Actuated DoF'); ax.set_ylabel('IPOPT wall time [s]')
    ax.set_xticks([6, 12, 16, 29]); ax.set_xticks([10], minor=True)
    ax.set_title('(c) 489 tasks, 8 robots', loc='left')
    ax.text(6, 900, 'Open-Beni', color=COLOR['beni'], fontsize=5.2)
    ax.text(26.6, 4.5, 'G1', color=COLOR['g1'], fontsize=5.4)
    ax.text(19.0, 0.9, 'bars: median', fontsize=4.8, color=GREY)
    # (d) Parametric v5 auto-JIT vs SX VM (from cjit_ablation.json)
    ax = axs[3]
    cj = json.loads((BENCH / 'cjit_ablation.json').read_text())
    hp, ct = cj['hopper'], cj['coupled_toss']
    x = np.arange(2)
    w_bar = 0.32
    vm_vals = [hp['vm_wall_s'], ct['vm_wall_s']]
    jit_vals = [hp['o2_disk_wall_s'], ct['o2_disk_wall_s']]
    ax.bar(x - w_bar / 2, vm_vals, width=w_bar, color='#E69F00', label='SX VM')
    ax.bar(x + w_bar / 2, jit_vals, width=w_bar, color='#0072B2', label='C-JIT v5')
    for xi, vv, jv in zip(x, vm_vals, jit_vals):
        ax.text(xi - w_bar / 2, vv + 0.02, f'{vv:.2f}', ha='center', fontsize=4.9)
        ax.text(xi + w_bar / 2, jv + 0.02, f'{jv:.2f}', ha='center', fontsize=4.9)
    ax.set_xticks(x); ax.set_xticklabels(['Hopper\n(2-DoF)', 'Coupled\ntoss'], fontsize=5.2)
    ax.set_ylabel('Standalone solve wall [s]'); ax.set_ylim(0, max(vm_vals) * 1.32)
    ax.set_title('(d) Parametric C-JIT v5', loc='left')
    ax.legend(frameon=False, fontsize=4.9, loc='upper left', handlelength=1.1, borderaxespad=0.1)
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


# ----------------------------------------------------------------------------- audit
def fig_audit(rows, out):
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.95), gridspec_kw=dict(wspace=0.45, width_ratios=[1, 1.35, 1, 1]))
    # (a) base residual hist
    ax = axs[0]
    res = np.array([r['base_resid_mg'] for r in rows])
    bins = np.logspace(np.log10(max(res.min(), 1e-3)), np.log10(res.max() * 1.05), 28)
    ax.hist(res, bins=bins, color='#0072B2', alpha=0.85)
    ax.set_xscale('log'); ax.axvline(np.median(res), color='#D55E00', lw=0.8, ls='--')
    ax.text(np.median(res) * 3.0, ax.get_ylim()[1] * 0.90, f'median\n{np.median(res):.3f} mg', fontsize=5.2, color='#D55E00', va='top')
    ax.set_xlabel('Peak base residual [mg]'); ax.set_ylabel('Tasks')
    ax.set_title('(a) Unactuated wrench', loc='left')
    # (b) tau and PMSM margins per robot
    ax = axs[1]
    rng = np.random.default_rng(1)
    for i, r in enumerate(ROBOTS):
        t = np.array([x['tau_ratio_max'] for x in rows if x['robot'] == r])
        e = np.array([x['motor_env_max'] for x in rows if x['robot'] == r])
        ax.scatter(i - 0.17 + rng.uniform(-0.08, 0.08, len(t)), t, s=1.8, color=COLOR[r], alpha=0.6, lw=0)
        ax.scatter(i + 0.17 + rng.uniform(-0.08, 0.08, len(e)), e, s=1.8, color=COLOR[r], alpha=0.6, lw=0, marker='^')
    ax.axhline(1.0, color='k', lw=0.5, ls=':')
    ax.axhline(1.05, color='#D55E00', lw=0.5, ls='--')
    ax.text(len(ROBOTS) - 0.55, 1.055, 'PMSM gate 1.05', fontsize=4.8, color='#D55E00', ha='right', va='bottom')
    ax.set_xticks(range(len(ROBOTS))); ax.set_xticklabels([{'beni': 'Beni', 'tron2_wf': 'T2-WF', 'tron2_sf': 'T2-SF'}.get(r, LABEL[r]) for r in ROBOTS], fontsize=5.0, rotation=40, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Peak ratio (250 Hz)'); ax.set_ylim(0.3, 1.16)
    ax.scatter([], [], s=6, color=GREY, label='$|\\tau|/\\tau_{\\max}$'); ax.scatter([], [], s=6, color=GREY, marker='^', label='PMSM env.')
    ax.legend(frameon=False, loc='lower left', fontsize=5, ncol=2, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.1)
    ax.set_title('(b) Actuator margins', loc='left')
    # (c) CDF of solve time
    ax = axs[2]
    for r in ROBOTS:
        s = np.sort([x['solve_s'] for x in rows if x['robot'] == r])
        ax.step(s, np.arange(1, len(s) + 1) / len(s), where='post', color=COLOR[r], lw=0.9)
    allv = np.sort([x['solve_s'] for x in rows])
    ax.step(allv, np.arange(1, len(allv) + 1) / len(allv), where='post', color='k', lw=1.2, ls='--', label='all 489')
    ax.set_xscale('log'); ax.set_xlabel('Solve time [s]'); ax.set_ylabel('CDF')
    ax.set_title('(c) Solve-time CDF', loc='left')
    ax.legend(frameon=False, fontsize=5.2, loc='upper left', handlelength=1.4, borderaxespad=0.1)
    # (d) iterations vs time
    ax = axs[3]
    for r in ROBOTS:
        it = [x['iters'] for x in rows if x['robot'] == r]
        s = [x['solve_s'] for x in rows if x['robot'] == r]
        ax.scatter(it, s, s=2.0, color=COLOR[r], alpha=0.6, lw=0, label=LABEL[r])
    ax.legend(frameon=False, fontsize=4.6, loc='upper left', handletextpad=0.0, borderaxespad=0.0, labelspacing=0.12, markerscale=2.2)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('IPOPT iterations'); ax.set_ylabel('Solve time [s]')
    ax.set_title('(d) Cost per iteration', loc='left')
    fig.savefig(out, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)


def main():
    setup()
    rows = load_tasks()
    fig_overview(FIG / 'anyto_overview.pdf')
    fig_scaling(rows, FIG / 'anyto_scaling.pdf')
    fig_audit(rows, FIG / 'anyto_audit.pdf')
    print('wrote anyto_overview.pdf anyto_scaling.pdf anyto_audit.pdf ->', FIG)


if __name__ == '__main__':
    main()
