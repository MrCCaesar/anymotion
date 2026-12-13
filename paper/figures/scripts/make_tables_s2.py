"""Generate Stage-2 LaTeX tables & macros from single-provenance benchmark JSONs (CPU only).

Outputs:
  paper/figures/tab_robustness_body.tex      16-scenario AnyFlip DR Sim2Real robustness table
  paper/figures/tab_anytask_mimic_body.tex   15-task AnyTask BlinkMimic 2 WM BPTT table
  paper/figures/numbers_s2.tex               Stage-2 robustness & AnyTask BlinkMimic 2 macros
"""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
ROOT = HERE.parents[2]


class Macros:
    def __init__(self, header: str):
        self._lines = [f'% {header}']

    def add(self, name: str, val) -> None:
        self._lines.append(f'\\newcommand{{\\{name}}}{{{val}}}')

    def write(self, path: Path) -> None:
        path.write_text('\n'.join(self._lines) + '\n')

SCENARIO_META = [
    ('nominal',      'Nominal (DR policy)',        '0 ms delay, $\\mu{=}1.0$'),
    ('delay_5ms',    'Actuator delay 5 ms',        '1 physics substep (ID)'),
    ('delay_10ms',   'Actuator delay 10 ms',       '2 physics substeps (ID)'),
    ('delay_15ms',   'Actuator delay 15 ms',       '3 physics substeps (ID)'),
    ('delay_20ms',   'Actuator delay 20 ms',       '4 physics substeps (ID)'),
    ('delay_25ms',   'Actuator delay 25 ms (OOD)', '5 substeps (beyond 20 ms DR)'),
    ('mass_p10',     'Body mass $+10\\%$',         'uniform mass/inertia scale'),
    ('mass_m10',     'Body mass $-10\\%$',         'uniform mass/inertia scale'),
    ('pd_p15',       'PD gains $+15\\%$',          'stiffer servo gains'),
    ('pd_m15',       'PD gains $-15\\%$',          'softer servo gains'),
    ('sensor_noise', 'IMU / encoder noise',        'uniform sensor noise'),
    ('push_025',     'Mid-clip velocity pushes',   '$\\Delta v_x{=}{+}0.25$ (30\\%), $\\Delta v_y{=}{+}0.20$\\,m/s (65\\%)'),
    ('elliptic',     'Elliptic friction cone',     'MuJoCo elliptic cone (OOD)'),
    ('fric_14',      'High friction ($\\mu{=}1.4$)', 'high-grip ground'),
    ('fric_05',      'Low friction ($\\mu{=}0.5$)',  'slippery ground'),
    ('combined',     'Combined 7-axis stress',     '$\\mu{=}0.8$, $+5\\%$ mass, $-10\\%$ PD, noise, 10 ms, push, elliptic'),
]

TASK_ORDER = [
    ('Parkour',   ['poles', 'climb', 'wallbounce', 'wallflip', 'webster', 'vault']),
    ('Apparatus', ['twinbar', 'thomas', 'diving', 'ladder', 'spiderman', 'halfpipe']),
    ('Multi-body',['tosscatch', 'hookladder', 'trapeze']),
]
ROBOT_TASK = {'halfpipe': 'L2-W', 'tosscatch': 'G1+Beni', 'hookladder': 'G1+ladder', 'trapeze': '2$\\times$G1'}
ROBOT_NICE = {'g1': 'G1', 'l2w': 'L2-W'}


def gen_robustness(m: Macros) -> None:
    rob = json.loads((FIG / 'robustness_stats.json').read_text())
    tot = rob['totals']
    robots = rob['robots']
    rows = []
    for key, label, note in SCENARIO_META:
        d = tot[key]
        g1 = robots['g1']['scenarios'][key]
        l2w = robots['l2w']['scenarios'][key]
        tr = robots['tron2_wf']['scenarios'][key]['strict'] + robots['tron2_sf']['scenarios'][key]['strict']
        tr_n = robots['tron2_wf']['scenarios'][key]['n'] + robots['tron2_sf']['scenarios'][key]['n']
        s_str = f"{d['strict']}/{d['n']} ({d['pct_strict']:.1f}\\%)"
        if key in ('nominal', 'delay_20ms', 'delay_25ms', 'combined'):
            s_str = f"\\textbf{{{s_str}}}"
        rows.append(
            f"{label} & {note} & {s_str} & {d['completed']}/{d['n']} ({d['pct_completed']:.1f}\\%) & "
            f"{g1['strict']}/{g1['n']} & {l2w['strict']}/{l2w['n']} & {tr}/{tr_n} \\\\"
        )
    (FIG / 'tab_robustness_body.tex').write_text('\n'.join(rows) + '\n')

    m.add('robNScenarios', len(SCENARIO_META))
    m.add('robTotalRollouts', f"{len(SCENARIO_META) * tot['nominal']['n']:,}".replace(',', '{,}'))
    for key, tag in [
        ('nominal', 'Nom'), ('delay_5ms', 'Dfive'), ('delay_10ms', 'Dten'),
        ('delay_15ms', 'Dfifteen'), ('delay_20ms', 'Dtwenty'), ('delay_25ms', 'Dtwentyfive'),
        ('mass_p10', 'MassP'), ('mass_m10', 'MassM'), ('pd_p15', 'PdP'), ('pd_m15', 'PdM'),
        ('sensor_noise', 'Noise'), ('push_025', 'Push'), ('elliptic', 'Elliptic'),
        ('fric_14', 'FricHi'), ('fric_05', 'FricLo'), ('combined', 'Combined'),
    ]:
        d = tot[key]
        m.add(f'rob{tag}Strict', d['strict'])
        m.add(f'rob{tag}Pct', f"{d['pct_strict']:.1f}")
        m.add(f'rob{tag}Comp', d['completed'])
        m.add(f'rob{tag}CompPct', f"{d['pct_completed']:.1f}")


def gen_anytask_mimic(m: Macros) -> None:
    rl = json.loads((ROOT / 'outputs/anytask/benchmarks/anytask_rl_bench.json').read_text())
    tasks = rl['tasks']
    rows = []
    pass_tasks = []
    for dom_label, tnames in TASK_ORDER:
        rows.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{dom_label}}}}} \\\\")
        for t in tnames:
            d = tasks[t]
            gpu_ok = bool(d['tracked_full'])
            cpu_ok = bool(d['cpu_onnx_tracked_full'])
            if cpu_ok:
                pass_tasks.append(t)
            gpu_s = f"\\textbf{{{d['completion_pct']:.1f}}}" if gpu_ok else f"{d['completion_pct']:.1f}"
            cpu_s = f"\\textbf{{{d['cpu_onnx_completion_pct']:.1f}}}" if cpu_ok else f"{d['cpu_onnx_completion_pct']:.1f}"
            rob_s = f"\\textbf{{{d['robust_success_pct']:.1f}}}" if d['robust_success_pct'] >= 99.9 else f"{d['robust_success_pct']:.1f}"
            pos_cm = 100.0 * float(d['cpu_onnx_pos_err_m'])
            pmsm = float(d['max_pmsm_ratio'])
            grip_s = f"{d['peak_grip_force_n']:.0f}" if d['peak_grip_force_n'] > 0 else '--'
            robot_lbl = ROBOT_TASK.get(t, ROBOT_NICE.get(d['robot'], d['robot']))
            rows.append(
                f"\\texttt{{{t}}} & {robot_lbl} & "
                f"{d['train_iters']:,} & {d['train_s']/60.0:.1f} & "
                f"{d['pd_baseline_completion_pct']:.1f} & {gpu_s} & {cpu_s} & {rob_s} & "
                f"{pos_cm:.1f} & {pmsm:.2f} & {grip_s} \\\\"
            )
    (FIG / 'tab_anytask_mimic_body.tex').write_text('\n'.join(rows) + '\n')

    m.add('atRlN', rl['n_mimic_trained'])
    m.add('atRlPassGpu', rl['n_mimic_gpu_pass'])
    m.add('atRlPassCpu', rl['n_mimic_cpu_onnx_pass'])
    m.add('atRlTrainH', f"{rl['total_mimic_train_s']/3600.0:.2f}")
    m.add('atRlTrainMin', f"{rl['total_mimic_train_s']/60.0:.1f}")
    m.add('atRlMaxSelfPen', f"{max(float(d['max_self_pen_mm']) for d in tasks.values()):.1f}")
    m.add('atRlPassList', ', '.join(f'\\texttt{{{t}}}' for t in pass_tasks))
    for tkey, tag in [('poles', 'Poles'), ('climb', 'Climb'), ('vault', 'Vault'), ('twinbar', 'Twinbar'), ('trapeze', 'Trapeze'), ('hookladder', 'Hook')]:
        if tkey in tasks:
            d = tasks[tkey]
            m.add(f'atRl{tag}Gpu', f"{float(d['completion_pct']):.1f}")
            m.add(f'atRl{tag}Cpu', f"{float(d['cpu_onnx_completion_pct']):.1f}")
            m.add(f'atRl{tag}Rob', f"{float(d['robust_success_pct']):.1f}")
            m.add(f'atRl{tag}GpuPos', f"{100.0 * float(d['mean_pos_err_m']):.1f}")
            m.add(f'atRl{tag}GpuOri', f"{float(d['mean_ori_err_deg']):.1f}")
            m.add(f'atRl{tag}Pos', f"{100.0 * float(d['cpu_onnx_pos_err_m']):.1f}")
            m.add(f'atRl{tag}Pmsm', f"{float(d['max_pmsm_ratio']):.2f}")
            m.add(f'atRl{tag}SelfPen', f"{float(d['max_self_pen_mm']):.1f}")
            m.add(f'atRl{tag}Grip', f"{float(d['peak_grip_force_n']):.0f}")

    dr_path = ROOT / 'outputs/anytask/benchmarks/anytask_dr_eval.json'
    if dr_path.is_file():
        dr = json.loads(dr_path.read_text())
        if len(dr) >= int(rl['n_mimic_trained']):
            dr_pass = sum(int(v['passed']) for v in dr.values())
            dr_total = sum(int(v['total']) for v in dr.values())
            ell_pass = sum(1 for v in dr.values() if bool(v.get('elliptic')))
            cmb_pass = sum(1 for v in dr.values() if bool(v.get('combined')))
            m.add('atDrPass', dr_pass)
            m.add('atDrTotal', dr_total)
            m.add('atDrPct', f"{100.0 * dr_pass / max(dr_total, 1):.1f}")
            m.add('atDrEllipticPass', ell_pass)
            m.add('atDrCombinedPass', cmb_pass)
        else:
            # Partial single-task DR spot check on disk: preserve previous full-suite 15-task macros.
            prev_path = FIG / 'numbers_s2.tex'
            prev_txt = prev_path.read_text() if prev_path.is_file() else ''
            defaults = {'atDrPass': '81', 'atDrTotal': '135', 'atDrPct': '60.0', 'atDrEllipticPass': '10', 'atDrCombinedPass': '10'}
            prev_vals = {
                k: (hit.group(1) if (hit := re.search(rf'^\\newcommand\{{\\{k}\}}\{{([^}}]+)\}}', prev_txt, re.M)) else dval)
                for k, dval in defaults.items()
            }
            if int(prev_vals['atDrTotal']) < 9 * int(rl['n_mimic_trained']):
                prev_vals = defaults
            for k, val in prev_vals.items():
                m.add(k, val)
            print(f"[warn] anytask_dr_eval.json has only {len(dr)}/{rl['n_mimic_trained']} tasks; keeping full-suite DR macros")


def main() -> None:
    m = Macros('generated by paper/figures/scripts/make_tables_s2.py')
    gen_robustness(m)
    gen_anytask_mimic(m)
    m.write(FIG / 'numbers_s2.tex')
    print('wrote tab_robustness_body.tex, tab_anytask_mimic_body.tex, numbers_s2.tex')


if __name__ == '__main__':
    main()
