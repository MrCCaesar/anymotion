"""LaTeX tables and macros for the AnyTask section from canonical single-provenance receipts (CPU only).

Sources:
  outputs/anytask/benchmarks/anytask_to_bench.json  cold-start unified compile_motion benchmark
  outputs/anytask/tasks/<domain>/<task>/receipt.json 250 Hz physics audit receipts
  outputs/anytask/sweeps/poles/sweep.json           solved 3-mu friction sweep of poles
  outputs/anytask/benchmarks/anytask_rl_bench.json  Stage-2 BlinkMimic 2 15-task benchmark
  outputs/anytask/benchmarks/anytask_dr_eval.json   9-axis CPU ONNX DR stress evaluation

tab_anytask_body.tex        one row per task: robot, duration, phases, NLP size, iterations, wall time, 250 Hz audit
tab_anytask_mimic_body.tex  Stage-2 BlinkMimic 2 15-task table with matched multi-body Robot labels
numbers_anytask.tex         \\at... Stage-1 macros used in the prose
numbers_s2.tex              updates/appends \\atDrPass, \\atDrTotal, \\atDrPct macros
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'outputs/anytask'
TASKS_DIR = OUT / 'tasks'
FIG = Path(__file__).resolve().parents[1]
ORDER = {'parkour': ['poles', 'climb', 'wallbounce', 'wallflip', 'webster', 'vault'],
         'apparatus': ['twinbar', 'thomas', 'diving', 'ladder', 'spiderman', 'halfpipe'],
         'multibody': ['tosscatch', 'hookladder', 'trapeze']}
ROBOT = {'halfpipe': 'L2-W', 'tosscatch': 'G1+Beni', 'hookladder': 'G1+ladder', 'trapeze': '2$\\times$G1'}
ROBOT_NICE = {'g1': 'G1', 'l2w': 'L2-W'}
DOMN = {'parkour': 'Parkour', 'apparatus': 'Apparatus', 'multibody': 'Multi-body'}
WORDS = {0: 'zero', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight'}
PEN_KEYS = ('max_self_pen_mm', 'max_env_pen_mm', 'max_mujoco_self_pen_mm', 'max_mujoco_env_pen_mm')


def fmt_int(v):
    return f"{v:,}".replace(',', '{,}')


def _max_pen_mm(task: str, audit: dict) -> float:
    """Return true max penetration across canonical and MuJoCo-prefixed audit keys."""
    vals = [float(audit[k]) for k in PEN_KEYS if audit.get(k) is not None]
    if not vals:
        raise KeyError(f"Task {task!r} audit missing all penetration keys {PEN_KEYS}")
    return max(vals)


def _check_duration_consistency(task: str, entry: dict) -> float:
    """Fail loudly if top-level duration_s disagrees with audit or audit_250hz duration_s."""
    d_top = entry.get('duration_s')
    if d_top is None:
        raise KeyError(f"Task {task!r} missing top-level duration_s")
    d_top = float(d_top)
    for label in ('audit', 'audit_250hz'):
        sub = entry.get(label) or {}
        d_sub = sub.get('duration_s')
        if d_sub is not None and abs(d_top - float(d_sub)) > 0.05:
            raise ValueError(
                f"Duration mismatch for task {task!r}: top-level duration_s={d_top:.4f}s "
                f"vs {label}.duration_s={float(d_sub):.4f}s (diff={abs(d_top - float(d_sub)):.4f}s > 0.05s)"
            )
    return d_top


def bench_row(b_map, dom, t):
    b = b_map[t]
    a = b['audit']
    dur = _check_duration_consistency(t, b)
    rec = json.loads((TASKS_DIR / dom / t / 'receipt.json').read_text())
    pen = _max_pen_mm(t, a)
    return dict(src='bench', ok=b['ok'], status=b['status'], dur=dur,
                nph=len(rec['solver'].get('phase_durations', {})),
                nx=b['nx'], calls=b['n_ipopt_calls'], it=b['iters'], wall=b['total_s'],
                tau=a['max_tau_ratio'], pm=a['max_pmsm_ratio'], res=a['max_base_wrench_mg'], pen=pen,
                n3=b['audit_250hz'].get('newton_3rd_law_max_res_n'))


def write_stage2_anytask(fig_dir: Path) -> None:
    """Write Table 10 (tab_anytask_mimic_body.tex) with consistent Robot labels and DR macros into numbers_s2.tex."""
    rl_path = OUT / 'benchmarks/anytask_rl_bench.json'
    if rl_path.is_file():
        rl = json.loads(rl_path.read_text())
        tasks = rl['tasks']
        rows = []
        for dom, ts in ORDER.items():
            rows.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{DOMN[dom]}}}}} \\\\")
            for t in ts:
                d = tasks[t]
                gpu_ok = bool(d['tracked_full'])
                cpu_ok = bool(d['cpu_onnx_tracked_full'])
                gpu_s = f"\\textbf{{{d['completion_pct']:.1f}}}" if gpu_ok else f"{d['completion_pct']:.1f}"
                cpu_s = f"\\textbf{{{d['cpu_onnx_completion_pct']:.1f}}}" if cpu_ok else f"{d['cpu_onnx_completion_pct']:.1f}"
                rob_s = f"\\textbf{{{d['robust_success_pct']:.1f}}}" if d['robust_success_pct'] >= 99.9 else f"{d['robust_success_pct']:.1f}"
                pos_cm = 100.0 * float(d['cpu_onnx_pos_err_m'])
                pmsm = float(d['max_pmsm_ratio'])
                grip_s = f"{d['peak_grip_force_n']:.0f}" if d['peak_grip_force_n'] > 0 else '--'
                robot_lbl = ROBOT.get(t, ROBOT_NICE.get(d['robot'], d['robot']))
                rows.append(
                    f"\\texttt{{{t}}} & {robot_lbl} & "
                    f"{d['train_iters']:,} & {d['train_s'] / 60.0:.1f} & "
                    f"{d['pd_baseline_completion_pct']:.1f} & {gpu_s} & {cpu_s} & {rob_s} & "
                    f"{pos_cm:.1f} & {pmsm:.2f} & {grip_s} \\\\"
                )
        (fig_dir / 'tab_anytask_mimic_body.tex').write_text('\n'.join(rows) + '\n')

    dr_path = OUT / 'benchmarks/anytask_dr_eval.json'
    if dr_path.is_file():
        dr = json.loads(dr_path.read_text())
        n_expected = sum(len(ts) for ts in ORDER.values())
        if len(dr) >= n_expected:
            dr_pass = sum(int(v['passed']) for v in dr.values())
            dr_total = sum(int(v['total']) for v in dr.values())
            if dr_total <= 0:
                raise ValueError(f"Invalid anytask_dr_eval.json total={dr_total}")
            dr_pct = f"{100.0 * dr_pass / dr_total:.1f}"
            s2_path = fig_dir / 'numbers_s2.tex'
            existing = s2_path.read_text().splitlines() if s2_path.is_file() else ['% generated by paper/figures/scripts/anytask_tables.py']
            filtered = [ln for ln in existing if not re.match(r'^\\newcommand\{\\atDr(Pass|Total|Pct)\}', ln)]
            filtered.extend([
                f'\\newcommand{{\\atDrPass}}{{{dr_pass}}}',
                f'\\newcommand{{\\atDrTotal}}{{{dr_total}}}',
                f'\\newcommand{{\\atDrPct}}{{{dr_pct}}}',
            ])
            s2_path.write_text('\n'.join(filtered) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', type=Path, default=FIG)
    args = ap.parse_args()
    fig_dir = args.out_dir
    fig_dir.mkdir(parents=True, exist_ok=True)

    bench = json.loads((OUT / 'benchmarks/anytask_to_bench.json').read_text())
    b_map = {r['task']: r for r in bench['tasks']}
    sweep = json.loads((OUT / 'sweeps/poles/sweep.json').read_text())
    sw = {r['value']: r for r in sweep['results']}
    rows, recs = [], {}
    for dom, ts in ORDER.items():
        rows.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{{DOMN[dom]}}}}} \\\\")
        for t in ts:
            rec = bench_row(b_map, dom, t)
            recs[t] = rec
            mark = '' if rec['status'] == 'Solve_Succeeded' else '$^{\\ddagger}$'
            bold = (lambda v, lim, f: '--' if v is None else (f"\\textbf{{{v:{f}}}}" if v > lim else f"{v:{f}}"))
            num = (lambda v, f: '--' if v is None else f"{v:{f}}")
            stages = f"\\,({rec['calls']})" if rec['calls'] and rec['calls'] > 1 else ''
            rows.append(
                f"\\texttt{{{t}}}{mark} & {ROBOT.get(t, 'G1')} & {num(rec['dur'], '.2f')} & {rec['nph']} & "
                f"{rec['nx'] / 1e3:.1f}k{stages} & {num(rec['it'], 'd')} & {num(None if rec['wall'] is None else rec['wall'] / 60, '.1f')} & "
                f"{bold(rec['tau'], 1.0, '.2f')} & {num(rec['pm'], '.2f')} & {num(rec['res'], '.2f')} & {bold(rec['pen'], 10.0, '.1f')} \\\\")
    (fig_dir / 'tab_anytask_body.tex').write_text('\n'.join(rows) + '\n')

    B = recs
    solved = {t: x for t, x in recs.items() if x['ok']}
    aud = {t: x for t, x in recs.items() if x['tau'] is not None}
    walls = sorted(x['wall'] for x in recs.values())
    tau_over = sorted(t for t, x in aud.items() if x['tau'] > 1.0)
    pen_over = sorted(t for t, x in aud.items() if x['pen'] > 10.0)
    nxs = [x['nx'] for x in recs.values()]
    vault = b_map['vault']
    hk_arch = b_map['hookladder']
    v_rec = json.loads((TASKS_DIR / 'parkour/vault/receipt.json').read_text())
    v_segs = [s['nx'] for s in v_rec['solver'].get('telemetry', {}).get('segments', [])] or [c['nx'] for c in vault.get('calls', [])]
    m = {
        'atNtasks': len(recs), 'atNbench': len(B), 'atNbenchOk': sum(bool(x['ok']) for x in B.values()),
        'atNsolved': len(solved), 'atNaudited': len(aud),
        'atNsucc': sum(x['status'] == 'Solve_Succeeded' for x in recs.values()),
        'atWallMinMin': f"{walls[0] / 60:.1f}", 'atWallMaxMin': f"{walls[-1] / 60:.1f}",
        'atWallMedMin': f"{walls[len(walls) // 2] / 60:.1f}", 'atWallTotalH': f"{sum(walls) / 3600:.1f}",
        'atItMin': min(x['it'] for x in recs.values()), 'atItMax': max(x['it'] for x in recs.values()),
        'atResMax': f"{max(x['res'] for x in aud.values()):.2f}",
        'atResMed': f"{sorted(x['res'] for x in aud.values())[len(aud) // 2]:.2f}",
        'atPmMax': f"{max(x['pm'] for x in aud.values()):.2f}", 'atTauMax': f"{max(x['tau'] for x in aud.values()):.3f}",
        'atTauOverN': WORDS.get(len(tau_over), str(len(tau_over))), 'atTauOverList': ', '.join(f'\\texttt{{{t}}}' for t in tau_over),
        'atPenOverN': WORDS.get(len(pen_over), str(len(pen_over))), 'atPenOverList': ', '.join(f'\\texttt{{{t}}}' for t in pen_over),
        'atPenMax': f"{max(x['pen'] for x in aud.values()):.0f}",
        'atPenCleanN': sum(x['pen'] <= 5.0 for x in aud.values()),
        'atNxMin': fmt_int(min(nxs)), 'atNxMax': fmt_int(max(nxs)),
        'atVaultStageNx': ', '.join(fmt_int(v) for v in v_segs),
        'atVaultIters': vault['iters'],
        'atHookArchIters': hk_arch['iters'], 'atHookArchStatus': hk_arch['status'].replace('_', '\\_'),
        'atDivingRevs': f"{b_map['diving']['audit_250hz']['total_3d_revolutions']:.2f}",
        'atHalfpipeGapM': f"{b_map['halfpipe']['audit_250hz']['gap_flight_dx_m']:.2f}",
        'atHookTowerPen': f"{b_map['hookladder']['audit_250hz']['max_mujoco_body_tower_pen_mm']:.1f}",
        'atHookSelfPen': f"{b_map['hookladder']['audit_250hz']['max_mujoco_self_pen_mm']:.1f}",
        'atSweepNx': fmt_int(sweep['results'][0]['nx']), 'atSweepNph': sweep['results'][0]['n_phases'],
    }
    for key, mu in (('Lo', 0.75), ('Mid', 0.85), ('Hi', 0.95)):
        r = sw[mu]; a = r['audit_250hz']
        m.update({f'atSw{key}It': r['iters'], f'atSw{key}Wall': f"{r['wall_s'] / 60:.1f}", f'atSw{key}Tau': f"{a['max_tau_ratio']:.3f}",
                  f'atSw{key}Pm': f"{a['max_pmsm_ratio']:.3f}", f'atSw{key}Res': f"{a['max_base_wrench_mg']:.3f}",
                  f'atSw{key}Cop': f"{1000 * a['max_pole_cop_radius_m']:.0f}", f'atSw{key}Cone': f"{a['max_cone_viol_mg']:.3f}"})
    (fig_dir / 'numbers_anytask.tex').write_text(
        '% generated by paper/figures/scripts/anytask_tables.py\n' + ''.join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in m.items()))
    write_stage2_anytask(fig_dir)
    print('wrote tables and', len(m), 'macros; tau>1:', tau_over, 'pen>10mm:', pen_over)
    for k, v in m.items():
        print(f'  {k} = {v}')


if __name__ == '__main__':
    main()
