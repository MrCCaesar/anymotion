"""Generate single-provenance Stage-2 tracking baseline table and web JSON from rollout receipts."""
from __future__ import annotations
import glob, json
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT_JSON = ROOT / 'outputs' / 'baselines' / 'tracking_summary.json'
OUT_TEX = ROOT / 'paper' / 'figures' / 'tab_baseline_tracking.tex'
NAMES = {'l2w': 'L2-W', 'l2': 'L2', 'as2w': 'As2-W', 'as2': 'As2', 'beni': 'Open-Beni',
         'tron2_wf': 'TRON 2-WF', 'tron2_sf': 'TRON 2-SF', 'g1': 'G1'}


def _read_run(run_dir: Path, ckpt_dir: Path | None = None) -> dict:
    cdir = ckpt_dir if (ckpt_dir is not None and ckpt_dir.is_dir() and ((ckpt_dir / 'best.pt').is_file() or glob.glob(str(ckpt_dir / 'ckpt_*.pt')))) else run_dir
    best_p = cdir / 'best.pt'
    ck_path = str(best_p) if best_p.is_file() else sorted(glob.glob(str(cdir / 'ckpt_*.pt')))[-1]
    ck = torch.load(ck_path, map_location='cpu', weights_only=False)
    idx = json.loads((run_dir / 'rollouts' / 'index.json').read_text())
    fam = {k: int(v['success_strict']) for k, v in idx['by_family'].items()}
    fam_tot = {k: int(v['clips']) for k, v in idx['by_family'].items()}
    return dict(
        steps=int(ck['sim_steps']), wall_min=round(float(ck['wall_time']) / 60.0, 1),
        clips=int(idx['n_clips']), tracked=int(idx['n_tracked_to_end']),
        strict=int(idx['n_success_strict']), by_family=fam, by_family_total=fam_tot,
    )


def main():
    pd_all = []
    for rb in ('l2w', 'l2', 'as2w', 'as2', 'beni', 'tron2_wf', 'tron2_sf', 'g1'):
        d = json.loads((ROOT / 'outputs' / 'baselines' / 'pd' / rb / 'pd_replay' / 'rollouts' / 'index.json').read_text())
        valid = {p.stem for p in (ROOT / 'outputs' / 'anyflip' / 'motions' / rb).glob('*.npz')}
        clips = [c for c in d.get('clips', []) if not valid or c['clip'] in valid]
        pd_all.append(dict(robot=rb, name=NAMES[rb], clips=len(clips),
                           tracked=sum(1 for c in clips if c['tracked_to_end']),
                           strict=sum(1 for c in clips if c['success_strict'])))

    specs = [
        ('l2w', 'Open-loop PD replay', ROOT / 'outputs/baselines/pd/l2w/pd_replay', None, 'Zero residual reference replay', False),
        ('l2w', 'PPO (asym., 46M)', ROOT / 'outputs/baselines/ppo/l2w/min_11', None, None, False),
        ('l2w', 'PPO (asym., 61M)', ROOT / 'outputs/baselines/ppo/l2w/steps_61M', None, None, False),
        ('l2w', 'PPO (asym., 121M)', ROOT / 'outputs/baselines/ppo/l2w/steps_121M', None, None, False),
        ('l2w', 'PPO (asym., 243M)', ROOT / 'outputs/baselines/ppo/l2w/steps_243M', None, None, False),
        ('l2w', 'BlinkMimic 2 (Ours)', ROOT / 'outputs/anyflip/mimic/l2w', ROOT / 'outputs/anyflip/mimic/l2w', 'World-model BPTT (best.pt)', True),
        ('g1', 'Open-loop PD replay', ROOT / 'outputs/baselines/pd/g1/pd_replay', None, 'Zero residual reference replay', False),
        ('g1', 'PPO (asym., 74M)', ROOT / 'outputs/baselines/ppo/g1/steps_74M', None, None, False),
        ('g1', 'PPO (asym., 148M)', ROOT / 'outputs/baselines/ppo/g1/steps_148M', None, None, False),
        ('g1', 'BlinkMimic 2 (Ours)', ROOT / 'outputs/anyflip/mimic/g1', ROOT / 'outputs/anyflip/mimic/g1', 'World-model BPTT (best.pt)', True),
    ]

    measured = [(rb, method, _read_run(rdir, cdir), note, hi) for rb, method, rdir, cdir, note, hi in specs]
    ours_by_rb = {rb: m for rb, _, m, _, hi in measured if hi}

    rows_json, rows_tex = [], []
    prev_rb = None
    for rb, method, m, note, hi in measured:
        if note is None and rb in ours_by_rb and ours_by_rb[rb]['steps'] > 0 and ours_by_rb[rb]['wall_min'] > 0:
            rs = m['steps'] / ours_by_rb[rb]['steps']
            rw = m['wall_min'] / ours_by_rb[rb]['wall_min']
            note = f"{rs:.1f}x steps / {rw:.1f}x wall vs Ours"
        budget = '0 (open-loop)' if m['steps'] == 0 else f"{m['steps'] / 1e6:.1f}M / {m['wall_min']:.1f} min"
        rows_json.append(dict(robot=rb, robot_name=NAMES[rb], method=method, budget=budget, note=note, highlight=hi, **m))
        if prev_rb is not None and prev_rb != rb:
            rows_tex.append('\\midrule')
        prev_rb = rb
        fam = m['by_family']
        ft = m['by_family_total']
        pct = 100.0 * m['strict'] / m['clips']
        meth_tex = method.replace('1x', '$1\\times$').replace('2x', '$2\\times$').replace('4x', '$4\\times$').replace('0.5x', '$0.5\\times$')
        steps_s = '--' if m['steps'] == 0 else f"{m['steps'] / 1e6:.1f}M"
        wall_s = '--' if m['wall_min'] == 0 else f"{m['wall_min']:.1f}"
        strict_s = f"{m['strict']}/{m['clips']} ({pct:.1f}\\%)"
        fam_s = f"{fam.get('pitch',0)}/{ft.get('pitch',0)} / {fam.get('twist',0)}/{ft.get('twist',0)} / {fam.get('roll',0)}/{ft.get('roll',0)}"
        if hi:
            rows_tex.append(f"{NAMES[rb]} ({m['clips']}) & \\textbf{{{meth_tex}}} & \\textbf{{{steps_s}}} & \\textbf{{{wall_s}}} & \\textbf{{{m['tracked']}/{m['clips']}}} & \\textbf{{{strict_s}}} & \\textbf{{{fam_s}}} \\\\")
        else:
            rows_tex.append(f"{NAMES[rb]} ({m['clips']}) & {meth_tex} & {steps_s} & {wall_s} & {m['tracked']}/{m['clips']} & {strict_s} & {fam_s} \\\\")

    pd_tot_tr = sum(x['tracked'] for x in pd_all)
    pd_tot_st = sum(x['strict'] for x in pd_all)
    pd_tot_cl = sum(x['clips'] for x in pd_all)
    rows_tex.append('\\midrule')
    rows_tex.append(f"All 8 robots ({pd_tot_cl}) & Open-loop PD replay & -- & -- & {pd_tot_tr}/{pd_tot_cl} & {pd_tot_st}/{pd_tot_cl} ({100.0*pd_tot_st/pd_tot_cl:.1f}\\%) & -- \\\\")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(dict(tracking=rows_json, pd_all=pd_all), indent=2) + '\n')
    hdr = ('% Auto-generated by paper/figures/scripts/make_baseline_tracking.py -- rows only (booktabs).\n'
           '% Robot (clips) & Method & Env steps & Wall [min] & Completed & Strict pass & Flips / Twists / Rolls\n')
    OUT_TEX.write_text(hdr + '\n'.join(rows_tex) + '\n')
    print(OUT_TEX.read_text())


if __name__ == '__main__':
    main()
