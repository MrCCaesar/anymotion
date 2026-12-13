"""Library statistics from the TO receipts: LaTeX table body + solve-time figure + JSON summary."""
import argparse
import json
from pathlib import Path

import numpy as np

import common
from common import C


def load(d):
    R, V = [], []
    for f in sorted(Path(d).glob('*/receipt.json')):
        R.append(json.loads(f.read_text()))
        v = f.parent / 'verify.json'
        if v.exists():
            V.append(json.loads(v.read_text()))
    return R, V


def excess(d, ids):
    """Excess rotation (path length - net rotation) before take-off / after touch-down, flight tasks only."""
    from scipy.spatial.transform import Rotation as Rot
    pre, post = [], []
    for i in ids:
        p = np.load(Path(d) / i / 'packet.npz')
        if 'takeoff_t' not in p.files:
            continue
        R = Rot.from_quat(p['root_quaternion_wxyz'][:, [1, 2, 3, 0]])
        k0, k1 = int(round(float(p['takeoff_t']) / 0.02)), int(round(float(p['touchdown_t']) / 0.02))
        st = np.degrees((R[1:] * R[:-1].inv()).magnitude())
        pre.append(st[:k0].sum() - np.degrees((R[0].inv() * R[k0]).magnitude()))
        post.append(st[k1:].sum() - np.degrees((R[k1].inv() * R[-1]).magnitude()))
    return np.array(pre), np.array(post)


def summarize(R, V, d=None):
    s = np.array([r['solve_s'] for r in R])
    it = np.array([r['iters'] for r in R])
    st = [r['status'] for r in R]
    Rc = [r for r in R if r.get('converged')] or R
    envs = [r.get('motor_env_max', r['tau_ratio_max']) for r in Rc]
    out = dict(n=len(R), optimal=st.count('Solve_Succeeded'), acceptable=st.count('Solved_To_Acceptable_Level'),
               solve_min=float(s.min()), solve_med=float(np.median(s)), solve_p90=float(np.percentile(s, 90)), solve_max=float(s.max()),
               it_med=float(np.median(it)), it_max=int(it.max()), cpu_min=float(s.sum() / 60),
               tau_peak=max(r['tau_ratio_max'] for r in Rc), tau_over=sum(r['tau_ratio_max'] > 1.0 for r in Rc),
               tau_med=float(np.median([r['tau_ratio_max'] for r in Rc])),
               env_peak=max(envs), env_over=sum(v > 1.05 for v in envs), env_med=float(np.median(envs)),
               clear_viol_cm=100 * max(0.0, -min(r['clear_margin_m'] for r in Rc)),
               clear_viol_n=sum(r['clear_margin_m'] < 0 for r in Rc))
    pre, post = excess(d, [r['id'] for r in Rc])
    out.update(flight_n=len(pre), pre_med=float(np.median(pre)), pre_max=float(pre.max()), post_med=float(np.median(post)),
               post_p90=float(np.percentile(post, 90)), post_max=float(post.max()))
    V = [v for v in V if 'rot_err_deg' in v]
    if V:
        a = np.array([v['rot_err_deg'] for v in V])
        out.update(rot_max=max(v['rot_err_deg'] for v in V), rot_n30=sum(v['rot_err_deg'] > 30 for v in V))
        out.update(replay_n=len(V), rot_med=float(np.median(a)), rot_p90=float(np.percentile(a, 90)),
                   pos_med_cm=100 * float(np.median([v['pos_err_m'] for v in V])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lib', action='append', required=True, help='name=DIR, e.g. l2w=outputs/to18')
    ap.add_argument('--out-dir', type=Path, required=True)
    a = ap.parse_args()
    libs = dict(x.split('=', 1) for x in a.lib)
    data = {k: load(v) for k, v in libs.items()}
    S = {k: summarize(*v, libs[k]) for k, v in data.items()}
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / 'library_stats.json').write_text(json.dumps(S, indent=1))
    keys = [k for k in common.ROBOTS if k in S]
    tag = dict(l2w='L', l2='Lp', as2w='A', as2='Ap', beni='B', tron2_wf='Tw', tron2_sf='Tp', g1='G')
    mac = []
    for r in keys:
        for k, v in S[r].items():
            key = ''.join(c for c in k.replace('p90', 'pninety') if c.isalpha())
            if isinstance(v, float) and (k.startswith('tau') or k.startswith('env')):
                mac.append(rf"\newcommand{{\stat{tag[r]}{key}}}{{{v:.2f}}}")
                continue
            mac.append(rf"\newcommand{{\stat{tag[r]}{key}}}{{{v:.1f}}}" if isinstance(v, float) and abs(v) < 100 else
                       rf"\newcommand{{\stat{tag[r]}{key}}}{{{v:.0f}}}" if isinstance(v, float) else rf"\newcommand{{\stat{tag[r]}{key}}}{{{v}}}")
    tot_n = sum(S[r]['n'] for r in keys)
    tot_conv = sum(S[r]['optimal'] + S[r]['acceptable'] for r in keys)
    tot_opt = sum(S[r]['optimal'] for r in keys)
    tot_acc = sum(S[r]['acceptable'] for r in keys)
    mac.append(rf"\newcommand{{\statTotalN}}{{{tot_n}}}")
    mac.append(rf"\newcommand{{\statTotalConv}}{{{tot_conv}}}")
    mac.append(rf"\newcommand{{\statTotalOpt}}{{{tot_opt}}}")
    mac.append(rf"\newcommand{{\statTotalAcc}}{{{tot_acc}}}")
    mac.append(rf"\newcommand{{\statMinSolveLo}}{{{min(S[r]['solve_min'] for r in keys):.1f}}}")
    mac.append(rf"\newcommand{{\statMinSolveHi}}{{{max(S[r]['solve_min'] for r in keys):.1f}}}")
    mac.append(rf"\newcommand{{\statTotalCpuMin}}{{{sum(S[r]['cpu_min'] for r in keys):.0f}}}")
    (a.out_dir / 'numbers_to.tex').write_text('% generated by stats_to.py\n' + '\n'.join(mac) + '\n')

    rows = [
        ('Tasks (Opt/Acc)', lambda s: f"{s['n']} ({s['optimal']}/{s['acceptable']})"),
        ('Solve min / med [s]', lambda s: f"{s['solve_min']:.1f}/{s['solve_med']:.0f}"),
        ('Solve p90 / max [s]', lambda s: f"{s['solve_p90']:.0f}/{s['solve_max']:.0f}"),
        ('Total solve [min]', lambda s: f"{s['cpu_min']:.0f}"),
        (r'Peak $|\tau|/\tau_{\max}$ ($>1$) / PMSM ($>1.05$)', lambda s: f"{s['tau_peak']:.2f} ({s['tau_over']}) / {s['env_peak']:.2f} ({s['env_over']})"),
        ('Clearance viol. [cm]', lambda s: f"{s['clear_viol_cm']:.1f}"),
        (r'Replay att. med [$^\circ$] / pos [cm]', lambda s: f"{s['rot_med']:.1f} / {s['pos_med_cm']:.1f}" if 'rot_med' in s else '--'),
    ]
    lines = [r'\begin{tabular}{@{}l' + 'c' * len(keys) + '@{}}', r'\toprule',
             ' & '.join([''] + [common.ROBOT_LABEL[r] for r in keys]) + r' \\', r'\midrule']
    for lab, fn in rows:
        lines.append(lab + ' & ' + ' & '.join(fn(S[r]) for r in keys) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    (a.out_dir / 'tab_to_body.tex').write_text('\n'.join(lines) + '\n')
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
