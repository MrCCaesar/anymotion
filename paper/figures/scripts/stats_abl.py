"""Stage-1 12-task L2-W conditioning ablation and Stage-2 wheel-spin damping ablation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot


VARIANT_ORDER = [
    ("full", "Full AnyTO"),
    ("no_motor_env", "$-$ PMSM env."),
    ("no_interior", "$-$ 4-pt interior"),
    ("no_off_sym", "$-$ off-axis/sym"),
    ("no_ori", "$-$ attitude hold"),
    ("no_land", "$-$ land damping"),
    ("none", "Constraints only"),
]

TAG_MAP = {
    "full": "Full",
    "no_motor_env": "NoEnv",
    "no_interior": "NoInt",
    "no_off_sym": "NoSym",
    "no_ori": "NoOri",
    "no_land": "NoLand",
    "none": "None",
}


def eval_to_variant(vdir: Path) -> dict:
    receipts = [json.loads(f.read_text()) for f in sorted(vdir.glob("*/receipt.json"))]
    verifies = [json.loads(f.read_text()) for f in sorted(vdir.glob("*/verify.json"))]
    conv = [r for r in receipts if r.get("converged")]
    pre, post, asym = [], [], []
    for r in conv:
        p = np.load(vdir / r["id"] / "packet.npz")
        if "takeoff_t" in p.files:
            rot = Rot.from_quat(p["root_quaternion_wxyz"][:, [1, 2, 3, 0]])
            k0 = int(round(float(p["takeoff_t"]) / 0.02))
            k1 = int(round(float(p["touchdown_t"]) / 0.02))
            st = np.degrees((rot[1:] * rot[:-1].inv()).magnitude())
            pre.append(float(st[:k0].sum() - np.degrees((rot[0].inv() * rot[k0]).magnitude())))
            post.append(float(st[k1:].sum() - np.degrees((rot[k1].inv() * rot[-1]).magnitude())))
        if "left" not in r["id"] and "right" not in r["id"]:
            q = p["joint_position"]
            asym.append(float(np.degrees(np.max(np.abs(q[:, [1, 2]] - q[:, [5, 6]])))))
    envs = [float(r.get("motor_env_max", r["tau_ratio_max"])) for r in conv]
    solves = [float(r["solve_s"]) for r in receipts]
    base_res_max = float(max(float(r.get("base_resid_mg", 0.0)) for r in conv)) if conv else 0.0
    cv_vals = [100.0 * float(v["cv_max_ms"]) for v in verifies if "cv_max_ms" in v]
    ol_rot_med = float(np.median([v["rot_err_deg"] for v in verifies])) if verifies else 0.0
    return dict(
        n=len(receipts),
        conv=len(conv),
        solve_med=float(np.median(solves)),
        pre_med=float(np.median(pre)),
        pre_p90=float(np.percentile(pre, 90)),
        pre_max=float(np.max(pre)),
        post_med=float(np.median(post)),
        post_p90=float(np.percentile(post, 90)),
        post_max=float(np.max(post)),
        asym_med=float(np.median(asym)),
        asym_max=float(np.max(asym)),
        ol_rot_med=ol_rot_med,
        cv_max_peak_cms=float(max(cv_vals)) if cv_vals else 0.0,
        base_resid_max_mg=base_res_max,
        env_peak=float(max(envs)),
        env_over=int(sum(x > 1.05 for x in envs)),
    )


def eval_wheel_run(run_dir: Path, cfg_path: Path) -> dict:
    from anyflip import load_spec
    cfg = load_spec(cfg_path)
    cont = set(cfg.get("continuous", []))
    idx = json.loads((run_dir / "rollouts" / "index.json").read_text())
    ms_p = run_dir / "min_strict.json"
    ms = json.loads(ms_p.read_text()) if ms_p.exists() else {}
    if not ms:
        import csv
        bench_dir = Path(__file__).resolve().parents[3] / "outputs/anyflip/benchmarks"
        cs_p = bench_dir / "convergence_summary.json"
        bm_p = bench_dir / "bench_mimic.json"
        fi = None
        bm_r = json.loads(bm_p.read_text()).get("robots", {}).get(run_dir.name) if bm_p.is_file() else None
        if cs_p.is_file():
            cs_r = json.loads(cs_p.read_text()).get(run_dir.name)
            if cs_r and cs_r.get("first_100_strict"):
                fi = int(cs_r["first_100_strict"])
        elif bm_r and bm_r.get("first_100_strict_iter"):
            fi = int(bm_r["first_100_strict_iter"])
        if fi is not None:
            wm = None
            log_p = run_dir / "train_log.csv"
            if log_p.is_file():
                with open(log_p) as f:
                    for row in csv.DictReader(f):
                        if int(float(row["iteration"])) == fi:
                            wm = float(row["wall_h"]) * 60.0
                            break
            if wm is None and bm_r and bm_r.get("steady_it_per_s"):
                wm = fi / float(bm_r["steady_it_per_s"]) / 60.0
            ms = dict(min_iter=fi, min_minutes=wm or 0.0)
    jnames = idx["joint_names"]
    whl_i = [i for i, n in enumerate(jnames) if n in cont]
    leg_i = [i for i, n in enumerate(jnames) if n not in cont]

    hold_whl = []
    air_whl = []
    clip_flips = []
    q2q_left_rbl = 0
    for c in idx["clips"]:
        if not c["tracked_to_end"]:
            continue
        z = np.load(run_dir / "rollouts" / f"{c['clip']}.npz")
        q = z["joint_pos"]
        dq = np.diff(q, axis=0)
        qd = dq * 50.0
        hold_n = min(40, len(qd))
        hold_whl.append(np.abs(qd[-hold_n:, whl_i]).ravel())
        air_whl.append(np.abs(qd[:, whl_i]).ravel())
        dq_leg = dq[-hold_n:, leg_i]
        sig = (np.abs(dq_leg[:-1]) > 0.002) & (np.abs(dq_leg[1:]) > 0.002) & (dq_leg[:-1] * dq_leg[1:] < 0)
        clip_flips.append(int(sig.sum(axis=0).max()))
        if c["clip"] == "Q2Q_left360" and "RBL_KNEE_JOINT" in jnames:
            ki = jnames.index("RBL_KNEE_JOINT")
            dq_k = dq[-hold_n:, ki]
            sig_k = (np.abs(dq_k[:-1]) > 0.002) & (np.abs(dq_k[1:]) > 0.002) & (dq_k[:-1] * dq_k[1:] < 0)
            q2q_left_rbl = int(sig_k.sum())

    wh_all = np.concatenate(hold_whl) if hold_whl else np.zeros(1)
    wa_all = np.concatenate(air_whl) if air_whl else np.zeros(1)
    ws = idx.get("wheel_speed_rad_s") or {}
    return dict(
        strict=int(idx["n_success_strict"]),
        n_clips=int(idx["n_clips"]),
        min_minutes=float(ms.get("min_minutes", 0.0)),
        min_iter=int(ms.get("min_iter", 0)),
        wheel_p99=float(ws.get("p99", float(np.percentile(wa_all, 99)))),
        wheel_max=float(ws.get("max", float(np.max(wa_all)))),
        wheel_hold_p95=float(np.percentile(wh_all, 95)),
        wheel_hold_p99=float(np.percentile(wh_all, 99)),
        flips_p95=int(round(float(np.percentile(clip_flips, 95)))) if clip_flips else 0,
        flips_max=int(max(clip_flips)) if clip_flips else 0,
        q2q_left_rbl_flips=q2q_left_rbl,
    )


def fmt_deg(v: float) -> str:
    return f"{v:.1f}" if v < 100.0 else f"{v:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--abl-dir", type=Path, default=Path("outputs/anyflip/ablations/abl_to31_l2w"))
    ap.add_argument("--wheel-full", type=Path, default=Path("outputs/anyflip/mimic/l2w"))
    ap.add_argument("--wheel-abl", type=Path, default=Path("outputs/anyflip/ablations/mimic_abl_nowheel/l2w"))
    ap.add_argument("--cfg", type=Path, default=Path("anyflip/configs/l2w.json"))
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()

    S = {}
    for key, _ in VARIANT_ORDER:
        vdir = a.abl_dir / key
        if vdir.is_dir():
            S[key] = eval_to_variant(vdir)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    mac = ["% generated by stats_abl.py"]
    for key, _ in VARIANT_ORDER:
        if key not in S:
            continue
        t = TAG_MAP[key]
        v = S[key]
        mac.append(rf"\newcommand{{\abl{t}Conv}}{{{v['conv']}}}")
        mac.append(rf"\newcommand{{\abl{t}Med}}{{{v['solve_med']:.1f}}}")
        mac.append(rf"\newcommand{{\abl{t}PreMed}}{{{fmt_deg(v['pre_med'])}}}")
        mac.append(rf"\newcommand{{\abl{t}PrePninety}}{{{fmt_deg(v['pre_p90'])}}}")
        mac.append(rf"\newcommand{{\abl{t}PreMax}}{{{fmt_deg(v['pre_max'])}}}")
        mac.append(rf"\newcommand{{\abl{t}PostMed}}{{{fmt_deg(v['post_med'])}}}")
        mac.append(rf"\newcommand{{\abl{t}PostPninety}}{{{fmt_deg(v['post_p90'])}}}")
        mac.append(rf"\newcommand{{\abl{t}PostMax}}{{{fmt_deg(v['post_max'])}}}")
        mac.append(rf"\newcommand{{\abl{t}AsymMed}}{{{fmt_deg(v['asym_med'])}}}")
        mac.append(rf"\newcommand{{\abl{t}AsymMax}}{{{fmt_deg(v['asym_max'])}}}")
        mac.append(rf"\newcommand{{\abl{t}OlRotMed}}{{{v['ol_rot_med']:.1f}}}")
        mac.append(rf"\newcommand{{\abl{t}BaseResMax}}{{{v['base_resid_max_mg']:.3f}}}")
        mac.append(rf"\newcommand{{\abl{t}CvMaxPeak}}{{{v['cv_max_peak_cms']:.2f}}}")
        mac.append(rf"\newcommand{{\abl{t}EnvPk}}{{{v['env_peak']:.2f}}}")
        mac.append(rf"\newcommand{{\abl{t}EnvOver}}{{{v['env_over']}}}")

    wheel_summary = {}
    if (a.wheel_full / "rollouts" / "index.json").exists():
        wf = eval_wheel_run(a.wheel_full, a.cfg)
        wheel_summary["full"] = wf
        mac.append(rf"\newcommand{{\wspFullStrict}}{{{wf['strict']}}}")
        mac.append(rf"\newcommand{{\wspFullMin}}{{{wf['min_minutes']:.1f}}}")
        mac.append(rf"\newcommand{{\wspFullPninetyNine}}{{{wf['wheel_p99']:.1f}}}")
        mac.append(rf"\newcommand{{\wspFullMax}}{{{wf['wheel_max']:.1f}}}")
        mac.append(rf"\newcommand{{\wspFullHoldPninetyFive}}{{{wf['wheel_hold_p95']:.1f}}}")
        mac.append(rf"\newcommand{{\wspFullHoldPninetyNine}}{{{wf['wheel_hold_p99']:.1f}}}")
        mac.append(rf"\newcommand{{\wspFullFlips}}{{{wf['flips_p95']}}}")
        mac.append(rf"\newcommand{{\wspFullFlipsMax}}{{{wf['flips_max']}}}")
    if (a.wheel_abl / "rollouts" / "index.json").exists():
        wa = eval_wheel_run(a.wheel_abl, a.cfg)
        wheel_summary["no_wheel_spin"] = wa
        mac.append(rf"\newcommand{{\wspNoStrict}}{{{wa['strict']}}}")
        mac.append(rf"\newcommand{{\wspNoMin}}{{{wa['min_minutes']:.1f}}}")
        mac.append(rf"\newcommand{{\wspNoPninetyNine}}{{{wa['wheel_p99']:.0f}}}")
        mac.append(rf"\newcommand{{\wspNoMax}}{{{wa['wheel_max']:.0f}}}")
        mac.append(rf"\newcommand{{\wspNoHoldPninetyFive}}{{{wa['wheel_hold_p95']:.1f}}}")
        mac.append(rf"\newcommand{{\wspNoHoldPninetyNine}}{{{wa['wheel_hold_p99']:.1f}}}")
        mac.append(rf"\newcommand{{\wspNoFlips}}{{{wa['flips_p95']}}}")
        mac.append(rf"\newcommand{{\wspNoFlipsMax}}{{{wa['flips_max']}}}")

    (a.out_dir / "numbers_abl.tex").write_text("\n".join(mac) + "\n")

    lines = [
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Variant & Med [s] & OL rot & Pre med/max & Post med/max & Asym med/max & Env pk \\",
        r"\midrule",
    ]
    for key, label in VARIANT_ORDER:
        if key not in S:
            continue
        v = S[key]
        med_s = f"{v['solve_med']:.1f}"
        ol_s = f"{v['ol_rot_med']:.1f}" + r"$^\circ$"
        pre_s = f"{fmt_deg(v['pre_med'])}/{fmt_deg(v['pre_max'])}"
        post_s = f"{fmt_deg(v['post_med'])}/{fmt_deg(v['post_max'])}"
        asym_s = f"{fmt_deg(v['asym_med'])}/{fmt_deg(v['asym_max'])}" + r"$^\circ$"
        env_s = f"{v['env_peak']:.2f} ({v['env_over']})"
        if key == "full":
            lines.append(rf"\textbf{{{label}}} & {med_s} & {ol_s} & {pre_s} & {post_s} & {asym_s} & {env_s} \\")
        elif key == "no_motor_env":
            lines.append(rf"{label} & {med_s} & {ol_s} & {pre_s} & {post_s} & {asym_s} & \textbf{{{env_s}}} \\")
        elif key == "no_interior":
            lines.append(rf"{label} & {med_s} & {ol_s} & {pre_s} & {post_s} & {asym_s} & {env_s} \\")
        elif key == "no_off_sym":
            lines.append(rf"{label} & {med_s} & {ol_s} & {pre_s} & {post_s} & \textbf{{{asym_s}}} & {env_s} \\")
        elif key == "no_ori":
            lines.append(rf"{label} & {med_s} & {ol_s} & \textbf{{{pre_s}}} & \textbf{{{post_s}}} & {asym_s} & {env_s} \\")
        elif key == "no_land":
            lines.append(rf"{label} & {med_s} & {ol_s} & \textbf{{{pre_s}}} & \textbf{{{post_s}}} & {asym_s} & {env_s} \\")
        else:
            lines.append(rf"{label} & {med_s} & \textbf{{{ol_s}}} & \textbf{{{pre_s}}} & \textbf{{{post_s}}} & \textbf{{{asym_s}}} & {env_s} \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (a.out_dir / "tab_abl_body.tex").write_text("\n".join(lines) + "\n")

    out_json = dict(to_ablation=S, wheel_spin_ablation=wheel_summary)
    (a.out_dir / "ablation_stats.json").write_text(json.dumps(out_json, indent=1) + "\n")
    print(json.dumps(out_json, indent=1))


if __name__ == "__main__":
    main()
