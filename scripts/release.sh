#!/usr/bin/env bash
# Reproducible release packager for AnyMotion (CPU only).
#
# Runs scripts/check_consistency.py, builds paper.pdf, generates to_timing.csv and
# mimic_timing.csv, packages to_trajectories.tar.gz, mimic_policies.tar.gz, web.tar.gz,
# copies all 11 canonical benchmark receipts, verifies tarball integrity, generates
# SHA256SUMS.txt, and optionally uploads to a GitHub Release via `gh release`.
#
# Usage:
#   scripts/release.sh [--out DIR] [--upload TAG]
set -euo pipefail

OUT_DIR="/tmp/anymotion_release"
UPLOAD_TAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      OUT_DIR="${2:?--out requires a directory}"
      shift 2
      ;;
    --upload)
      UPLOAD_TAG="${2:?--upload requires a release tag (e.g. v0.1.0)}"
      shift 2
      ;;
    -h|--help)
      echo "usage: $0 [--out DIR] [--upload TAG]"
      exit 0
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-$ROOT/.venv/bin/python}"
cd "$ROOT"

echo "[release] Step 1/7: running repository consistency checks..."
"$PY" "$ROOT/scripts/check_consistency.py"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR"

echo "[release] Step 2/7: building paper.pdf..."
"$ROOT/scripts/paper.sh"
cp "$ROOT/paper/build/main.pdf" "$OUT_DIR/paper.pdf"

echo "[release] Step 3/7: building to_timing.csv and mimic_timing.csv..."
"$PY" - "$ROOT" "$OUT_DIR" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
out_dir = Path(sys.argv[2])

# 1. to_timing.csv (AnyFlip 489 tasks + AnyTask 15 tasks)
to_fields = [
    'suite', 'domain', 'robot', 'task', 'ok', 'status', 'iters',
    'solve_s', 'total_s', 'max_tau_ratio', 'max_pmsm_ratio', 'base_resid_mg',
]
with open(out_dir / 'to_timing.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=to_fields)
    w.writeheader()
    af_csv = root / 'outputs/anyflip/benchmarks/anyflip_to_tasks.csv'
    with open(af_csv, newline='', encoding='utf-8') as src:
        for row in csv.DictReader(src):
            w.writerow({
                'suite': 'anyflip',
                'domain': 'flat_ground',
                'robot': row['robot'],
                'task': row['id'],
                'ok': row['converged'],
                'status': row['status'],
                'iters': row['iters'],
                'solve_s': row['solve_s'],
                'total_s': row['solve_s'],
                'max_tau_ratio': row['tau_ratio_max'],
                'max_pmsm_ratio': row['motor_env_max'],
                'base_resid_mg': row['base_resid_mg'],
            })
    at_json = json.loads((root / 'outputs/anytask/benchmarks/anytask_to_bench.json').read_text(encoding='utf-8'))
    for r in at_json['tasks']:
        a = r['audit']
        w.writerow({
            'suite': 'anytask',
            'domain': r['domain'],
            'robot': r['robot'],
            'task': r['task'],
            'ok': r['ok'],
            'status': r['status'],
            'iters': r['iters'],
            'solve_s': r['solve_s'],
            'total_s': r['total_s'],
            'max_tau_ratio': round(float(a['max_tau_ratio']), 4),
            'max_pmsm_ratio': round(float(a['max_pmsm_ratio']), 4),
            'base_resid_mg': round(float(a['max_base_wrench_mg']), 4),
        })

# 2. mimic_timing.csv (AnyFlip 8 robots + AnyTask 15 tasks)
mimic_fields = [
    'suite', 'target', 'robot', 'train_iters', 'train_s',
    'gpu_pass', 'cpu_onnx_pass', 'total_items', 'robust_pct',
]
with open(out_dir / 'mimic_timing.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.DictWriter(f, fieldnames=mimic_fields)
    w.writeheader()
    bm = json.loads((root / 'outputs/anyflip/benchmarks/bench_mimic.json').read_text(encoding='utf-8'))
    for robot, d in bm['robots'].items():
        w.writerow({
            'suite': 'anyflip',
            'target': robot,
            'robot': robot,
            'train_iters': d['run_iters'],
            'train_s': d['train_s'],
            'gpu_pass': d['gpu_strict'],
            'cpu_onnx_pass': d['cpu_onnx_strict'],
            'total_items': d['clips'],
            'robust_pct': '',
        })
    rl = json.loads((root / 'outputs/anytask/benchmarks/anytask_rl_bench.json').read_text(encoding='utf-8'))
    for task, d in rl['tasks'].items():
        w.writerow({
            'suite': 'anytask',
            'target': task,
            'robot': d['robot'],
            'train_iters': d['train_iters'],
            'train_s': d['train_s'],
            'gpu_pass': 1 if d['tracked_full'] else 0,
            'cpu_onnx_pass': 1 if d['cpu_onnx_tracked_full'] else 0,
            'total_items': 1,
            'robust_pct': d['robust_success_pct'],
        })
PY

echo "[release] Step 4/7: copying all 11 canonical benchmark receipts..."
RECEIPTS=(
  "outputs/anyto/bench/anyto_bench.json"
  "outputs/anyflip/benchmarks/bench_to.json"
  "outputs/anyflip/benchmarks/anyflip_to_tasks.csv"
  "outputs/anyflip/benchmarks/mem_trace.csv"
  "outputs/anyflip/benchmarks/bench_mimic.json"
  "outputs/anyflip/benchmarks/anyflip_mimic_clips.csv"
  "outputs/anyflip/benchmarks/anyflip_mimic_convergence.csv"
  "outputs/anyflip/benchmarks/convergence_summary.json"
  "outputs/anytask/benchmarks/anytask_to_bench.json"
  "outputs/anytask/benchmarks/anytask_rl_bench.json"
  "outputs/anytask/benchmarks/anytask_dr_eval.json"
)
for rel in "${RECEIPTS[@]}"; do
  if [[ ! -f "$ROOT/$rel" ]]; then
    echo "[release] ERROR: missing benchmark receipt: $rel" >&2
    exit 1
  fi
  cp "$ROOT/$rel" "$OUT_DIR/$(basename "$rel")"
done

echo "[release] Step 5/7: packaging to_trajectories.tar.gz, mimic_policies.tar.gz, web.tar.gz..."
tar -czf "$OUT_DIR/to_trajectories.tar.gz" -C "$ROOT" \
  outputs/anyflip/motions \
  --exclude='*.mp4' --exclude='*.log' --exclude='*.png' --exclude='*.jpg' \
  outputs/anyflip/to \
  outputs/anytask/tasks

MIMIC_LIST="$(mktemp)"
trap 'rm -f "$MIMIC_LIST"' EXIT
find outputs/anyflip/mimic -maxdepth 3 \( \
    -name 'args.json' -o -name 'best.pt' -o -name 'policy.onnx' -o -name 'policy_spec.json' \
    -o -name 'cpu_eval.json' -o -name 'scene.xml' \
  \) | sort > "$MIMIC_LIST"
find outputs/anytask/mimic -maxdepth 3 \( \
    -name 'mimic_policy.pt' -o -name 'mimic_eval.json' -o -path '*/web_mimic/*' \
  \) | sort >> "$MIMIC_LIST"
if [[ ! -s "$MIMIC_LIST" ]]; then
  echo "[release] ERROR: no mimic policy artifacts found under outputs/{anyflip,anytask}/mimic" >&2
  exit 1
fi
tar -czf "$OUT_DIR/mimic_policies.tar.gz" -C "$ROOT" -T "$MIMIC_LIST"

"$ROOT/scripts/web.sh" build
tar -czf "$OUT_DIR/web.tar.gz" -C "$ROOT/outputs/web" site

echo "[release] Step 6/7: verifying tarball integrity and generating SHA256SUMS.txt..."
for tb in to_trajectories.tar.gz mimic_policies.tar.gz web.tar.gz; do
  tar -tzf "$OUT_DIR/$tb" > /dev/null
done
(
  cd "$OUT_DIR"
  sha256sum \
    paper.pdf \
    to_timing.csv \
    mimic_timing.csv \
    to_trajectories.tar.gz \
    mimic_policies.tar.gz \
    web.tar.gz \
    anyto_bench.json \
    bench_to.json \
    anyflip_to_tasks.csv \
    mem_trace.csv \
    bench_mimic.json \
    anyflip_mimic_clips.csv \
    anyflip_mimic_convergence.csv \
    convergence_summary.json \
    anytask_to_bench.json \
    anytask_rl_bench.json \
    anytask_dr_eval.json \
    > SHA256SUMS.txt
  sha256sum -c SHA256SUMS.txt
)

echo "[release] Step 7/7: packaged release bundle in $OUT_DIR:"
ls -lh "$OUT_DIR"

if [[ -n "$UPLOAD_TAG" ]]; then
  command -v gh >/dev/null 2>&1 || { echo "[release] ERROR: gh CLI not found" >&2; exit 1; }
  echo "[release] Uploading release assets to GitHub tag $UPLOAD_TAG..."
  if gh release view "$UPLOAD_TAG" >/dev/null 2>&1; then
    gh release upload "$UPLOAD_TAG" "$OUT_DIR"/* --clobber
  else
    gh release create "$UPLOAD_TAG" "$OUT_DIR"/* --title "$UPLOAD_TAG" --generate-notes
  fi
fi
