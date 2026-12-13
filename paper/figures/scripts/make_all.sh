#!/usr/bin/env bash
# Regenerate every figure, LaTeX table body, and generated macro of the AnyMotion paper (CPU only).
# Optional flag: --with-eval  also re-runs CPU robustness/DR/Pinocchio benchmark evaluators first.
set -euo pipefail
WITH_EVAL=0
for arg in "$@"; do
  case "$arg" in
    --with-eval) WITH_EVAL=1 ;;
    -h|--help)
      echo "usage: $0 [--with-eval]"
      exit 0
      ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
FIG="$ROOT/paper/figures"
L2W=${L2W_TO:-$ROOT/outputs/anyflip/to/l2w}
L2=${L2_TO:-$ROOT/outputs/anyflip/to/l2}
AS2W=${AS2W_TO:-$ROOT/outputs/anyflip/to/as2w}
AS2=${AS2_TO:-$ROOT/outputs/anyflip/to/as2}
BENI=${BENI_TO:-$ROOT/outputs/anyflip/to/beni}
T2WF=${T2WF_TO:-$ROOT/outputs/anyflip/to/tron2_wf}
T2SF=${T2SF_TO:-$ROOT/outputs/anyflip/to/tron2_sf}
G1=${G1_TO:-$ROOT/outputs/anyflip/to/g1}
T_L2W=${T_L2W:-$ROOT/outputs/anyflip/mimic/l2w}
T_L2=${T_L2:-$ROOT/outputs/anyflip/mimic/l2}
T_AS2W=${T_AS2W:-$ROOT/outputs/anyflip/mimic/as2w}
T_AS2=${T_AS2:-$ROOT/outputs/anyflip/mimic/as2}
T_BENI=${T_BENI:-$ROOT/outputs/anyflip/mimic/beni}
T_T2WF=${T_T2WF:-$ROOT/outputs/anyflip/mimic/tron2_wf}
T_T2SF=${T_T2SF:-$ROOT/outputs/anyflip/mimic/tron2_sf}
T_G1=${T_G1:-$ROOT/outputs/anyflip/mimic/g1}
ABL=${ABL_DIR:-$ROOT/outputs/anyflip/ablations/abl_to31_l2w}
NOWHEEL=${NOWHEEL_DIR:-$ROOT/outputs/anyflip/ablations/mimic_abl_nowheel/l2w}
PY="$ROOT/.venv/bin/python"
export MUJOCO_GL=egl EGL_LOG_LEVEL=fatal MESA_LOG_LEVEL=error OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$ROOT"
run() { nice -n 19 "$PY" "$HERE/$@"; }

if [[ "$WITH_EVAL" -eq 1 ]]; then
  echo "[make_all] --with-eval: running CPU robustness, AnyTask DR, and Pinocchio evaluators..."
  run eval_robustness.py --mimic-root "$(dirname "$T_L2W")" --out "$FIG/robustness_stats.json"
  if [[ -f "$ROOT/anytask/mimic/eval_dr.py" ]]; then
    nice -n 19 "$PY" -m anytask.mimic.eval_dr
  else
    echo "[make_all] skipping anytask.mimic.eval_dr (module not present)" >&2
  fi
  if [[ -f "$ROOT/anyto/bench/baseline_pinocchio.py" ]]; then
    nice -n 19 "$PY" "$ROOT/anyto/bench/baseline_pinocchio.py" all
  fi
fi

LIBS=(--lib l2w="$L2W" --lib l2="$L2" --lib as2w="$AS2W" --lib as2="$AS2" --lib beni="$BENI" --lib tron2_wf="$T2WF" --lib tron2_sf="$T2SF" --lib g1="$G1")
ARGS=(--l2w "$L2W" --l2 "$L2" --as2w "$AS2W" --as2 "$AS2" --beni "$BENI" --tron2_wf "$T2WF" --tron2_sf "$T2SF" --g1 "$G1")

run stats_to.py "${LIBS[@]}" --out-dir "$FIG" > /dev/null
if [[ -d "$ABL" ]]; then
  run stats_abl.py --abl-dir "$ABL" --wheel-full "$T_L2W" --wheel-abl "$NOWHEEL" --cfg anyflip/configs/l2w.json --out-dir "$FIG" > /dev/null
fi
run fig_filmstrips.py "${ARGS[@]}" --out "$FIG/anyflip_filmstrips.pdf"
RUNS=()
for pair in "l2w=$T_L2W" "l2=$T_L2" "as2w=$T_AS2W" "as2=$T_AS2" "beni=$T_BENI" "tron2_wf=$T_T2WF" "tron2_sf=$T_T2SF" "g1=$T_G1"; do
  d="${pair#*=}"
  [[ -f "$d/rollouts/index.json" ]] && RUNS+=(--run "$pair")
done
if [[ -d "$L2" ]]; then
  run fig_projection.py --to-dir "$L2" --cfg anyflip/configs/l2.json --out "$FIG/anyflip_projection.pdf"
fi
if [[ ${#RUNS[@]} -gt 0 && -f "$T_L2W/rollouts/index.json" ]]; then
  MIMIC_ROOT="$(dirname "$T_L2W")"
  GHOSTS=(--ghost l2w:Q2Q_back360)
  [[ -f "$T_T2WF/rollouts/stand_back360.npz" ]] && GHOSTS+=(--ghost tron2_wf:stand_back360)
  [[ -f "$MIMIC_ROOT/g1/rollouts/stand_back360.npz" ]] && GHOSTS+=(--ghost g1:stand_back360)
  run fig_tracker.py "${RUNS[@]}" "${GHOSTS[@]}" --out "$FIG/anyflip_tracker.pdf"
  run fig_overview.py "${ARGS[@]}" --run "$T_L2W" --out "$FIG/anyflip_overview.pdf"
else
  echo "tracker rollouts missing: skipped fig_tracker/fig_overview" >&2
fi
# Benchmark-derived macros, TO table and convergence figure (outputs/anyflip/benchmarks); runs last so the
# from-scratch benchmark numbers take precedence over the per-library stats above. CPU only.
run stats_bench.py
# Torque-speed (T-N) envelope figures and Stage-2 tracking baseline table. CPU only.
run fig_tn.py anyflip wallbounce
if [[ -d "$ROOT/outputs/baselines/pd" && -d "$ROOT/outputs/baselines/ppo" ]]; then
  run make_baseline_tracking.py
fi
# AnyTO section (outputs/anyto/bench, outputs/anyflip/benchmarks, outputs/anytask/tasks) and
# AnyTask section (outputs/anytask). CPU only.
run anyto_tables.py
run anyto_figs.py
run make_unified_fig.py
run make_tables_s2.py
run anytask_tables.py
run anytask_figs.py overview filmstrips physics phases sweep
