#!/usr/bin/env bash
# Unified trilogy portal: scripts/web.sh [all|promo|build|serve [port]]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-.venv/bin/python}
SITE_OUT=${SITE_OUT:-outputs/web/site}
PROMO_OUT=${PROMO_OUT:-outputs/web/promo}
TO_ROOT=${TO_ROOT:-outputs/anyflip/to}
MIMIC_ROOT=${MIMIC_ROOT:-outputs/anyflip/mimic}
ANYTASK_ROOT=${ANYTASK_ROOT:-outputs/anytask/tasks}
ANYTO_BENCH=${ANYTO_BENCH:-outputs/anyto/bench/anyto_bench.json}
ONNX=${ONNX:-int8}
MESH_FACES=${MESH_FACES:-0}
ROBOTS="l2w l2 as2w as2 beni tron2_wf tron2_sf g1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=${MUJOCO_GL:-egl}

to_dir() { local up=$(echo "$1" | tr a-z A-Z)_TO d; d=${!up:-$TO_ROOT/$1}; compgen -G "$d/*/packet.npz" >/dev/null && echo "$d" || true; }
tracker_dir() { local up=$(echo "$1" | tr a-z A-Z)_TRACKER; echo "${!up:-$MIMIC_ROOT/$1}"; }

promo() {
  local args=() d t
  for r in $ROBOTS; do
    d=$(to_dir "$r"); [ -n "$d" ] && args+=(--to "$r=$d")
    t=$(tracker_dir "$r"); [ -d "$t/rollouts" ] && args+=(--tracker "$r=$t")
  done
  nice -n 19 "$PY" web/render.py --mode all --parts film,chorus,gallery "${args[@]}" --to-root "$TO_ROOT" --anytask-root "$ANYTASK_ROOT" --flagged "$TO_ROOT/flagged.json" --out "$PROMO_OUT"
}

build() {
  local args=() d t
  for r in $ROBOTS; do
    d=$(to_dir "$r"); [ -n "$d" ] || { echo "skip $r: no TO packets" >&2; continue; }
    args+=(--robot "$r=$d")
    t=$(tracker_dir "$r"); [ -f "$t/web/policy_spec.json" ] && args+=(--tracker "$r=$t")
  done
  nice -n 19 "$PY" web/build.py "${args[@]}" --flagged "$TO_ROOT/flagged.json" --promo "$PROMO_OUT" --extensions "$ANYTASK_ROOT" --anyto-bench "$ANYTO_BENCH" --onnx "$ONNX" --mesh-faces "$MESH_FACES" --out "$SITE_OUT"
}

case "${1:-all}" in
  all) promo; build ;;
  promo) promo ;;
  build) build ;;
  serve) exec "$PY" web/serve.py --port "${2:-8782}" --directory "$SITE_OUT" ;;
  *) echo "usage: $0 all|promo|build|serve [port]" >&2; exit 2 ;;
esac
