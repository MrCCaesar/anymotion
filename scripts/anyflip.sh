#!/usr/bin/env bash
# AnyFlip unified CLI: scripts/anyflip.sh to|verify|export|train|eval|rollouts|web|video ...
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PYTHON:-$ROOT/.venv/bin/python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$ROOT"
CMD=${1:?usage: scripts/anyflip.sh to|verify|export|train|eval|rollouts|web|video ...}; shift
cd "$ROOT"

if [ "$CMD" = to ]; then
  exec nice -n 19 "$PY" -m anyflip.to.run "$@"
elif [ "$CMD" = verify ]; then
  exec "$PY" -m anyflip.to.verify "$@"
fi

ROBOT="" MOTIONS="" OUT="" TO="" CLIPS=() EXTRA=()
while [ $# -gt 0 ]; do
  case $1 in
    --robot) ROBOT=$2; shift 2;;
    --motions) MOTIONS=$2; MOTIONS_SET=1; shift 2;;
    --out|--run) OUT=$2; shift 2;;
    --to) TO=$2; shift 2;;
    --clips) shift; while [ $# -gt 0 ] && [[ $1 != --* ]]; do CLIPS+=("$1"); shift; done;;
    *) EXTRA+=("$1"); shift;;
  esac
done
[ -n "$ROBOT" ] || [ "$CMD" = rollouts ] || [ "$CMD" = web ] || { echo "--robot NAME required"; exit 1; }
[ -n "$ROBOT$OUT" ] || { echo "--run DIR required"; exit 1; }
MOTIONS=$(realpath -m "${MOTIONS:-$ROOT/outputs/anyflip/motions/$ROBOT}")
OUT=$(realpath -m "${OUT:-$ROOT/outputs/anyflip/mimic/$ROBOT}")
P=$OUT/policy; [ -d "$P" ] || P=$OUT
run_py() { "$PY" "$@" 2>&1 | grep --line-buffered -v '^Module '; }

case $CMD in
  export) [ -n "$TO" ] || { echo "--to DIR required"; exit 1; }
    "$PY" -m anyflip.mimic.scripts.export_motions "$TO" --robot "$ROBOT" --out "$MOTIONS" ;;
  train)
    mkdir -p "$OUT"; date +%s > "$OUT/process_start.txt"
    run_py -u -m anyflip.mimic.rl.train --robot "$ROBOT" --motion_dir "$MOTIONS" --log_dir "$OUT" "${EXTRA[@]}" | tee "$OUT/stdout.log"
    read -r T CK < <("$PY" -c "import json; a=json.load(open('$OUT/args.json')); T,E=a.get('stopped_at') or a['iterations'],a['ckpt_every']; print(T, ','.join(str(i) for i in range(T-4*E,T+1,E) if i>0))")
    rm -rf "$OUT/policy"
    "$PY" -m anyflip.mimic.scripts.eval avg --run_dir "$OUT" --ckpts "$CK" --out_dir "$OUT/policy"
    s=$(( $(stat -c %Y "$OUT/ckpt_$(printf %06d "$T").pt") - $(cat "$OUT/process_start.txt") ))
    echo "training time: $((s / 60)) min $((s % 60)) s from process start" | tee "$OUT/time.txt" ;;
  eval)
    run_py -u -m anyflip.mimic.scripts.eval eval --run_dir "$P" --tag all "${EXTRA[@]}" | tee "$P/eval_all.log"
    "$PY" -m anyflip.mimic.scripts.eval summary "$P" --tag all | tee "$P/eval_all_summary.txt"
    run_py -m anyflip.mimic.scripts.eval rollouts "$OUT" | tee "$P/eval_strict.txt" ;;
  web) run_py -m anyflip.mimic.scripts.export_web "$OUT" "${EXTRA[@]}" ;;
  rollouts) M=(); [ -n "${MOTIONS_SET:-}" ] && M=(--motions "$MOTIONS"); run_py -m anyflip.mimic.scripts.eval rollouts "$OUT" "${M[@]}" "${EXTRA[@]}" ;;
  video)
    CK=$(ls "$P"/ckpt_*.pt | grep -v eval | tail -1); [ ${#CLIPS[@]} -gt 0 ] || { echo "--clips required"; exit 1; }
    mkdir -p "$OUT/video"
    run_py -m anyflip.mimic.scripts.eval record --ckpt "$CK" --clips "${CLIPS[@]}" --out "$OUT/video/traj.npz" --min_worlds 256
    for c in "${CLIPS[@]}"; do
      L=$("$PY" -c "import numpy as np; d=np.load('$OUT/video/traj.npz'); print(round(float(d['clip_len'][[str(x) for x in d['names']].index('$c')])/50+0.3,2))")
      MUJOCO_GL=egl "$PY" -m anyflip.mimic.scripts.render_video "$OUT/video/traj.npz" "$OUT/video/${c}.mp4" --robot "$ROBOT" --cols 1 --seconds "$L" --clip "$c" "${EXTRA[@]}" 2>&1 | tail -1
    done ;;
  *) echo "unknown command $CMD"; exit 1;;
esac
