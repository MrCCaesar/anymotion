#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
PY="${PY:-.venv/bin/python}"
cmd="${1:-list}"; shift || true
case "$cmd" in
  list|all|parkour|apparatus|multibody|sweep|mimic) exec "$PY" -m anytask "$cmd" "$@" ;;
  run) exec "$PY" -m anytask "$@" ;;
  *)   exec "$PY" -m anytask "$cmd" "$@" ;;
esac
