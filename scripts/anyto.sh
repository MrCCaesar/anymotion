#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
PY="${PY:-.venv/bin/python}"
cmd="${1:-help}"; shift || true
case "$cmd" in
  bench)    exec "$PY" -m anyto.bench.run "$@" ;;
  examples|demo)
    "$PY" -m anyto.examples.minimal_pendulum
    "$PY" -m anyto.examples.minimal_hopper
    "$PY" -m anyto.examples.minimal_coupled_toss
    ;;
  test)     exec "$PY" -m unittest discover -v tests -p "test_invariants.py" ;;
  *)        echo "Usage: scripts/anyto.sh [bench|examples|demo|test]"; exit 1 ;;
esac
