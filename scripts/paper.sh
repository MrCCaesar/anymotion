#!/usr/bin/env bash
# Compile the unified AnyMotion paper: scripts/paper.sh [all|anymotion] -> paper/build/main.pdf
# (Figures, tables and macros are regenerated separately by paper/figures/scripts/make_all.sh.)
set -euo pipefail
cd "$(dirname "$0")/.."
build() {
  local dir="paper"
  [ -f "$dir/main.tex" ] || { echo "missing $dir/main.tex" >&2; exit 1; }
  mkdir -p "$dir/build"
  if command -v latexmk >/dev/null 2>&1; then
    (cd "$dir" && latexmk -pdf -interaction=nonstopmode -outdir=build main.tex)
  elif command -v pdflatex >/dev/null 2>&1; then
    (cd "$dir" && pdflatex -interaction=nonstopmode -output-directory=build main.tex && \
      BIBINPUTS=".:$PWD:" bibtex build/main && \
      pdflatex -interaction=nonstopmode -output-directory=build main.tex && \
      pdflatex -interaction=nonstopmode -output-directory=build main.tex)
  elif command -v tectonic >/dev/null 2>&1; then
    (cd "$dir" && tectonic -X compile main.tex --outdir build)
  else
    echo "Neither latexmk, pdflatex, nor tectonic found" >&2; exit 1
  fi
  echo "-> $dir/build/main.pdf"
}
case "${1:-all}" in
  all|anymotion) build ;;
  *) echo "usage: $0 [all|anymotion]" >&2; exit 2 ;;
esac
