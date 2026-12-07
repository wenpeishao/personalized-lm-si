#!/bin/bash
# Rebuild the paper's Figures 1-3 and the technical appendix's per-layer figure as vector PDFs
# (Type 1 fonts) into figures/build/. The appendix's other figures: build_appendix.sh.
# Needs pdflatex with the pgfplots and standalone packages (TeX Live or TinyTeX) and python3.
#
#   fig_paradigm.tex      Figure 1, the paradigm
#   fig_worked.tex        Figure 2, worked example of the expression readout
#   gen_dissociation.py   Figure 3, expression vs. representation per base model (values from Table 1)
#   gen_layers.py         decoding by layer, technical appendix D.2 (values from layer_decoding.json)
#
# Usage: ./build.sh                  all four figures
#        ./build.sh fig_layers       only the named ones
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/build"; mkdir -p "$OUT"
T="$(mktemp -d "${TMPDIR:-/tmp}/figbuild.XXXXXX")"
cp "$HERE"/figstyle.sty "$HERE"/icons.tex "$HERE"/fig_paradigm.tex "$HERE"/fig_worked.tex "$T"/
python3 "$HERE/gen_dissociation.py" "$T/fig_dissociation.tex"
python3 "$HERE/gen_layers.py" "$HERE/layer_decoding.json" "$T/fig_layers.tex"
FIGS=("$@"); [ ${#FIGS[@]} -eq 0 ] && FIGS=(fig_paradigm fig_worked fig_dissociation fig_layers)
for f in "${FIGS[@]}"; do
  if (cd "$T" && pdflatex -interaction=nonstopmode -halt-on-error "$f.tex" >/dev/null 2>&1); then
    cp "$T/$f.pdf" "$OUT/$f.pdf"; echo "built build/$f.pdf"
  else
    echo "FAILED $f -- log kept at $T/$f.log"; grep -A6 '^!' "$T/$f.log" || true; exit 1
  fi
done
rm -rf "$T"
