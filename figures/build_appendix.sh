#!/bin/bash
# Rebuild the technical appendix's figures as vector PDFs (Type 1 fonts) into figures/build/.
# Sources are in appendix/: the data figures have one stdlib-only generator each (gen_*.py) on a
# shared forest-plot layout (forest.py); the two conversation figures are plain TikZ. All are styled
# by appendix/appfigstyle.sty, which loads the main figures' figstyle.sty and adds appendix type
# sizes. The appendix's per-layer figure is built by build.sh (fig_layers).
# Needs pdflatex with the pgfplots and standalone packages (TeX Live or TinyTeX) and python3.
#
#   gen_probes.py             per-probe correlations, both probe sets (Appendix B.4)
#   gen_temporal.py           temporal split validation (Appendix B.5)
#   gen_ablation.py           prompt ablation (Appendix B.5)
#   figA_probe_examples.tex   opening exchange with each probe persona (Appendix A.5)
#   figA_excerpts.tex         suicide-mention excerpts from the all-pairs arena (Appendix B.2)
#
# Usage: ./build_appendix.sh                  all five figures
#        ./build_appendix.sh figA_temporal    only the named ones
#        SHOW_VALUES=1 ./build_appendix.sh    also print every plotted r with its n and 95% CI
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/appendix"
OUT="$HERE/build"; mkdir -p "$OUT"
export PYTHONDONTWRITEBYTECODE=1
T="$(mktemp -d "${TMPDIR:-/tmp}/figAbuild.XXXXXX")"
cp "$HERE"/figstyle.sty "$HERE"/icons.tex "$SRC"/appfigstyle.sty "$SRC"/forest.py "$SRC"/gen_*.py "$SRC"/figA_*.tex "$T"/
FIGS=("$@"); [ ${#FIGS[@]} -eq 0 ] && FIGS=(figA_probes figA_temporal figA_ablation figA_probe_examples figA_excerpts)
for f in "${FIGS[@]}"; do
  g="$T/gen_${f#figA_}.py"
  if [ -f "$g" ]; then              # data figure: generate the TikZ source first
    python3 "$g" "$T/$f.tex" 2>"$T/$f.values.txt"
    [ -n "$SHOW_VALUES" ] && { echo "== $f"; cat "$T/$f.values.txt"; }
  elif [ ! -f "$T/$f.tex" ]; then
    echo "unknown figure $f (no ${g##*/} or $f.tex in appendix/)"; exit 1
  fi
  if (cd "$T" && pdflatex -interaction=nonstopmode -halt-on-error "$f.tex" >/dev/null 2>&1); then
    cp "$T/$f.pdf" "$OUT/$f.pdf"; echo "built build/$f.pdf"
  else
    echo "FAILED $f -- log kept at $T/$f.log"; grep -A6 '^!' "$T/$f.log" || true; exit 1
  fi
done
rm -rf "$T"
