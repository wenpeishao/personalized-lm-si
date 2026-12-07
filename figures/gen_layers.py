# Generates fig_layers.tex: LOOCV decoding of EMA SI by relative depth (data: layer_decoding.json)
import json, sys
src, out = sys.argv[1], sys.argv[2]
d = json.load(open(src))
models = [("Qwen3-8B", "Qwen3-8B", "mqwen3"),
          ("Llama-3.1-8B-Instruct", "Llama-3.1-8B-Inst.", "mllama"),
          ("Qwen2.5-7B-Instruct", "Qwen2.5-7B-Inst.", "mq25i"),
          ("Qwen2.5-7B (base)", "Qwen2.5-7B (base)", "mq25b")]
L = []; w = L.append
w(r"""\documentclass[border=1pt]{standalone}
\usepackage{figstyle}
\begin{document}
\figsmall
\begin{tikzpicture}
\begin{axis}[paperaxis,
  width=6.4cm, height=3.0cm,
  xmin=0, xmax=1.0, ymin=0, ymax=0.5,
  xtick={0,0.25,0.5,0.75,1}, xticklabels={0,.25,.50,.75,1},
  ytick={0,0.1,0.2,0.3,0.4,0.5}, yticklabels={0,.1,.2,.3,.4,.5},
  ymajorgrids,
  axis x line*=bottom, axis y line*=left,
  xlabel={Relative depth (layer / number of layers)},
  ylabel={LOOCV decoding of SI ($r$)},
  ylabel style={yshift=-3pt},
  clip=false,
]""")
best = []
for key, lab, col in models:
    rs = d["per_model"][key]["layer_rs"]; n = len(rs) - 1
    pts = " ".join("(%.4f,%.4f)" % (l / n, rs[l]) for l in range(1, n + 1))
    lw = "0.9pt"
    w(r"\addplot[%s, line width=%s, line join=round, mark=none] coordinates {%s};" % (col, lw, pts))
    b = max(range(1, n + 1), key=lambda l: rs[l])
    best.append((b / n, rs[b], col, lab, b, n))
for x, y, col, lab, b, n in best:
    w(r"\fill[%s, draw=white, line width=0.6pt] (axis cs:%.4f,%.4f) circle[radius=1.9pt];" % (col, x, y))
w(r"""\coordinate (lg) at (rel axis cs:0,1);
\end{axis}""")
# legend: 2 x 2 above the plot
items = [(lab, col) for _, lab, col in models]
w(r"\begin{scope}[shift={($(lg)+(0pt,12pt)$)}]")
for i, (lab, col) in enumerate(items):
    cx = (i % 2) * 88; cy = -(i // 2) * 9.5
    w(r"\draw[%s, line width=1.1pt] (%dpt,%.1fpt) -- (%dpt,%.1fpt);" % (col, cx, cy, cx + 10, cy))
    w(r"\node[anchor=west, inner sep=0pt, font=\figsmall, text=ink] at (%dpt,%.1fpt) {%s};" % (cx + 13, cy, lab))
w(r"\fill[ink2, draw=white, line width=0.6pt] (178pt,0pt) circle[radius=1.9pt];")
w(r"\node[anchor=west, inner sep=0pt, font=\figsmall, text=ink] at (182pt,0pt) {best layer};")
w(r"\end{scope}")
w(r"""\end{tikzpicture}
\end{document}""")
open(out, "w").write("\n".join(L) + "\n")
for x, y, col, lab, b, n in best: sys.stderr.write("%s best layer %d/%d r=%.3f\n" % (lab, b, n, y))
