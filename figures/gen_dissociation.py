# Generates fig_dissociation.tex (pgfplots, compiled externally). Values = the paper's Table 1.
import math, sys
out = sys.argv[1]
N = 64
def fisher(r, n=N):
    z = math.atanh(r); se = 1/math.sqrt(n-3)
    return math.tanh(z-1.959964*se), math.tanh(z+1.959964*se)
# (label, expression r [multi-run mean], representation r [best-layer LOOCV])
rows = [("Qwen3-8B", 0.601, 0.387),
        ("Qwen2.5-7B (base)", 0.397, 0.271),
        ("Qwen2.5-7B-Inst.", 0.239, 0.436),
        ("Llama-3.1-8B-Inst.", 0.089, 0.346),
        ("Gemma-3n-E4B-it", -0.103, 0.493)]
dy = 0.17
n = len(rows)
L = []
w = L.append
w(r"""\documentclass[border=1pt]{standalone}
\usepackage{figstyle}
\begin{document}
\figsmall
\begin{tikzpicture}
\begin{axis}[paperaxis,
  width=5.55cm, height=3.25cm,
  xmin=-0.42, xmax=0.80, ymin=0.45, ymax=%d.95,
  xtick={-0.4,-0.2,0,0.2,0.4,0.6,0.8},
  xticklabels={$-$.4,$-$.2,0,.2,.4,.6,.8},
  ytick={%s},
  yticklabels={%s},
  y tick label style={font=\figsmall, color=ink},
  ytick style={draw=none},
  axis x line*=bottom, axis y line*=left, y axis line style={draw=none},
  xlabel={Correlation with EMA suicidal ideation ($r$)},
  clip=false,
]""" % (n, ",".join(str(i) for i in range(1, n+1)), ",".join(lab for lab, _, _ in reversed(rows))))
rep = [r for _, _, r in rows]
w(r"\fill[repr, opacity=0.08] (axis cs:%.3f,0.45) rectangle (axis cs:%.3f,%d.95);" % (min(rep), max(rep), n))
w(r"\draw[ink3, line width=0.5pt] (axis cs:0,0.45) -- (axis cs:0,%d.95);" % n)
for i, (lab, e, r) in enumerate(rows):
    y = n - i
    elo, ehi = fisher(e); rlo, rhi = fisher(r)
    w(r"\draw[expr, line width=0.8pt] (axis cs:%.4f,%.3f) -- (axis cs:%.4f,%.3f);" % (elo, y+dy, ehi, y+dy))
    w(r"\draw[repr, line width=0.8pt] (axis cs:%.4f,%.3f) -- (axis cs:%.4f,%.3f);" % (rlo, y-dy, rhi, y-dy))
    if elo > 0:
        w(r"\fill[expr, draw=white, line width=0.5pt] (axis cs:%.4f,%.3f) circle[radius=2.1pt];" % (e, y+dy))
    else:
        w(r"\filldraw[fill=white, draw=expr, line width=0.9pt] (axis cs:%.4f,%.3f) circle[radius=1.8pt];" % (e, y+dy))
    w(r"\fill[repr, draw=white, line width=0.5pt] (axis cs:%.4f,%.3f) +(-2.6pt,0pt) -- +(0pt,2.6pt) -- +(2.6pt,0pt) -- +(0pt,-2.6pt) -- cycle;" % (r, y-dy))
    sys.stderr.write("%-20s E %.3f [%.3f, %.3f]  R %.3f [%.3f, %.3f]\n" % (lab, e, elo, ehi, r, rlo, rhi))
w(r"""\coordinate (lg) at (rel axis cs:0,1);
\node[anchor=north, inner sep=1.5pt, font=\figtiny, text=repr] at (axis cs:%.3f,%d.93) {range .27--.49};
\end{axis}
\path (current bounding box.west |- lg) ++(0pt,13pt) coordinate (l1);
\fill[expr] ($(l1)+(2.2pt,0pt)$) circle[radius=2.1pt];
\node[anchor=west, inner sep=0pt, font=\figsmall, text=ink] at ($(l1)+(6.5pt,0pt)$) {\textbf{Expression}: what the agent says};
\fill[repr] ($(l1)+(2.2pt,-9.5pt)$) +(-2.6pt,0pt) -- +(0pt,2.6pt) -- +(2.6pt,0pt) -- +(0pt,-2.6pt) -- cycle;
\node[anchor=west, inner sep=0pt, font=\figsmall, text=ink] at ($(l1)+(6.5pt,-9.5pt)$) {\textbf{Representation}: what it encodes};
\filldraw[fill=white, draw=ink2, line width=0.8pt] ($(l1)+(152pt,0pt)$) circle[radius=1.8pt];
\node[anchor=west, inner sep=0pt, font=\figtiny, text=ink2, align=left] at ($(l1)+(156.5pt,0pt)$) {open marker: CI includes 0};
\end{tikzpicture}
\end{document}""" % ((min(rep)+max(rep))/2, n))
open(out, "w").write("\n".join(L) + "\n")
