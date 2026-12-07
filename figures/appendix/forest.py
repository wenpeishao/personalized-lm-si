"""Shared layout for the appendix dot-and-whisker figures (stdlib only).

Each generator (gen_*.py) lists its rows and calls render(); the output is a standalone
pgfplots document that loads appfigstyle.sty, which loads the main figures' figstyle.sty.
Layout is in points: one y unit of the axis = 1pt, so every gap below is a real distance.
Markers follow the main figures: filled = 95% CI excludes 0, open = CI includes 0.
"""
import math

Z975 = 1.959964


def fisher_ci(r, n):
    """Fisher-z 95% CI for a Pearson r with sample size n."""
    z, se = math.atanh(r), 1.0 / math.sqrt(n - 3)
    return math.tanh(z - Z975 * se), math.tanh(z + Z975 * se)


def apa(r, nd=3):
    """.551, $-$.103: no leading zero, true minus sign."""
    s = f"{abs(r):.{nd}f}"
    if s.startswith("0"):
        s = s[1:]
    return ("$-$" if r < 0 else "") + s


# geometry (pt); identical in all three figures so that they share one r scale
XMIN, XMAX = -0.2, 0.8
AXIS_W = 236.0          # plot width: 236pt per 1.0 of r
LABEL_W = 110.0         # label column, from the figure's left edge to x = XMIN
NUM_GAP, NUM_W = 10.0, 26.0  # value column: gap after x = XMAX, then right-aligned values
HEAD_H = 14.0           # group-header line
ROW_H = 12.5            # row with one estimate
SUB_H = 9.5             # pitch between estimates within a row
SUB_PAD = 7.0           # extra height of a row with several estimates
BOTTOM_PAD = 5.0        # last row to x-axis line
TOP_PAD = 3.0           # first line to top of the plot area
COLHEAD_H = 10.0        # line for the "r" column header when the first line is not a group header
LEGEND_GAP = 10.0       # top of the plot area to the legend's centre line


def _x(pt_from_left):
    """Axis-x coordinate of a point given in pt from the plot's left edge (x = XMIN)."""
    return XMIN + pt_from_left * (XMAX - XMIN) / AXIS_W


def render(lines, series, legend, xlabel, note=None, colhead=r"$r$"):
    """lines: ("header", text) | ("gap", pt) | ("row", label, ests, opts)
         ests: list of (series_key, r, n, mark) -- mark is appended to the printed value
         opts: {"bold": bool, "indent": pt}
       series: key -> {"color": xcolor name}
       legend: list of (kind, color, text), kind in {"dot", "open"}
    """
    # ---- vertical layout, top to bottom
    heights = []
    for ln in lines:
        if ln[0] == "header":
            heights.append(HEAD_H)
        elif ln[0] == "gap":
            heights.append(ln[1])
        else:
            k = len(ln[2])
            heights.append(ROW_H if k == 1 else k * SUB_H + SUB_PAD)
    data_h = sum(heights)
    top = BOTTOM_PAD + data_h
    head_first = lines[0][0] == "header"
    plot_h = top + TOP_PAD + (0.0 if head_first else COLHEAD_H)
    x_lab = _x(-LABEL_W)
    x_num = _x(AXIS_W + NUM_GAP + NUM_W)

    out = []
    w = out.append
    w(r"""\documentclass[border=1pt]{standalone}
\usepackage{appfigstyle}
\begin{document}
\afigsmall
\begin{tikzpicture}
\begin{axis}[appaxis,
  width=%.1fpt, height=%.1fpt,
  xmin=%g, xmax=%g, ymin=0, ymax=%.2f,
  xtick={-0.2,0,0.2,0.4,0.6,0.8}, xticklabels={$-$.2,0,.2,.4,.6,.8},
  ytick=\empty,
  axis x line*=bottom, axis y line*=left, y axis line style={draw=none},
  xlabel={%s},
  clip=false,
]""" % (AXIS_W, plot_h, XMIN, XMAX, plot_h, xlabel))
    w(r"\draw[ink3, line width=0.5pt] (axis cs:0,0) -- (axis cs:0,%.2f);" % top)

    y_top = top
    log = []
    for ln, h in zip(lines, heights):
        kind = ln[0]
        if kind == "header":
            w(r"\node[anchor=mid west, inner sep=0pt, font=\afignormal\bfseries, text=ink] at (axis cs:%.4f,%.2f) {%s};"
              % (x_lab, y_top - h / 2, ln[1]))
        elif kind == "row":
            label, ests, opts = ln[1], ln[2], (ln[3] if len(ln) > 3 else {})
            bold = opts.get("bold", False)
            yc = y_top - h / 2
            font = r"\afignormal\bfseries" if bold else r"\afignormal"
            w(r"\node[anchor=mid west, inner sep=0pt, font=%s, text=ink, xshift=%.1fpt] at (axis cs:%.4f,%.2f) {%s};"
              % (font, opts.get("indent", 0.0), x_lab, yc, label))
            k = len(ests)
            for i, (key, r, n, mark) in enumerate(ests):
                y = yc + (k - 1) / 2 * SUB_H - i * SUB_H
                col = series[key]["color"]
                lo, hi = fisher_ci(r, n)
                lw = "1.1pt" if bold else "0.9pt"
                w(r"\estci[%s]{%s}{%.4f}{%.4f}{%.2f}" % (lw, col, lo, hi, y))
                if lo > 0 or hi < 0:
                    w(r"\estdot[%s]{%s}{%.4f}{%.2f}" % ("2.7pt" if bold else "2.4pt", col, r, y))
                else:
                    w(r"\estopen{%s}{%.4f}{%.2f}" % (col, r, y))
                vfont = r"\afigsmall\bfseries" if bold else r"\afigsmall"
                w(r"\node[anchor=mid east, inner sep=0pt, font=%s, text=ink2] at (axis cs:%.4f,%.2f) {%s%s};"
                  % (vfont, x_num, y, apa(r), mark))
                log.append("%-30s %-10s r=%s n=%d CI [%.3f, %.3f]%s"
                           % (label.replace("\\", ""), key, apa(r).replace("$-$", "-"), n, lo, hi,
                              "" if (lo > 0 or hi < 0) else "  (CI includes 0)"))
        y_top -= h

    # column header: on the first group-header line, else on its own line above the first row
    y_col = (top - HEAD_H / 2) if head_first else (top + TOP_PAD + COLHEAD_H / 2)
    w(r"\node[anchor=mid east, inner sep=0pt, font=\afigsmall, text=ink2] at (axis cs:%.4f,%.2f) {%s};"
      % (x_num, y_col, colhead))
    # room for a footnote mark \rlap'ed after a value; reserved in every figure so that
    # all appendix figures have the same width and the same plot position
    w(r"\path (axis cs:%.4f,%.2f) ++(6pt,0pt);" % (x_num, y_col))
    w(r"\coordinate (leg) at (axis cs:%.4f,%.2f);" % (x_lab, plot_h + LEGEND_GAP))
    if note:
        w(r"\coordinate (note) at (axis cs:%.4f,0);" % x_num)
    w(r"\end{axis}")

    # legend: marker + label chain, left-aligned with the label column
    prev = None
    for i, (mk, col, text) in enumerate(legend):
        start = r"(leg)" if prev is None else r"($(%s.mid east)+(11pt,0pt)$)" % prev
        w(r"\path %s coordinate (lm%d);" % (start, i))
        if mk == "dot":
            w(r"\fill[%s, draw=white, line width=0.6pt] ($(lm%d)+(2.6pt,0pt)$) circle[radius=2.4pt];" % (col, i))
        else:
            w(r"\filldraw[fill=white, draw=%s, line width=1pt] ($(lm%d)+(2.6pt,0pt)$) circle[radius=2.1pt];" % (col, i))
        w(r"\node[anchor=mid west, inner sep=0pt, font=\afigsmall, text=ink] (lt%d) at ($(lm%d)+(7.5pt,0pt)$) {%s};"
          % (i, i, text))
        prev = "lt%d" % i
    if note:
        w(r"\node[anchor=north east, inner sep=0pt, font=\afignote, text=ink2, yshift=-14pt] at (note) {%s};" % note)
    w(r"""\end{tikzpicture}
\end{document}""")
    return "\n".join(out) + "\n", log
