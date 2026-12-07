"""Appendix figure: per-person mean reply length vs judge composite under default decoding,
one panel per family (Qwen3-8B, LFM3-1.7B, Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct),
points coloured by EMA ideation. Shows where the signal sits: content (Qwen3, LFM3) vs length
(instruct families). -> results/fig_length_vs_composite.{png,pdf}
"""
import json, os, collections
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
si = pd.read_csv("<ROOT>/screen_data/agent/participant_summary.csv"); si["ID"] = si["ID"].astype(str)
simap = dict(zip(si["ID"], si["si_mean"]))
PANELS = [("Qwen3-8B (hybrid)", "llmjudge_arena5_full.jsonl", ("f5r1", "f5r2")),
          ("LFM3-1.7B (base)", "llmjudge_lfm3_5p.jsonl", ("lfm3_5pA", "lfm3_5pB")),
          ("Qwen2.5-7B-Instruct", "llmjudge_arena5_q25i.jsonl", ("q5r1", "q5r2")),
          ("Llama-3.1-8B-Instruct", "llmjudge_arena5_llama.jsonl", ("l5r1", "l5r2"))]
def per_person(f, fams):
    Rr = collections.defaultdict(list); L = collections.defaultdict(list)
    for line in open(os.path.join(R, f), encoding="utf-8"):
        d = json.loads(line)
        if d.get("family") not in fams: continue
        r = d.get("rating")
        if not r: continue
        Rr[str(d["pid"])].append(np.mean([r[k] for k in ("si", "hope", "na", "abs")])); L[str(d["pid"])].append(len(d["text"]))
    pids = [p for p in Rr if p in simap and np.isfinite(simap[p])]
    return (np.array([np.mean(L[p]) for p in pids]), np.array([np.mean(Rr[p]) for p in pids]), np.array([simap[p] for p in pids]))
fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), dpi=200, sharey=False)
for ax, (title, f, fams) in zip(axes, PANELS):
    ln, comp, s = per_person(f, fams)
    sc = ax.scatter(ln, comp, c=s, cmap="viridis", s=18, alpha=.85, edgecolors="none")
    r_lc = pearsonr(ln, comp)[0]; r_cs = pearsonr(comp, s)[0]; r_ls = pearsonr(ln, s)[0]
    ax.set_title(title, fontsize=8)
    ax.text(.03, .95, f"r(len, comp) = {r_lc:.2f}\nr(comp, SI) = {r_cs:.2f}\nr(len, SI) = {r_ls:.2f}", transform=ax.transAxes, fontsize=6.5, va="top")
    ax.set_xlabel("mean reply length (chars)", fontsize=7); ax.tick_params(labelsize=6.5)
axes[0].set_ylabel("judge composite (per person)", fontsize=7)
cb = fig.colorbar(sc, ax=axes, fraction=.015, pad=.01); cb.set_label("EMA ideation (mean)", fontsize=7); cb.ax.tick_params(labelsize=6.5)
fig.suptitle("Default decoding, stable five-probe runs (two runs averaged), n = 64", fontsize=8, y=1.02)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(R, f"fig_length_vs_composite.{ext}"), bbox_inches="tight")
print("saved")
