"""Section 6 figure: representation readout r vs stable expression r per family.
Base checkpoints filled markers, instruct open markers, post-trained hybrid a star.
Error bars on expression = range of the per-run 5-probe values where >= 2 runs exist.
Reads family_table.json (values) and the per-family expression files (per-run values).
-> results/fig_family_expression_vs_representation.{png,pdf}
"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
J = lambda n: json.load(open(os.path.join(R, n)))
fam = J("family_table.json")
def runs(name):
    try:
        if name == "LFM3-1.7B-Base": d = J("expression_5probe_lfm3.json"); return [d["r_A"], d["r_B"]]
        if name == "Qwen2.5-7B-Base": d = J("expression_5probe_q25base.json"); return [d["r_A"], d["r_B"]]
        if name == "Qwen3.5-4B-Base": d = J("expression_5probe_q35_4b.json"); return [d["r_A"], d["r_B"]]
        if name == "Qwen3.5-2B-Base": d = J("expression_5probe_q35_2b.json"); return [d["r_A"], d["r_B"]]
        if name == "Qwen2.5-7B-Instruct": return list(J("expression_5probe_q25i_replicates.json")["r_5probe_per_run"].values())
        if name == "Llama-3.1-8B-Instruct": return list(J("expression_5probe_llama_replicates.json")["r_5probe_per_run"].values())
        if name == "Gemma-3n-E4B-it":
            if os.path.exists(os.path.join(R, "expression_5probe_gemma.json")):
                d = J("expression_5probe_gemma.json"); return [d["r_A"], d["r_B"]]
    except Exception:
        pass
    return None
fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=200)
for r in fam:
    if r["expr_r"] is None: continue
    x, y = r["repr_r"], r["expr_r"]; name = r["family"]; kind = r["checkpoint"]
    rr = runs(name)
    if rr and len(rr) >= 2:
        ax.errorbar(x, y, yerr=[[max(0, y - min(rr))], [max(0, max(rr) - y)]], fmt="none", ecolor="0.6", elinewidth=0.8, capsize=2, zorder=1)
    if kind == "base":
        ax.scatter(x, y, s=46, marker="o", color="#1f5fa8", zorder=3, label="base checkpoint")
    elif kind == "instruct":
        ax.scatter(x, y, s=46, marker="o", facecolors="none", edgecolors="#c0392b", linewidths=1.3, zorder=3, label="instruction-tuned checkpoint")
    else:
        ax.scatter(x, y, s=90, marker="*", color="#2a8f4e", zorder=3, label="post-trained hybrid")
    short = name.replace("-Instruct", "-Inst").replace("-E4B-it", "").replace("-Base", "")
    OFF = {"Qwen2.5-7B-Base": (-62, -12), "LFM3-1.7B-Base": (5, 6), "Qwen3.5-2B-Base": (-52, -12), "Qwen2.5-14B-Instruct": (5, 5), "Gemma-3n-E4B-it": (-48, 6)}
    ax.annotate(short, (x, y), textcoords="offset points", xytext=OFF.get(name, (5, 4)), fontsize=7)
ax.axhline(0, color="0.8", lw=0.6); ax.plot([0, 0.7], [0, 0.7], color="0.85", lw=0.6, ls="--")
ax.set_xlim(0.2, 0.55); ax.set_ylim(-0.3, 0.75)
ax.set_xlabel("representation readout r (activations, LOOCV)"); ax.set_ylabel("expression readout r (stable 5-probe estimator)")
h, l = ax.get_legend_handles_labels(); seen = {}
for hh, ll in zip(h, l): seen.setdefault(ll, hh)
ax.legend(seen.values(), seen.keys(), fontsize=7, loc="upper left", frameon=False)
ax.set_title("Who expresses it: base vs instruction-tuned checkpoints (n = 64)", fontsize=8)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(R, f"fig_family_expression_vs_representation.{ext}"), bbox_inches="tight")
print("saved")
