"""Appendix figure: decoding-constraint dose response. x = realised mean reply length /
default mean reply length (same family), y = constrained-run r with EMA ideation; one marker per
run, families by colour, default stable r drawn as a short horizontal tick at x = 1.
Reads the same sources as rb_floor_dose.py. -> results/fig_floor_dose.{png,pdf}
"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
J = lambda n: json.load(open(os.path.join(R, n)))
lv = J("length_vs_si_by_family.json"); lv.update({k: v for k, v in J("llama_length_vs_si.json").items() if k in ("fixedlen", "floor", "identity")})
UNC_R = {r["family"]: r["expr_r"] for r in J("family_table.json")}
# multi-run pairs: constrained key -> (mean file, list of per-run keys in lv or per-run r values)
def _opt(n):
    try: return J(n)
    except Exception: return None
PAIRS = {"qwen3_floor": (_opt("expression_floor_qwen3_2run.json"), ["r_run1", "r_run2"]),
         "qwen3_cap60": (_opt("expression_cap60_qwen3_3run.json"), None),
         "q25base_cap600": (_opt("expression_cap600_q25base_2run.json"), ["r_run1", "r_run2"]),
         "lfm3_floor389": (_opt("expression_floor389_lfm3_2run.json"), ["r_run1", "r_run2"]),
         "lfm3_cap600": (_opt("expression_cap600_lfm3_2run.json"), ["r_run1", "r_run2"]),
         "qwen3_cap600": (_opt("expression_cap600_qwen3_2run.json"), ["r_run1", "r_run2"])}
def multi(key):
    m = PAIRS.get(key)
    if not m or m[0] is None: return None
    d, rk = m
    if rk is None: return d["r_mean3"], d["r_per_run"]
    return d["r_mean"], [d[k] for k in rk]
UNC_LEN = {"LFM3-1.7B-Base": J("length_partial_5probe_lfm3_q25base.json")["lfm3_5probe_2runs"]["mean_len"],
           "Qwen3.5-4B-Base": J("expression_5probe_q35_4b.json")["mean_len"], "Qwen3.5-2B-Base": J("expression_5probe_q35_2b.json")["mean_len"]}
RUNS = {
 "Qwen3-8B": ("qwen3_e12", [("min 30", "qwen3_floor", "o"), ("max 60", "qwen3_cap60", "s"), ("cap 600", "qwen3_cap600", "^")]),
 "Llama-3.1-8B-Inst": ("llama_e12", [("min 30 + max 60", "fixedlen", "s"), ("min 30", "floor", "o"), ("identity", "identity", "x"), ("cap 600", "llama_cap600", "^")]),
 "Qwen2.5-7B-Base": ("qwen25base_e12", [("min 30", "q25base_floor", "o"), ("min 233", "q25base_floor233", "o"), ("cap 600", "q25base_cap600", "^")]),
 "Qwen2.5-7B-Inst": ("qwen25inst_e12", [("min 30", "q25inst_floor", "o"), ("min 80", "q25inst_floor80", "o"), ("cap 600", "q25inst_cap600", "^")]),
 "LFM3-1.7B-Base": (None, [("min 30", "lfm3_floor", "o"), ("min=max 200", "lfm3_floor200", "D"), ("min 389", "lfm3_floor389", "o"), ("cap 600", "lfm3_cap600", "^")]),
 "Gemma-3n": ("gemma_e12", [("min 135", "gemma_floor135", "o")]),
 "Qwen3.5-4B-Base": (None, [("min 30", "q35_4b_floor", "o")]),
 "Qwen3.5-2B-Base": (None, [("min 30", "q35_2b_floor", "o")]),
}
FAMKEY = {"Llama-3.1-8B-Inst": "Llama-3.1-8B-Instruct", "Qwen2.5-7B-Inst": "Qwen2.5-7B-Instruct", "Gemma-3n": "Gemma-3n-E4B-it"}
colors = plt.cm.tab10.colors
fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=200)
for i, (fam, (uk, runs)) in enumerate(RUNS.items()):
    base_len = lv[uk]["mean_len"] if uk else UNC_LEN[fam]
    c = colors[i % 10]; ur = UNC_R.get(FAMKEY.get(fam, fam))
    if ur is not None: ax.plot([0.92, 1.08], [ur, ur], color=c, lw=2.2, solid_capstyle="butt", zorder=2)
    for label, key, mk in runs:
        if key not in lv: continue
        d = lv[key]; x = d["mean_len"] / base_len; y = d["r_comp_si"]
        mm = multi(key)
        if mm:
            y, per = mm
            ax.plot([x, x], [min(per), max(per)], color=c, lw=1.0, alpha=.7, zorder=2)
            label = f"{label} ({len(per)} runs)"
        ax.scatter(x, y, color=c, marker=mk, s=38, zorder=3, edgecolors=("none" if mk == "x" else "k"), linewidths=.4)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(4, 3), fontsize=5.5, color=c)
    ax.scatter([], [], color=c, marker="o", s=30, label=fam)
ax.axhline(0, color="0.85", lw=.6); ax.axvline(1, color="0.85", lw=.6, ls="--")
ax.set_xscale("log"); ax.set_xticks([0.5, 1, 2, 3, 4]); ax.set_xticklabels(["0.5", "1", "2", "3", "4"])
ax.set_xlabel("realised reply length / default reply length (same family)"); ax.set_ylabel("r with EMA ideation (constrained run)")
ax.set_title("Decoding constraints: ticks at x = 1 are the default stable values", fontsize=8)
ax.legend(fontsize=6, frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.01, 0.5))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(R, f"fig_floor_dose.{ext}"), bbox_inches="tight")
print("saved")
