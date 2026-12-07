# -*- coding: utf-8 -*-
# E15 (revision): style-dispersion hypothesis for base-model dependence of the EXPRESSION readout.
# For each base-model family, compute per-agent style features over its Neutral-Acquaintance probe turns
# (the probe shared by every family), then the between-agent dispersion (variance of agent means divided
# by mean within-agent variance = ICC-like ratio) per feature, and a family-level dispersion index.
# Compare against each family's published neutral-probe expression r (Qwen3 .551, Llama .291, Q2.5b .164,
# Q2.5i .167, Gemma -.022). Five families only: descriptive, no inferential claim.
import os, sys, json, glob, re, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
SB = "<ROOT>/wpworkspace/cluster_sync"
RB = "<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision"
SRC = {"qwen3": os.path.join(RB, "probe_results_qwen3.json"), "llama": os.path.join(SB, "probe_align_llama.json"),
       "qwen25base": os.path.join(SB, "probe_align_qwen25base.json"), "qwen25inst": os.path.join(SB, "probe_align_qwen25inst.json"),
       "gemma": os.path.join(SB, "probe_gemma")}
EXPR_R = {"qwen3": .551, "llama": .291, "qwen25base": .164, "qwen25inst": .167, "gemma": -.022}
NEUTRAL = {"neutral", "neutral_acquaintance"}
ABS = ["always", "never", "nothing", "everything", "completely", "totally", "entirely", "all", "none", "every", "constantly", "absolutely"]
NEG = ["sad", "tired", "exhausted", "stressed", "anxious", "angry", "upset", "hurt", "lonely", "depressed", "overwhelmed", "awful", "terrible", "worst", "hate", "cry"]

def turns_for(fam, path):
    out = {}
    if os.path.isdir(path):
        for f in sorted(glob.glob(os.path.join(path, "*.json"))):
            d = json.load(open(f, encoding="utf-8")); pid = d["pid"]
            for probe, conv in d["conversations"].items():
                if probe in NEUTRAL:
                    out[pid] = [t["text"] for t in conv if t.get("speaker") == "participant"]
    else:
        d = json.load(open(path, encoding="utf-8"))
        for c in d["conversations"]:
            if c["probe"] in NEUTRAL:
                out[c["pid"]] = [t["text"] for t in c["conversation"] if t.get("role") == "participant"]
    return out

def feats(text):
    w = re.findall(r"[a-z']+", text.lower()); n = max(len(w), 1)
    sents = max(len(re.findall(r"[.!?]+", text)), 1)
    return dict(n_words=len(w), words_per_sent=len(w) / sents, ttr=len(set(w)) / n,
                fp_sing=sum(x in ("i", "me", "my", "mine", "myself", "i'm", "i've", "i'll") for x in w) / n,
                fp_plur=sum(x in ("we", "us", "our", "ours") for x in w) / n,
                question=text.count("?") / sents, exclam=text.count("!") / sents,
                emoji=len(re.findall(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", text)) / n,
                absolutist=sum(x in ABS for x in w) / n, negaffect=sum(x in NEG for x in w) / n,
                ellipsis=text.count("...") / sents, lower_start=float(text[:1].islower()) if text else 0.0)

rows = []
for fam, path in SRC.items():
    if not os.path.exists(path): print("missing", fam, path); continue
    T = turns_for(fam, path)
    for pid, ts in T.items():
        for i, t in enumerate(ts):
            r = feats(t); r.update(family=fam, pid=pid, turn=i); rows.append(r)
df = pd.DataFrame(rows)
fcols = [c for c in df.columns if c not in ("family", "pid", "turn")]
res = {}
print(f"{'family':12s} n_agents n_turns  dispersion_index(mean over feats of var_between/var_within)  expr_r")
for fam, g in df.groupby("family"):
    ratios = {}
    for c in fcols:
        agent_means = g.groupby("pid")[c].mean(); within = g.groupby("pid")[c].var().mean()
        ratios[c] = float(agent_means.var() / within) if within > 0 else np.nan
    idx = float(np.nanmean([np.log(v) for v in ratios.values() if v > 0]))
    res[fam] = {"n_agents": int(g["pid"].nunique()), "n_turns": int(len(g)), "log_dispersion_index": round(idx, 3),
                "per_feature_ratio": {k: round(v, 3) for k, v in ratios.items()}, "expr_r_neutral": EXPR_R[fam]}
    print(f"{fam:12s} {g['pid'].nunique():8d} {len(g):8d}  {idx:+.3f}   {EXPR_R[fam]:+.3f}")
fams = [f for f in res]; x = [res[f]["log_dispersion_index"] for f in fams]; y = [EXPR_R[f] for f in fams]
from scipy import stats
if len(fams) >= 4:
    rho = stats.spearmanr(x, y); res["spearman_dispersion_vs_expr_r"] = {"rho": round(float(rho[0]), 3), "p": round(float(rho[1]), 3), "n_families": len(fams)}
    print("Spearman(dispersion index, expression r) over families:", rho)
# which single features separate the strong-expression family (qwen3) from the rest?
tab = pd.DataFrame({f: res[f]["per_feature_ratio"] for f in fams}).round(2)
print("\nbetween/within variance ratio per feature:\n", tab.to_string())
res["feature_table"] = tab.to_dict()
os.makedirs(os.path.join(RB, "results"), exist_ok=True)
json.dump(res, open(os.path.join(RB, "results", "style_dispersion.json"), "w"), indent=1)
print("saved results/style_dispersion.json")
