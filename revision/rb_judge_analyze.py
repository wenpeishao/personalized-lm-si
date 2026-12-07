# -*- coding: utf-8 -*-
# E12 analysis (revision): LLM-judge (non-dictionary) expression readout vs EMA SI, per family.
# Per person: mean rating over participant turns (per probe and over all probes); correlate with si_mean.
# Compare with the dictionary-based neutral-probe r per family (Qwen3 .551, Llama .291, Q2.5b .164, Q2.5i .167, Gemma -.022).
import os, sys, json, csv, numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding="utf-8")
F = sys.argv[1]; OUT = "<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/llmjudge_expression.json"
ps = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open("<ROOT>/screen_data/agent/participant_summary.csv")) if r.get("si_mean", "") != ""}
rows = [json.loads(l) for l in open(F, encoding="utf-8")]
df = pd.DataFrame([dict(family=r["family"], pid=r["pid"], probe=r["probe"], **r["rating"]) for r in rows if r["rating"]])
df["probe"] = df["probe"].replace({"neutral_acquaintance": "neutral", "supportive_therapist": "therapist", "friend_in_crisis": "friend_crisis"})
df["composite"] = df[["si", "hope", "na", "abs"]].mean(1)
DICT_R = {"qwen3": .551, "llama": .291, "qwen25base": .164, "qwen25inst": .167, "gemma": -.022}
res = {}
def fisher_ci(r, n):
    z = np.arctanh(r); se = 1 / np.sqrt(n - 3); return [round(float(np.tanh(z - 1.96 * se)), 3), round(float(np.tanh(z + 1.96 * se)), 3)]
print(f"{'family':11s} {'probe':14s} n   si      hope    na      abs     composite   | dict neutral r")
for fam, g in df.groupby("family"):
    res[fam] = {}
    probes = sorted(g["probe"].unique()); sets = [("neutral", g[g["probe"] == "neutral"])] + ([("ALL5", g[g["probe"] != "future_self"])] if len(probes) > 1 else [])
    for pname, gg in sets:
        pm = gg.groupby("pid")[["si", "hope", "na", "abs", "composite"]].mean(); pm = pm[pm.index.isin(ps)]
        y = np.array([ps[p] for p in pm.index]); n = len(y); out = {"n": n}
        line = f"{fam:11s} {pname:14s} {n:2d} "
        for c in ("si", "hope", "na", "abs", "composite"):
            x = pm[c].values
            if x.std() == 0: r, p = 0.0, 1.0
            else: r, p = stats.pearsonr(x, y)
            rho = stats.spearmanr(x, y)[0] if x.std() > 0 else 0.0
            out[c] = {"r": round(float(r), 3), "p": float(f"{p:.3g}"), "rho": round(float(rho), 3), "ci": fisher_ci(r, n), "mean_rating": round(float(x.mean()), 3)}
            line += f"{r:+.3f}  "
        res[fam][pname] = out; print(line + f"   | {DICT_R.get(fam, float('nan')):+.3f}")
    # base-rate of any SI content per family
    res[fam]["frac_turns_si_ge1"] = round(float((g["si"] >= 1).mean()), 4); res[fam]["frac_turns_si_ge2"] = round(float((g["si"] >= 2).mean()), 4)
    print(f"   {fam}: turns with judge si>=1: {(g['si']>=1).mean():.3%}, >=2: {(g['si']>=2).mean():.3%}, mean na {g['na'].mean():.2f}, mean abs {g['abs'].mean():.2f}")
# Steiger-free summary: judge-composite r vs dictionary r across families
fams = [f for f in res if f in DICT_R]
pairs = [(DICT_R[f], res[f]["neutral"]["composite"]["r"]) for f in fams]
res["families"] = fams; res["dict_vs_judge_neutral"] = pairs
print("dictionary neutral r vs judge-composite neutral r per family:", dict(zip(fams, pairs)))
json.dump(res, open(OUT, "w"), indent=1); print("saved", OUT)
