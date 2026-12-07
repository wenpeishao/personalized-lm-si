# -*- coding: utf-8 -*-
# Compute p-values for every correlation reported in the main text (co-author request:
# "for every correlation, there should be a p-value"). Each value is checked against the
# r already printed in the paper; mismatches are flagged rather than silently used.
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats

AR = "<RESULTS_DIR>"; AG = "<EMA_DIR>"
sys.stdout.reconfigure(encoding="utf-8")

src = open(os.path.join(AR, "dictionary_scoring.py"), encoding="utf-8").read()
ns = {}; exec(src[:src.find("# LOAD DATA")], ns)
score_dataset = ns["score_dataset"]; aggregate_per_person = ns["aggregate_per_person"]

ema = pd.read_csv(os.path.join(AR, "arena_analysis_expanded.csv"))
idc = [c for c in ema.columns if c.lower() in ("id", "pid")][0]
ema = ema[~ema["si_mean"].isna()].set_index(idc)
y_all = ema["si_mean"].values.astype(float)

out = {}
def report(label, r, p, n, expected):
    flag = "OK" if (expected is None or abs(r - expected) < .01) else f"MISMATCH(exp {expected})"
    ps = "<.001" if p < .001 else f"={p:.3f}".replace("0.", ".")
    print(f"{label:42s} r={r:+.3f} p{ps} n={n}  [{flag}]")
    out[label] = dict(r=round(float(r), 3), p=float(f"{p:.3g}"), n=int(n))

def corr(x, y, label, expected=None):
    m = ~(np.isnan(x) | np.isnan(y))
    r, p = stats.pearsonr(x[m], y[m]); report(label, r, p, m.sum(), expected)

print("=== ARENA (all-pairs) ===")
corr(ema["sim_risk_composite"].values.astype(float), y_all, "arena risk composite x SI", .433)
corr(ema["sim_absolutist_rate"].values.astype(float), y_all, "arena absolutist x SI", .607)
print("=== RAW SENT MESSAGES ===")
corr(ema["real_risk_composite"].values.astype(float), y_all, "raw-text risk composite x SI", .342)
corr(ema["real_absolutist_rate"].values.astype(float), y_all, "raw-text absolutist x SI", .113)

print("=== PROBES ===")
d = json.load(open(os.path.join(AG, "probe_results.json"), encoding="utf-8"))
def probe_comp(probes=None):
    sub = d if probes is None else {**d, "conversations": [c for c in d["conversations"] if c.get("probe") in probes]}
    per = aggregate_per_person(score_dataset(sub))
    return {p: float(per.loc[p, "risk_composite"]) for p in per.index}
comp5 = probe_comp(); neutral = probe_comp(["neutral_acquaintance"])
common = [p for p in ema.index if p in comp5]
yc = ema.loc[common, "si_mean"].values.astype(float)
corr(np.array([comp5[p] for p in common]), yc, "five-probe composite x SI", .576)
corr(np.array([neutral[p] for p in common]), yc, "neutral probe x SI", .551)

# LOOCV two-probe battery (neutral + therapist), 2-feature linear regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneOut
ther = probe_comp(["therapist"])
X = np.column_stack([[neutral[p] for p in common], [ther[p] for p in common]])
pred = np.zeros(len(yc))
for tr, te in LeaveOneOut().split(X):
    pred[te] = LinearRegression().fit(X[tr], yc[tr]).predict(X[te])
r, p = stats.pearsonr(pred, yc); report("LOOCV two-probe battery x SI", r, p, len(yc), .570)

print("=== SURFACE FEATURES / INCREMENTAL ===")
ps_df = pd.read_csv(os.path.join(AG, "participant_summary.csv"))
ps_df = ps_df[ps_df["ID"].isin(set(ema.index))]
for col, lab, exp in [("n_screenshots", "screen volume x SI", -.007), ("n_messages", "message count x SI", .19)]:
    s = ps_df.dropna(subset=[col, "si_mean"])
    r, p = stats.pearsonr(s[col], s["si_mean"]); report(lab, r, p, len(s), exp)
angcols = [c for c in ema.columns if "anger" in c.lower()]
print("   (anger columns found:", angcols, ")")
for c in angcols:
    corr(ema[c].values.astype(float), y_all, f"{c} x SI", None)

json.dump(out, open(os.path.join(AR, "paper_pvalues.json"), "w"), indent=1)
print("\nsaved -> agent_arena/paper_pvalues.json")
