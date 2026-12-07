# -*- coding: utf-8 -*-
# E9 (revision): prospective representation decode. Adapters trained on the FIRST half of each
# person's messages (median message timestamp) -> activations -> decode the SECOND-half EMA SI mean
# (EMA split at the person's median EMA time). Also: first->first (same-period), second->first (reverse),
# first->full. LOOCV, best layer with selection-corrected permutation. Within-person change: LOOCV
# predictions from first- and second-half adapters (same decoder, trained on first-half acts vs full SI)
# compared with the EMA change.
import os, sys, csv, json, numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
sys.stdout.reconfigure(encoding="utf-8")
F1 = sys.argv[1]; F2 = sys.argv[2]
EMA = "<ROOT>/screen_data/agent/agent_arena/combined_feb2725_with_sm_app_emotions_and_leia.csv"
OUT = "<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/temporal_prospective_qwen3.json"
NPERM = int(sys.argv[3]) if len(sys.argv) > 3 else 300
e = pd.read_csv(EMA, usecols=["ID", "time", "si1", "si2", "si3", "si4"], low_memory=False)
e = e.dropna(subset=["time"]).drop_duplicates(["ID", "time"]).copy()
e["t"] = pd.to_datetime(e["time"], errors="coerce"); e = e.dropna(subset=["t"])
for c in ("si1", "si2", "si3", "si4"): e[c] = pd.to_numeric(e[c], errors="coerce")
e = e.dropna(subset=["si1", "si2", "si3", "si4"]); e["si"] = e[["si1", "si2", "si3", "si4"]].sum(1) - 4
ps = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open("<ROOT>/screen_data/agent/participant_summary.csv")) if r.get("si_mean", "") != ""}
half = {}
for pid, g in e.groupby("ID"):
    g = g.sort_values("t"); k = len(g) // 2
    if k < 3: continue
    half[pid] = (g["si"].iloc[:k].mean(), g["si"].iloc[k:].mean(), g["si"].mean(), len(g))
chk = [(half[p][2], ps[p]) for p in half if p in ps]
print(f"EMA persons with >=3 per half: {len(half)}; check recomputed full SI vs participant_summary r={stats.pearsonr(*zip(*chk))[0]:.3f}")
def load(f):
    z = np.load(f, allow_pickle=True); return {str(p): z["acts"][i] for i, p in enumerate(z["pids"])}
A1 = load(F1); A2 = load(F2)
common = [p for p in A1 if p in A2 and p in half]; n = len(common); print("n =", n)
X1 = np.stack([A1[p] for p in common]); X2 = np.stack([A2[p] for p in common])
y1 = np.array([half[p][0] for p in common]); y2 = np.array([half[p][1] for p in common]); yf = np.array([half[p][2] for p in common])
nL = X1.shape[1]; rng = np.random.RandomState(0)
def loo(X, y):
    pred = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); pc = PCA(20).fit(sc.transform(X[tr]))
        m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(pc.transform(sc.transform(X[tr])), y[tr]); pred[te] = m.predict(pc.transform(sc.transform(X[te])))
    return pred
def fisher_ci(r):
    z = np.arctanh(r); se = 1 / np.sqrt(n - 3); return [round(float(np.tanh(z - 1.96 * se)), 3), round(float(np.tanh(z + 1.96 * se)), 3)]
def decode(X, y, tag):
    rs = [stats.pearsonr(loo(X[:, L, :], y), y)[0] for L in range(1, nL)]; b = int(np.argmax(rs)) + 1; rb = rs[b - 1]
    null = []
    for _ in range(NPERM):
        yp = rng.permutation(y); null.append(max(stats.pearsonr(loo(X[:, L, :], yp), yp)[0] for L in range(1, nL, 3)))
    p = (np.sum(np.array(null) >= rb) + 1) / (NPERM + 1)
    print(f"{tag:34s} best L{b:2d} r={rb:+.3f} CI={fisher_ci(rb)} sel-p={p:.3f} | L1 r={rs[0]:+.3f} | layers>.2 {np.sum(np.array(rs)>.2)}/{nL-1}")
    return {"best_layer": b, "r": round(float(rb), 3), "ci": fisher_ci(rb), "sel_perm_p": round(float(p), 3), "r_L1": round(float(rs[0]), 3), "profile": [round(float(v), 3) for v in rs]}
res = {"n": n, "si_half_corr": round(float(stats.pearsonr(y1, y2)[0]), 3)}
print(f"EMA SI first-half vs second-half r={res['si_half_corr']:.3f}")
res["first_adapters_to_second_SI_PROSPECTIVE"] = decode(X1, y2, "first adapters -> second-half SI")
res["first_adapters_to_first_SI"] = decode(X1, y1, "first adapters -> first-half SI")
res["first_adapters_to_full_SI"] = decode(X1, yf, "first adapters -> full SI")
res["second_adapters_to_first_SI_RETRO"] = decode(X2, y1, "second adapters -> first-half SI")
res["second_adapters_to_second_SI"] = decode(X2, y2, "second adapters -> second-half SI")
# prospective, controlling first-half SI (does the first-half representation add beyond first-half EMA?)
b = res["first_adapters_to_second_SI_PROSPECTIVE"]["best_layer"]; p12 = loo(X1[:, b, :], y2)
Z = np.column_stack([np.ones(n), y1]); rx = p12 - Z @ np.linalg.lstsq(Z, p12, rcond=None)[0]; ry = y2 - Z @ np.linalg.lstsq(Z, y2, rcond=None)[0]
pr = stats.pearsonr(rx, ry); res["prospective_partial_given_first_SI"] = {"partial_r": round(float(pr[0]), 3), "p": float(f"{pr[1]:.3g}")}
print(f"prospective decode | first-half SI: partial r={pr[0]:+.3f} p={pr[1]:.3f}")
# within-person change with a common decoder: fit on first-half acts (LOOCV), apply the held-out fold model to both halves
L = b; d_pred = np.zeros(n)
for tr, te in LeaveOneOut().split(X1):
    sc = StandardScaler().fit(X1[tr, L]); pc = PCA(20).fit(sc.transform(X1[tr, L]))
    m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(pc.transform(sc.transform(X1[tr, L])), yf[tr])
    d_pred[te] = m.predict(pc.transform(sc.transform(X2[te, L]))) - m.predict(pc.transform(sc.transform(X1[te, L])))
rc = stats.pearsonr(d_pred, y2 - y1); res["within_person_change"] = {"r": round(float(rc[0]), 3), "p": float(f"{rc[1]:.3g}"), "layer": L}
print(f"within-person: delta(pred) vs delta(SI) r={rc[0]:+.3f} p={rc[1]:.3f}")
json.dump(res, open(OUT, "w"), indent=1); print("saved", OUT)
