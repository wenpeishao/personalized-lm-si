# -*- coding: utf-8 -*-
# E6 (revision): the participants excluded by the 50-message rule. Train the representation
# decoder on the 64 analytic participants (full adapters, Qwen3-8B, PCA-20 ridge at the SI layer), then
# predict SI for the sparse-message adapters trained post hoc. Also: threshold sensitivity by re-running
# the LOOCV decode with the sparse participants added (n=64+k), and the message-count/SI facts.
import os, sys, csv, json, numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
sys.stdout.reconfigure(encoding="utf-8")
SPARSE = sys.argv[1]; FULL = "<ROOT>/wpworkspace/cluster_sync/agent_acts_layers_qwen3.npz"
OUT = "<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/sparse_participants_qwen3.json"
rows = {r["ID"]: r for r in csv.DictReader(open("<ROOT>/screen_data/agent/participant_summary.csv"))}
ps = {k: float(r["si_mean"]) for k, r in rows.items() if r.get("si_mean", "") != ""}
def load(f):
    z = np.load(f, allow_pickle=True); return {str(p): z["acts"][i] for i, p in enumerate(z["pids"])}
full = load(FULL); sp = load(SPARSE)
analytic = [p for p in full if p in ps]; y = np.array([ps[p] for p in analytic]); X = np.stack([full[p] for p in analytic])
L = 1
def fit(Xtr, ytr):
    sc = StandardScaler().fit(Xtr); pc = PCA(20).fit(sc.transform(Xtr)); m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(pc.transform(sc.transform(Xtr)), ytr)
    return lambda Z: m.predict(pc.transform(sc.transform(Z)))
f = fit(X[:, L], y)
res = {"layer": L, "n_train": len(y), "train_si_mean": round(float(y.mean()), 3), "train_si_sd": round(float(y.std()), 3), "sparse": {}}
print(f"decoder trained on n={len(y)} (SI mean {y.mean():.2f}, sd {y.std():.2f}); predicting excluded participants:")
for p, a in sp.items():
    pred = float(f(a[None, L])[0]); r = rows.get(p, {})
    pct = float((f(X[:, L]) < pred).mean())
    res["sparse"][p] = {"n_messages": r.get("n_messages"), "true_si": ps.get(p), "pred_si": round(pred, 3), "pred_percentile_in_train": round(pct, 3)}
    print(f"  {p}: n_msgs={r.get('n_messages')}  true SI={ps.get(p)}  predicted={pred:+.2f}  (percentile among training preds {pct:.0%})")
# threshold sensitivity: LOOCV with sparse participants included
Xa = np.concatenate([X, np.stack([sp[p] for p in sp])]); ya = np.r_[y, [ps[p] for p in sp]]
def loo(Xm, yy):
    pred = np.zeros(len(yy))
    for tr, te in LeaveOneOut().split(Xm): pred[te] = fit(Xm[tr], yy[tr])(Xm[te])
    return pred
r0 = stats.pearsonr(loo(X[:, L], y), y); r1 = stats.pearsonr(loo(Xa[:, L], ya), ya)
res["loocv_n64"] = {"r": round(float(r0[0]), 3), "p": float(f"{r0[1]:.3g}")}; res["loocv_with_sparse"] = {"n": len(ya), "r": round(float(r1[0]), 3), "p": float(f"{r1[1]:.3g}")}
print(f"LOOCV L{L}: n=64 r={r0[0]:+.3f}; with sparse added n={len(ya)} r={r1[0]:+.3f}")
# facts on the excluded set
exc = [(k, int(float(r["n_messages"])), ps[k]) for k, r in rows.items() if k in ps and k not in full]
res["excluded_with_ema"] = [{"pid": k, "n_messages": n, "si": s} for k, n, s in exc]
print("excluded-with-EMA:", exc)
json.dump(res, open(OUT, "w"), indent=1); print("saved", OUT)
