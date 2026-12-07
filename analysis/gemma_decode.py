# -*- coding: utf-8 -*-
# Gemma-3n REPRESENTATION decode. gemma_perlayer.npz stores one matrix per
# layer (keys layer_0..layer_N). Gemma is the family whose EXPRESSION reversed (r=-.297);
# does its activation representation still encode SI? Fills the "all four families" gap.
import os, csv, json, numpy as np
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

SB = "<RESULTS_DIR>"
CSV = "<RESULTS_DIR>/participant_summary.csv"
ps = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open(CSV)) if r.get("si_mean", "") not in ("", "NA")}

def loo(X, y, nc=20):
    pred = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); pca = PCA(n_components=min(nc, len(tr) - 1)).fit(sc.transform(X[tr]))
        pred[te] = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(pca.transform(sc.transform(X[tr])), y[tr]).predict(pca.transform(sc.transform(X[te])))
    return pred

def fisher_ci(r, n, a=0.05):
    z = np.arctanh(r); se = 1 / np.sqrt(n - 3); zc = stats.norm.ppf(1 - a / 2)
    return np.tanh(z - zc * se), np.tanh(z + zc * se)

d = np.load(os.path.join(SB, "gemma_perlayer.npz"), allow_pickle=True)
pids = [x if isinstance(x, str) else x.decode() for x in d["pids"]]
layer_keys = sorted([k for k in d.files if k.startswith("layer_")], key=lambda s: int(s.split("_")[1]))
keep = [i for i, p in enumerate(pids) if p in ps]
y = np.array([ps[pids[i]] for i in keep])
nL = len(layer_keys)
widths = [d[layer_keys[L]].shape[1] for L in range(nL)]
print(f"GEMMA-3n representation: n={len(y)} layers={nL} widths[0:5]={widths[:5]}")
rs = []
for L in range(nL):
    X = d[layer_keys[L]][keep]
    rs.append(stats.pearsonr(loo(X, y), y)[0])
best = int(np.argmax(rs)); rb = rs[best]; ci = fisher_ci(rb, len(y))
rng = np.random.RandomState(1); nmax = []
Ls = list(range(0, nL, 3))
for _ in range(300):
    yp = rng.permutation(y)
    nmax.append(max(stats.pearsonr(loo(d[layer_keys[L]][keep], yp), yp)[0] for L in Ls))
perm = (np.sum(np.array(nmax) >= rb) + 1) / (len(nmax) + 1)
print(f"  best=L{best} LOOCV r={rb:+.3f} Fisher95=[{ci[0]:+.3f},{ci[1]:+.3f}] sel-perm p={perm:.3f}")
print(f"  (Gemma EXPRESSION was r=-.297 REVERSED; other families' representation .27-.44)")
print(f"  layer profile: " + " ".join(f"L{L}:{rs[L]:+.2f}" for L in range(0, nL, 4)))
json.dump({"n": int(len(y)), "best_layer": best, "r": round(float(rb), 3),
           "fisher95": [round(float(ci[0]), 3), round(float(ci[1]), 3)], "sel_perm_p": round(float(perm), 3),
           "expression_reference_r": -0.297},
          open("<RESULTS_DIR>/gemma_repr_decode.json", "w"), indent=2)
print("saved -> gemma_repr_decode.json")
