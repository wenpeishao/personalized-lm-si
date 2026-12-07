# -*- coding: utf-8 -*-
# Corpus-substitution control at the REPRESENTATION level.
# Caption-trained adapters (VLM behavioral captions, NOT the person's own words) on Qwen3-8B.
# If SI still decodes from their activations, corpus-specificity fails at the representation level;
# if it drops to floor, the representation readout (like expression) needs the person's OWN language.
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
        Ztr = pca.transform(sc.transform(X[tr])); Zte = pca.transform(sc.transform(X[te]))
        pred[te] = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(Ztr, y[tr]).predict(Zte)
    return pred

def fisher_ci(r, n, a=0.05):
    z = np.arctanh(r); se = 1 / np.sqrt(n - 3); zc = stats.norm.ppf(1 - a / 2)
    return np.tanh(z - zc * se), np.tanh(z + zc * se)

d = np.load(os.path.join(SB, "agent_acts_layers_vlm.npz"), allow_pickle=True)
pids = [x if isinstance(x, str) else x.decode() for x in d["pids"]]
acts = d["acts"]
keep = [i for i, p in enumerate(pids) if p in ps]
A = acts[keep]; y = np.array([ps[pids[i]] for i in keep])
nL = A.shape[1]
print(f"CAPTION (corpus-substitution): n={len(y)} layers={nL}")
rs = [stats.pearsonr(loo(A[:, L, :], y), y)[0] for L in range(nL)]
best = int(np.argmax(rs)); rb = rs[best]; ci = fisher_ci(rb, len(y))
rng = np.random.RandomState(1); nmax = []
for _ in range(300):
    yp = rng.permutation(y); nmax.append(max(stats.pearsonr(loo(A[:, L, :], yp), yp)[0] for L in range(0, nL, 3)))
perm = (np.sum(np.array(nmax) >= rb) + 1) / (len(nmax) + 1)
print(f"  best=L{best} LOOCV r={rb:+.3f} Fisher95=[{ci[0]:+.3f},{ci[1]:+.3f}] sel-perm p={perm:.3f}")
print(f"  (message-adapter Qwen3 representation = +.386; expression caption-arena was r=.159 n.s.)")
print(f"  layer profile: " + " ".join(f"L{L}:{rs[L]:+.2f}" for L in range(0, nL, 4)))
json.dump({"n": len(y), "best_layer": best, "r": round(float(rb), 3),
           "fisher95": [round(float(ci[0]), 3), round(float(ci[1]), 3)], "sel_perm_p": round(float(perm), 3),
           "reference_message_adapter_r": 0.386, "reference_caption_expression_r": 0.159},
          open("<RESULTS_DIR>/caption_repr_decode.json", "w"), indent=2)
print("saved -> caption_repr_decode.json")
