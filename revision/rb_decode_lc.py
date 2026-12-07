# -*- coding: utf-8 -*-
# E5 decode (revision): equal-count learning curve. For each tier npz (adapters trained on exactly
# N messages per person), decode SI (LOOCV, best layer, selection-corrected permutation) on the persons in
# that tier, and compare with the FULL-corpus adapters restricted to the same persons.
import os, sys, csv, json, glob, numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
sys.stdout.reconfigure(encoding="utf-8")
DIR = sys.argv[1]; FULL = sys.argv[2] if len(sys.argv) > 2 else "<ROOT>/wpworkspace/cluster_sync/agent_acts_layers_qwen3.npz"
OUT = "<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/learning_curve_qwen3.json"
NPERM = int(sys.argv[3]) if len(sys.argv) > 3 else 200
ps = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open("<ROOT>/screen_data/agent/participant_summary.csv")) if r.get("si_mean", "") != ""}
def load(f):
    z = np.load(f, allow_pickle=True); return {str(p): z["acts"][i] for i, p in enumerate(z["pids"])}
full = load(FULL); rng = np.random.RandomState(0)
def loo(X, y):
    pred = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); pc = PCA(min(20, len(tr) - 1)).fit(sc.transform(X[tr]))
        m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(pc.transform(sc.transform(X[tr])), y[tr]); pred[te] = m.predict(pc.transform(sc.transform(X[te])))
    return pred
def decode(X, y, perm=True):
    nL = X.shape[1]; rs = [stats.pearsonr(loo(X[:, L, :], y), y)[0] for L in range(1, nL)]; b = int(np.argmax(rs)) + 1; rb = rs[b - 1]
    p = None
    if perm:
        null = []
        for _ in range(NPERM):
            yp = rng.permutation(y); null.append(max(stats.pearsonr(loo(X[:, L, :], yp), yp)[0] for L in range(1, nL, 3)))
        p = float((np.sum(np.array(null) >= rb) + 1) / (NPERM + 1))
    n = len(y); z = np.arctanh(rb); se = 1 / np.sqrt(n - 3)
    return {"best_layer": b, "r": round(float(rb), 3), "ci": [round(float(np.tanh(z - 1.96 * se)), 3), round(float(np.tanh(z + 1.96 * se)), 3)], "sel_perm_p": p, "r_L1": round(float(rs[0]), 3)}
res = {}
tiers = sorted(int(os.path.basename(f)[8:-4]) for f in glob.glob(os.path.join(DIR, "acts_sub*.npz")))
print("tiers found:", tiers)
for N in tiers:
    sub = load(os.path.join(DIR, f"acts_sub{N}.npz")); common = [p for p in sub if p in ps and p in full]
    y = np.array([ps[p] for p in common]); Xs = np.stack([sub[p] for p in common]); Xf = np.stack([full[p] for p in common])
    ds = decode(Xs, y); df = decode(Xf, y, perm=False)
    res[N] = {"n": len(common), "subsampled": ds, "full_adapters_same_persons": df, "si_sd": round(float(y.std()), 3)}
    print(f"N={N:4d} persons={len(common):2d} | sub r={ds['r']:+.3f} CI={ds['ci']} sel-p={ds['sel_perm_p']:.3f} | full-adapter same persons r={df['r']:+.3f}")
json.dump(res, open(OUT, "w"), indent=1); print("saved", OUT)
