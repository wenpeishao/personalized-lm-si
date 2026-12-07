# -*- coding: utf-8 -*-
# Variant of rb_decode_lc_tok.py: PCA with svd_solver="full"; writes *_v2.json.
# Token-tier decode (revision follow-up): equal-TOKEN learning curve; derived from rb_decode_lc.py. For each tier npz (adapters trained on exactly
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
TIER = sys.argv[4] if len(sys.argv) > 4 else None
SEED = sys.argv[5] if len(sys.argv) > 5 else "0"
OUT = f"<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/learning_curve_tokens_qwen3_T{TIER}_seed{SEED}_v2.json"
NPERM = int(sys.argv[3]) if len(sys.argv) > 3 else 200
ps = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open("<ROOT>/screen_data/agent/participant_summary.csv")) if r.get("si_mean", "") != ""}
def load(f):
    z = np.load(f, allow_pickle=True); return {str(p): z["acts"][i] for i, p in enumerate(z["pids"])}
full = load(FULL); rng = np.random.RandomState(0)
def loo(X, y):
    pred = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); pc = PCA(min(20, len(tr) - 1), svd_solver="full").fit(sc.transform(X[tr]))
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
    return {"best_layer": b, "r": round(float(rb), 3), "profile": [round(float(v), 3) for v in rs], "ci": [round(float(np.tanh(z - 1.96 * se)), 3), round(float(np.tanh(z + 1.96 * se)), 3)], "sel_perm_p": p, "r_L1": round(float(rs[0]), 3)}
res = {}
tiers = sorted(int(os.path.basename(f)[8:-10]) for f in glob.glob(os.path.join(DIR, "acts_tok*_seed0.npz")))
if TIER: tiers = [int(TIER)]
fixed36 = set(str(p) for p in np.load(os.path.join(DIR, "acts_sub400.npz"), allow_pickle=True)["pids"]) if os.path.exists(os.path.join(DIR, "acts_sub400.npz")) else set()
print("tiers found:", tiers)
for N in tiers:
    sub = load(os.path.join(DIR, f"acts_tok{N}_seed{SEED}.npz")); common = [p for p in sub if p in ps and p in full]
    y = np.array([ps[p] for p in common]); Xs = np.stack([sub[p] for p in common]); Xf = np.stack([full[p] for p in common])
    ds = decode(Xs, y); df = decode(Xf, y, perm=False)
    res[N] = {"n": len(common), "subsampled": ds, "full_adapters_same_persons": df, "si_sd": round(float(y.std()), 3)}
    c36 = [p for p in common if p in fixed36]
    if len(c36) >= 20:
        y36 = np.array([ps[p] for p in c36]); d36 = decode(np.stack([sub[p] for p in c36]), y36)
        res[N]["fixed36_subset"] = {"n": len(c36), **d36}; print(f"   fixed-36 subset n={len(c36)}: r={d36['r']:+.3f} CI={d36['ci']} sel-p={d36['sel_perm_p']:.3f}")
    print(f"N={N:4d} persons={len(common):2d} | sub r={ds['r']:+.3f} CI={ds['ci']} sel-p={ds['sel_perm_p']:.3f} | full-adapter same persons r={df['r']:+.3f}")
json.dump(res, open(OUT, "w"), indent=1); print("saved", OUT)
