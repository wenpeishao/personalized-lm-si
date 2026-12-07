# -*- coding: utf-8 -*-
# Decode SI from the FROZEN-ENCODER baseline (raw messages, no adapter) and compare to the
# per-person ADAPTER representation. Question: is personalization necessary?
import os, csv, json, numpy as np
from scipy import stats
from sklearn.linear_model import RidgeCV
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

SB = "<RESULTS_DIR>"
CSV = "<RESULTS_DIR>/participant_summary.csv"
FROZEN = os.path.join(SB, "frozen_baseline_qwen3.npz")
ADAPTER = os.path.join(SB, "agent_acts_layers_qwen3.npz")

ps = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open(CSV)) if r.get("si_mean", "") not in ("", "NA")}

def loo(X, y, nc=20):
    pred = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr])
        pca = PCA(n_components=min(nc, len(tr) - 1)).fit(sc.transform(X[tr]))
        Ztr = pca.transform(sc.transform(X[tr])); Zte = pca.transform(sc.transform(X[te]))
        m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(Ztr, y[tr]); pred[te] = m.predict(Zte)
    return pred

def fisher_ci(r, n, a=0.05):
    z = np.arctanh(r); se = 1 / np.sqrt(n - 3); zc = stats.norm.ppf(1 - a / 2)
    return np.tanh(z - zc * se), np.tanh(z + zc * se)

def decode(npz, tag):
    d = np.load(npz, allow_pickle=True)
    pids = [x if isinstance(x, str) else x.decode() for x in d["pids"]]
    acts = d["acts"]
    keep = [i for i, p in enumerate(pids) if p in ps]
    A = acts[keep]; y = np.array([ps[pids[i]] for i in keep]); kp = [pids[i] for i in keep]
    nL = A.shape[1]
    rs = [stats.pearsonr(loo(A[:, L, :], y), y)[0] for L in range(nL)]
    best = int(np.argmax(rs)); rb = rs[best]
    ci = fisher_ci(rb, len(y))
    # selection-corrected permutation (max over layers, every 3rd)
    rng = np.random.RandomState(1); nmax = []
    for _ in range(300):
        yp = rng.permutation(y)
        nmax.append(max(stats.pearsonr(loo(A[:, L, :], yp), yp)[0] for L in range(0, nL, 3)))
    perm = (np.sum(np.array(nmax) >= rb) + 1) / (len(nmax) + 1)
    print(f"{tag}: n={len(y)} layers={nL} best=L{best} LOOCV r={rb:+.3f} Fisher95=[{ci[0]:+.3f},{ci[1]:+.3f}] sel-perm p={perm:.3f}")
    pred_best = loo(A[:, best, :], y)
    return {"tag": tag, "n": len(y), "best_layer": best, "r": round(float(rb), 3),
            "fisher95": [round(float(ci[0]), 3), round(float(ci[1]), 3)], "sel_perm_p": round(float(perm), 3),
            "pids": kp, "pred": pred_best.tolist(), "y": y.tolist()}

fr = decode(FROZEN, "FROZEN raw-text (no adapter)")
ad = decode(ADAPTER, "ADAPTER neutral-prompt")

# incremental: does the adapter representation add over the frozen baseline? (align on shared pids)
common = [p for p in fr["pids"] if p in ad["pids"]]
fi = {p: fr["pred"][i] for i, p in enumerate(fr["pids"])}
ai = {p: ad["pred"][i] for i, p in enumerate(ad["pids"])}
yi = {p: ps[p] for p in common}
fp = np.array([fi[p] for p in common]); ap = np.array([ai[p] for p in common]); yy = np.array([yi[p] for p in common])
# partial r of adapter-pred with true SI controlling frozen-pred
C = np.column_stack([np.ones(len(fp)), fp])
r_a = ap - C @ np.linalg.lstsq(C, ap, rcond=None)[0]
r_y = yy - C @ np.linalg.lstsq(C, yy, rcond=None)[0]
padd, ppadd = stats.pearsonr(r_a, r_y)
# and frozen controlling adapter
C2 = np.column_stack([np.ones(len(ap)), ap])
rf = fp - C2 @ np.linalg.lstsq(C2, fp, rcond=None)[0]
ry2 = yy - C2 @ np.linalg.lstsq(C2, yy, rcond=None)[0]
pfr, ppfr = stats.pearsonr(rf, ry2)
print(f"\nINCREMENTAL (n={len(common)} shared): adapter-over-frozen partial r={padd:+.3f} p={ppadd:.3f}; frozen-over-adapter partial r={pfr:+.3f} p={ppfr:.3f}")
print(f"raw: frozen r={stats.pearsonr(fp,yy)[0]:+.3f}  adapter r={stats.pearsonr(ap,yy)[0]:+.3f}")

json.dump({"frozen": {k: fr[k] for k in ("r","fisher95","sel_perm_p","best_layer","n")},
           "adapter": {k: ad[k] for k in ("r","fisher95","sel_perm_p","best_layer","n")},
           "adapter_over_frozen_partial_r": round(float(padd), 3), "adapter_over_frozen_p": round(float(ppadd), 4),
           "frozen_over_adapter_partial_r": round(float(pfr), 3), "frozen_over_adapter_p": round(float(ppfr), 4),
           "n_shared": len(common)},
          open("<RESULTS_DIR>/frozen_vs_adapter.json", "w"), indent=2)
print("saved -> frozen_vs_adapter.json")
