# E3 vs E4 bootstrap: is dW applied to the REAL prompt input better than dW applied to a norm-matched RANDOM input?
# For each family npz: LOO PCA-20 ridge preds at the best E3 layer and best E4 layer (selection as in rb_decode_weightspace),
# then a person-level paired bootstrap (2000 resamples of the prediction/outcome triplets) for r3 - r4.
import sys, glob, os, csv, json, numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
OUT = sys.argv[1]; files = sys.argv[2:]
ps = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open("<ROOT>/screen_data/agent/participant_summary.csv")) if r.get("si_mean", "") != ""}
def loo(X, y):
    pred = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); pc = PCA(min(20, len(tr) - 1)).fit(sc.transform(X[tr]))
        m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(pc.transform(sc.transform(X[tr])), y[tr]); pred[te] = m.predict(pc.transform(sc.transform(X[te])))
    return pred
res = {}
rng = np.random.RandomState(0)
for f in files:
    tag = os.path.basename(f).replace("weightspace_", "").replace("revision_", "").replace(".npz", "")
    d = np.load(f, allow_pickle=True); pids = [str(p) for p in d["pids"]]
    keep = [i for i, p in enumerate(pids) if p in ps]; y = np.array([ps[pids[i]] for i in keep]); n = len(y)
    dwh = d["dwh"][keep]; dwr = d["dwr"][keep]; nL = dwh.shape[1]
    P3 = [loo(dwh[:, L], y) for L in range(nL)]; P4 = [loo(dwr[:, L], y) for L in range(nL)]
    r3 = [stats.pearsonr(p, y)[0] for p in P3]; r4 = [stats.pearsonr(p, y)[0] for p in P4]
    b3 = int(np.argmax(r3)); b4 = int(np.argmax(r4)); p3 = P3[b3]; p4 = P4[b4]
    diffs = []
    for _ in range(2000):
        idx = rng.randint(0, n, n)
        if np.std(p3[idx]) == 0 or np.std(p4[idx]) == 0 or np.std(y[idx]) == 0: continue
        diffs.append(stats.pearsonr(p3[idx], y[idx])[0] - stats.pearsonr(p4[idx], y[idx])[0])
    diffs = np.array(diffs)
    # also: same-layer comparison (E4 evaluated at the E3-selected layer) to remove the double selection
    r4_at_b3 = r4[b3]
    res[tag] = {"n": n, "layers": nL, "E3_best_layer": b3, "r3": round(float(r3[b3]), 3), "E4_best_layer": b4, "r4": round(float(r4[b4]), 3),
                "r4_at_E3_layer": round(float(r4_at_b3), 3), "diff_r3_minus_r4": round(float(r3[b3] - r4[b4]), 3),
                "diff_boot_ci95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
                "p_diff_le_0": round(float(np.mean(diffs <= 0)), 3), "corr_pred3_pred4": round(float(stats.pearsonr(p3, p4)[0]), 3)}
    print(tag, res[tag], flush=True)
json.dump(res, open(OUT, "w"), indent=1); print("saved", OUT)
