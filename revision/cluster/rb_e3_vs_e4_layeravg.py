# Layer-AVERAGED E3 vs E4 (no layer selection): ensemble the per-layer LOO predictions over all layers, then paired bootstrap of r3 - r4.
# Also reports the fraction of layers where r3 > r4 and the mean per-layer r for each.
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
    p3 = np.mean(P3, 0); p4 = np.mean(P4, 0); b3 = -1; b4 = -1
    nz = [L for L in range(nL) if np.std(P3[L]) > 0 and np.std(P4[L]) > 0]
    diffs = []
    for _ in range(2000):
        idx = rng.randint(0, n, n)
        if np.std(p3[idx]) == 0 or np.std(p4[idx]) == 0 or np.std(y[idx]) == 0: continue
        diffs.append(stats.pearsonr(p3[idx], y[idx])[0] - stats.pearsonr(p4[idx], y[idx])[0])
    diffs = np.array(diffs)
    # also: same-layer comparison (E4 evaluated at the E3-selected layer) to remove the double selection
    R3 = stats.pearsonr(p3, y)[0]; R4 = stats.pearsonr(p4, y)[0]
    res[tag] = {"n": n, "layers": nL, "r3_layer_avg_pred": round(float(R3), 3), "r4_layer_avg_pred": round(float(R4), 3),
                "mean_per_layer_r3": round(float(np.nanmean(r3)), 3), "mean_per_layer_r4": round(float(np.nanmean(r4)), 3),
                "frac_layers_r3_gt_r4": round(float(np.mean([r3[L] > r4[L] for L in nz])), 3), "sign_test_p": float(f"{stats.binomtest(int(sum(r3[L] > r4[L] for L in nz)), len(nz)).pvalue:.3g}"),
                "diff_r3_minus_r4": round(float(R3 - R4), 3),
                "diff_boot_ci95": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
                "p_diff_le_0": round(float(np.mean(diffs <= 0)), 3), "corr_pred3_pred4": round(float(stats.pearsonr(p3, p4)[0]), 3)}
    print(tag, res[tag], flush=True)
json.dump(res, open(OUT, "w"), indent=1); print("saved", OUT)
