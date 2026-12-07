# RBF degeneracy check: does the E1 RBF kernel-ridge decode of dW produce (near-)identical predictions across families?
# Identical r (.212, p=.040) for LFM3 and Gemma raised the question. For each family: same Kall as the decoder, LOO with inner-CV
# over (gamma, alpha); record chosen hyper-parameters, prediction SD relative to y SD, r; then cross-family prediction correlations.
import sys, os, csv, json, numpy as np
from scipy import stats
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import LeaveOneOut, KFold
OUT = sys.argv[1]; files = sys.argv[2:]
ps = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open("<ROOT>/screen_data/agent/participant_summary.csv")) if r.get("si_mean", "") != ""}
def rbf_loo(K, yy, gammas=(0.25, 0.5, 1, 2, 4)):
    n = len(yy); pred = np.zeros(n); chosen = []
    dg = np.diag(K); D = dg[:, None] + dg[None, :] - 2 * K; D = np.maximum(D, 0); med = np.median(D[np.triu_indices(n, 1)])
    for tr, te in LeaveOneOut().split(K):
        best = None
        for g in gammas:
            Kg = np.exp(-D / (g * med))
            for al in (0.01, 0.1, 1, 10):
                cvp = np.zeros(len(tr))
                for itr, ite in KFold(5, shuffle=True, random_state=0).split(tr):
                    m = KernelRidge(alpha=al, kernel="precomputed").fit(Kg[np.ix_(tr[itr], tr[itr])], yy[tr[itr]]); cvp[ite] = m.predict(Kg[np.ix_(tr[ite], tr[itr])])
                sc = -np.mean((cvp - yy[tr]) ** 2)
                if best is None or sc > best[0]: best = (sc, g, al)
        Kg = np.exp(-D / (best[1] * med)); m = KernelRidge(alpha=best[2], kernel="precomputed").fit(Kg[np.ix_(tr, tr)], yy[tr]); pred[te] = m.predict(Kg[np.ix_(te, tr)]); chosen.append((best[1], best[2]))
    return pred, chosen
res = {}; preds = {}; ys = {}
for f in files:
    tag = os.path.basename(f).replace("weightspace_", "").replace("revision_", "").replace(".npz", "")
    d = np.load(f, allow_pickle=True); pids = [str(p) for p in d["pids"]]; gram = d["gram"]
    keep = [i for i, p in enumerate(pids) if p in ps]; order = sorted(keep, key=lambda i: pids[i])
    y = np.array([ps[pids[i]] for i in order]); G = gram[:, :, order][:, :, :, order]; nL = G.shape[0]
    Kl = [G[L, 0] + G[L, 1] for L in range(nL)]; Kall = sum(K / np.trace(K) for K in Kl if np.trace(K) > 0)
    pred, chosen = rbf_loo(Kall, y)
    r = stats.pearsonr(pred, y)[0]; cnt = {}
    for c in chosen: cnt[str(c)] = cnt.get(str(c), 0) + 1
    # LOO-mean artefact reference: predicting each held-out person by the mean of the others gives a deterministic negative r
    loo_mean = np.array([np.delete(y, i).mean() for i in range(len(y))]); r_mean = stats.pearsonr(loo_mean, y)[0]
    res[tag] = {"n": int(len(y)), "r": round(float(r), 3), "pred_sd_over_y_sd": round(float(pred.std() / y.std()), 3), "corr_pred_loo_mean": round(float(stats.pearsonr(pred, loo_mean)[0]), 3),
                "r_loo_mean_baseline": round(float(r_mean), 3), "chosen_gamma_alpha_counts": cnt}
    preds[tag] = pred; ys[tag] = y; print(tag, res[tag], flush=True)
tags = list(preds); cross = {}
for i in range(len(tags)):
    for j in range(i + 1, len(tags)):
        a, b = tags[i], tags[j]
        if len(preds[a]) == len(preds[b]) and np.allclose(ys[a], ys[b]): cross[f"{a}~{b}"] = round(float(stats.pearsonr(preds[a], preds[b])[0]), 3)
res["cross_family_pred_corr"] = cross; print("cross-family prediction correlations:", cross)
json.dump(res, open(OUT, "w"), indent=1); print("saved", OUT)
