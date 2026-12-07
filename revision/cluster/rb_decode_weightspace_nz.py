# -*- coding: utf-8 -*-
# Variant of ../rb_decode_weightspace.py: as _lfm3, and also skips zero-trace layer kernels and, for E3, maps the activation layer to an adapted layer when the counts differ (hybrid models).
# E1-E4 decoding (revision), CPU. Consumes revision_weightspace_qwen3.npz (from rb_weightspace.py).
# Question: does the weight-space null (linear PCA-20 ridge on the
# raw flattened LoRA factors, OOS r=-.03) merely reflect a probe limitation?  Here the canonical object
# dW = scale*B@A is decoded with (i) exact linear kernels (= PCA/ridge on dW itself, per layer and all
# layers), (ii) RBF kernel ridge and SVR, (iii) random forest and MLP on singular-value features,
# (iv) E3: dW applied to the base model's real prompt inputs (one linear action, no forward pass),
# (v) E4: dW applied to random inputs of matched norm (dimension-matched control).
# Everything is LOOCV; layer/kernel selections use max-over-candidates permutation nulls.
import os, sys, csv, json, numpy as np
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import LeaveOneOut, GridSearchCV, KFold
sys.stdout.reconfigure(encoding="utf-8")
NPZ = sys.argv[1]
ACTS = sys.argv[2] if len(sys.argv) > 2 else "<ROOT>/wpworkspace/cluster_sync/agent_acts_layers_qwen3.npz"
OUT = sys.argv[3] if len(sys.argv) > 3 else "<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/weightspace_decode_qwen3.json"
NPERM = int(sys.argv[4]) if len(sys.argv) > 4 else 200
d = np.load(NPZ, allow_pickle=True)
pids = [str(p) for p in d["pids"]]; gram = d["gram"]; sv = d["sv"]; dwh = d["dwh"]; dwr = d["dwr"]
ps = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open("<ROOT>/screen_data/agent/participant_summary.csv")) if r.get("si_mean", "") != ""}
keep = [i for i, p in enumerate(pids) if p in ps]; y = np.array([ps[pids[i]] for i in keep]); n = len(y)
gram = gram[:, :, keep][:, :, :, keep]; sv = sv[keep]; dwh = dwh[keep]; dwr = dwr[keep]
nL = gram.shape[0]
print(f"n={n} layers={nL}  gram{gram.shape} sv{sv.shape} dwh{dwh.shape}")
rng = np.random.RandomState(0)
res = {"n": n}

def fisher_ci(r):
    z = np.arctanh(r); se = 1 / np.sqrt(n - 3); return [round(float(np.tanh(z - 1.96 * se)), 3), round(float(np.tanh(z + 1.96 * se)), 3)]
def loo_feat(X, yy, nc=20):
    pred = np.zeros(len(yy))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); pc = PCA(min(nc, len(tr) - 1)).fit(sc.transform(X[tr]))
        m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(pc.transform(sc.transform(X[tr])), yy[tr])
        pred[te] = m.predict(pc.transform(sc.transform(X[te])))
    return pred
def center_K(K, tr, te):
    # center the kernel using training statistics only
    Ktr = K[np.ix_(tr, tr)]; Kte = K[np.ix_(te, tr)]
    mtr = Ktr.mean(0); mall = Ktr.mean()
    Ktr_c = Ktr - mtr[None, :] - mtr[:, None] + mall
    Kte_c = Kte - Kte.mean(1, keepdims=True) - mtr[None, :] + mall
    return Ktr_c, Kte_c
def loo_kernel(K, yy, kind="linear", gammas=(0.25, 0.5, 1, 2, 4)):
    # linear: kernel PCA-20 + RidgeCV on dW (exact analogue of the activation pipeline on canonical weights)
    # rbf: KernelRidge with inner 5-fold CV over (gamma, alpha), gamma relative to the median squared distance
    pred = np.zeros(len(yy))
    dg = np.diag(K); D = dg[:, None] + dg[None, :] - 2 * K; D = np.maximum(D, 0); med = np.median(D[np.triu_indices(len(yy), 1)])
    for tr, te in LeaveOneOut().split(K):
        if kind == "linear":
            Ktr, Kte = center_K(K, tr, te)
            w, V = np.linalg.eigh(Ktr); idx = np.argsort(w)[::-1][:20]; w = np.maximum(w[idx], 1e-9); V = V[:, idx]
            Ztr = V * np.sqrt(w); Zte = Kte @ V / np.sqrt(w)
            sc = StandardScaler().fit(Ztr)
            m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(sc.transform(Ztr), yy[tr]); pred[te] = m.predict(sc.transform(Zte))
        else:
            best = None
            for g in gammas:
                Kg = np.exp(-D / (g * med))
                for al in (0.01, 0.1, 1, 10):
                    # inner 5-fold on training rows
                    cvp = np.zeros(len(tr))
                    for itr, ite in KFold(5, shuffle=True, random_state=0).split(tr):
                        m = KernelRidge(alpha=al, kernel="precomputed").fit(Kg[np.ix_(tr[itr], tr[itr])], yy[tr[itr]])
                        cvp[ite] = m.predict(Kg[np.ix_(tr[ite], tr[itr])])
                    sc_ = -np.mean((cvp - yy[tr]) ** 2)
                    if best is None or sc_ > best[0]: best = (sc_, g, al)
            Kg = np.exp(-D / (best[1] * med))
            m = KernelRidge(alpha=best[2], kernel="precomputed").fit(Kg[np.ix_(tr, tr)], yy[tr]); pred[te] = m.predict(Kg[np.ix_(te, tr)])
    return pred
def sel_perm(Xs_or_Ks, fn, r_obs, step=4):
    null = []
    for _ in range(NPERM):
        yp = rng.permutation(y)
        null.append(max(stats.pearsonr(fn(X, yp), yp)[0] for X in Xs_or_Ks[::step]))
    return float((np.sum(np.array(null) >= r_obs) + 1) / (NPERM + 1))
def plain_perm(X, fn, r_obs, nperm=None):
    nperm = nperm or NPERM; null = []
    for _ in range(nperm):
        yp = rng.permutation(y); null.append(stats.pearsonr(fn(X, yp), yp)[0])
    return float((np.sum(np.array(null) >= r_obs) + 1) / (nperm + 1))

# ---------- reference: activations (same persons)
z = np.load(ACTS, allow_pickle=True); ap = [str(p) for p in z["pids"]]; ai = {p: i for i, p in enumerate(ap)}
acts = z["acts"][[ai[pids[i]] for i in keep]]
ra = [(stats.pearsonr(loo_feat(acts[:, L, :], y), y)[0] if (np.isfinite(acts[:, L, :]).all() and acts[:, L, :].std(0).max() > 0) else -1.0) for L in range(1, acts.shape[1])]
La = int(np.argmax(ra)) + 1; pred_acts = loo_feat(acts[:, La, :], y)
res["activations_ref"] = {"best_layer": La, "r": round(float(max(ra)), 3)}
print(f"[ref] activations best L{La} r={max(ra):+.3f}")

# ---------- (i) exact linear kernel on canonical dW: per layer (q+v) and all layers (trace-normalized)
Kl = [gram[L, 0] + gram[L, 1] for L in range(nL)]
Kall = sum(K / np.trace(K) for K in Kl if np.trace(K) > 0)
r_lin = [stats.pearsonr(loo_kernel(K, y, "linear"), y)[0] for K in Kl]
bl = int(np.argmax(r_lin)); r_lin_all = stats.pearsonr(loo_kernel(Kall, y, "linear"), y)[0]
p_lin = sel_perm(Kl, lambda K, yy: loo_kernel(K, yy, "linear"), r_lin[bl])
p_lin_all = plain_perm(Kall, lambda K, yy: loo_kernel(K, yy, "linear"), r_lin_all)
res["E1_linear_dW"] = {"per_layer_r": [round(float(v), 3) for v in r_lin], "best_layer": bl, "r_best": round(float(r_lin[bl]), 3), "sel_perm_p": p_lin,
                       "r_all_layers": round(float(r_lin_all), 3), "perm_p_all": p_lin_all, "ci_all": fisher_ci(r_lin_all)}
print(f"[E1 linear dW] best L{bl} r={r_lin[bl]:+.3f} sel-p={p_lin:.3f} | all layers r={r_lin_all:+.3f} p={p_lin_all:.3f}")
# per-module
for mi, mname in enumerate(("q_proj", "v_proj")):
    Km = sum(gram[L, mi] / np.trace(gram[L, mi]) for L in range(nL) if np.trace(gram[L, mi]) > 0); rm = stats.pearsonr(loo_kernel(Km, y, "linear"), y)[0]
    res["E1_linear_dW"][f"r_all_layers_{mname}"] = round(float(rm), 3); print(f"   {mname} all layers r={rm:+.3f}")

# ---------- (ii) RBF kernel ridge on dW distances (all layers), SVR on sv
r_rbf = stats.pearsonr(loo_kernel(Kall, y, "rbf"), y)[0]; p_rbf = plain_perm(Kall, lambda K, yy: loo_kernel(K, yy, "rbf"), r_rbf, nperm=min(NPERM, 100))
res["E1_rbf_dW_all"] = {"r": round(float(r_rbf), 3), "perm_p": p_rbf, "ci": fisher_ci(r_rbf)}
print(f"[E1 RBF kernel ridge on dW] r={r_rbf:+.3f} p={p_rbf:.3f}")
r_rbf_L = [stats.pearsonr(loo_kernel(K, y, "rbf"), y)[0] for K in Kl[::3]]
res["E1_rbf_dW_per_layer_every3"] = [round(float(v), 3) for v in r_rbf_L]; print("   per-layer (every 3rd):", np.round(r_rbf_L, 2))

# ---------- (iii) nonlinear decoders on singular-value features (E2 structure + E1 nonlinearity)
SV = sv.reshape(n, -1)
def loo_model(mk, X, yy):
    pred = np.zeros(len(yy))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); m = mk().fit(sc.transform(X[tr]), yy[tr]); pred[te] = m.predict(sc.transform(X[te]))
    return pred
models = {"ridge_pca20": lambda X, yy: loo_feat(X, yy),
          "svr_rbf": lambda X, yy: loo_model(lambda: GridSearchCV(SVR(kernel="rbf"), {"C": [0.1, 1, 10], "gamma": ["scale", 0.01, 0.1]}, cv=5), X, yy),
          "random_forest": lambda X, yy: loo_model(lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=3, random_state=0, n_jobs=-1), X, yy),
          "mlp": lambda X, yy: loo_model(lambda: MLPRegressor(hidden_layer_sizes=(64,), alpha=1.0, max_iter=2000, random_state=0), X, yy)}
res["E2_singular_values"] = {}
for name, fn in models.items():
    pr = fn(SV, y); r = stats.pearsonr(pr, y)[0]; pp = plain_perm(SV, fn, r, nperm=50 if name != "ridge_pca20" else NPERM)
    res["E2_singular_values"][name] = {"r": round(float(r), 3), "perm_p": pp}; print(f"[E2 sv features, {name}] r={r:+.3f} p={pp:.3f}")
# per-layer sv (q+v, 16 dims) ridge, selection corrected
r_svL = [stats.pearsonr(loo_feat(sv[:, L].reshape(n, -1), y, nc=16), y)[0] for L in range(nL)]
bs = int(np.argmax(r_svL)); p_svL = sel_perm([sv[:, L].reshape(n, -1) for L in range(nL)], lambda X, yy: loo_feat(X, yy, nc=16), r_svL[bs])
res["E2_singular_values"]["per_layer_ridge"] = {"best_layer": bs, "r_best": round(float(r_svL[bs]), 3), "sel_perm_p": p_svL, "profile": [round(float(v), 3) for v in r_svL]}
print(f"[E2 per-layer sv ridge] best L{bs} r={r_svL[bs]:+.3f} sel-p={p_svL:.3f}")
# Frobenius norms only (36x2)
FN = np.sqrt((sv ** 2).sum(-1)).reshape(n, -1); r_fn = stats.pearsonr(loo_feat(FN, y), y)[0]; res["E2_singular_values"]["frobenius_norms_ridge"] = round(float(r_fn), 3)
print(f"[E2 Frobenius norms] r={r_fn:+.3f}  (adapter magnitude ~ SI: r={stats.pearsonr(FN.sum(1), y)[0]:+.3f})")

# ---------- (iv) E3: dW applied to real prompt inputs; (v) E4: random inputs
for tag, Xall in (("E3_dW_times_hbar", dwh), ("E4_dW_times_random", dwr)):
    rl = [stats.pearsonr(loo_feat(Xall[:, L, :], y), y)[0] for L in range(nL)]
    b = int(np.argmax(rl)); pp = sel_perm([Xall[:, L, :] for L in range(nL)], loo_feat, rl[b])
    pred_b = loo_feat(Xall[:, b, :], y)
    # all layers concatenated
    r_cat = stats.pearsonr(loo_feat(Xall.reshape(n, -1), y), y)[0]
    res[tag] = {"best_layer": b, "r_best": round(float(rl[b]), 3), "sel_perm_p": pp, "ci_best": fisher_ci(rl[b]),
                "r_all_layers_concat": round(float(r_cat), 3), "n_layers_r_gt_.2": int(np.sum(np.array(rl) > .2)),
                "profile": [round(float(v), 3) for v in rl],
                "corr_with_activation_pred": round(float(stats.pearsonr(pred_b, pred_acts)[0]), 3)}
    print(f"[{tag}] best L{b} r={rl[b]:+.3f} sel-p={pp:.3f} CI={fisher_ci(rl[b])} | concat r={r_cat:+.3f} | layers>.2: {np.sum(np.array(rl)>.2)}/{nL} | corr(pred, acts-pred)={stats.pearsonr(pred_b, pred_acts)[0]:+.3f}")
# E3 at the activations' best layer, and cross-check: acts decode controlling dWh decode
Ld = La if La < dwh.shape[1] else res["E3_dW_times_hbar"]["best_layer"]  # acts layer index may exceed adapted-layer count (hybrid models)
pr3 = loo_feat(dwh[:, Ld, :], y); r3 = stats.pearsonr(pr3, y)[0]
Z = np.column_stack([np.ones(n), pr3]); rx = pred_acts - Z @ np.linalg.lstsq(Z, pred_acts, rcond=None)[0]; ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
res["E3_dW_times_hbar"]["r_at_activation_layer"] = round(float(r3), 3); res["E3_dW_times_hbar"]["acts_partial_given_dWh"] = round(float(stats.pearsonr(rx, ry)[0]), 3)
print(f"[E3 at acts layer L{La}->dW layer {Ld}] r={r3:+.3f}; activations | dW·h partial r={stats.pearsonr(rx, ry)[0]:+.3f}")
json.dump(res, open(OUT, "w"), indent=1); print("saved", OUT)
