# -*- coding: utf-8 -*-
# Variant of ../rb_construct_decomp.py: the permutation null scans every 6th layer instead of every 3rd.
# E7 + E8 (revision): construct-decomposed representation probes and specificity partials.
# Inputs: layer-wise activations (per-person agents, 5 neutral prompts) + EMA person-level outcomes.
# E7: separate LOOCV probes per construct at each construct's own best layer (selection-corrected
#     permutation); cosine between decoded directions at the SI layer; outcome inter-correlations.
# E8: SI decode controlling EMA NA/PA, raw dictionary rate, raw NA rate, message count, and the
#     activation-decoded NA itself. Also the reverse (NA decode given SI).
import os, sys, json, numpy as np, pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
sys.stdout.reconfigure(encoding="utf-8")
SB = "<ROOT>/wpworkspace/cluster_sync"; AR = "<ROOT>/screen_data/agent/agent_arena"
OUT = "<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results"
FAM = sys.argv[1] if len(sys.argv) > 1 else "qwen3"
NPZ = {"qwen3": "agent_acts_layers_qwen3.npz", "llama": "agent_acts_layers_llama.npz",
       "qwen25inst": "agent_acts_layers_qwen25inst.npz", "qwen25base": "agent_acts_layers_qwen25base.npz",
       "qwen25_14b": "agent_acts_layers_qwen25_14b.npz"}[FAM]
NPERM = int(sys.argv[2]) if len(sys.argv) > 2 else 300

ema = pd.read_csv(os.path.join(AR, "arena_analysis_expanded.csv"))
ema = ema[~ema["si_mean"].isna()].set_index("pid")
z = np.load(os.path.join(SB, NPZ), allow_pickle=True)
pids = [str(p) for p in z["pids"]]; idx = {p: i for i, p in enumerate(pids)}
common = [p for p in ema.index if p in idx]
A = z["acts"][[idx[p] for p in common]]  # [n, L, h]
nL = A.shape[1]
print(f"family={FAM} n={len(common)} layers={nL} hidden={A.shape[2]}")

OUTC = [("si_mean", "SI composite"), ("passive_si_mean", "Passive SI"), ("active_si_mean", "Active SI"),
        ("planning_mean", "Planning"), ("desire_mean", "Desire"), ("burden_mean", "Burdensomeness"),
        ("belong_mean", "Thwarted belonging"), ("na_mean_sum", "Negative affect"), ("pa_mean_sum", "Positive affect")]
Y = {c: ema.loc[common, c].values.astype(float) for c, _ in OUTC}

def fit_pred(X, y):
    pred = np.zeros(len(y)); W = []
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); pc = PCA(20).fit(sc.transform(X[tr]))
        m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(pc.transform(sc.transform(X[tr])), y[tr])
        pred[te] = m.predict(pc.transform(sc.transform(X[te])))
        W.append(pc.components_.T @ m.coef_)
    return pred, np.mean(W, axis=0)

def dom_dir(X, y):
    sc = StandardScaler().fit(X); Xs = sc.transform(X); hi = y > np.median(y)
    d = Xs[hi].mean(0) - Xs[~hi].mean(0); return d / np.linalg.norm(d)

res = {"family": FAM, "n": len(common), "per_construct": {}, "layers": nL}
rng = np.random.RandomState(0)
for c, lab in OUTC:
    y = Y[c]; m = np.isfinite(y)
    rs = np.array([stats.pearsonr(fit_pred(A[m][:, L, :], y[m])[0], y[m])[0] for L in range(1, nL)])
    best = int(np.argmax(rs)) + 1; rb = float(rs.max())
    nullmax = []
    for i in range(NPERM):
        yp = rng.permutation(y[m])
        nullmax.append(max(stats.pearsonr(fit_pred(A[m][:, L, :], yp)[0], yp)[0] for L in range(1, nL, 6)))
    psel = (np.sum(np.array(nullmax) >= rb) + 1) / (NPERM + 1)
    res["per_construct"][c] = {"label": lab, "best_layer": best, "r_best": round(rb, 3), "sel_perm_p": round(float(psel), 3),
                               "r_layer1": round(float(rs[0]), 3), "n_layers_r_gt_.2": int((rs > .2).sum()),
                               "profile": [round(float(v), 3) for v in rs]}
    print(f"{lab:20s} best L{best:2d} r={rb:+.3f} sel-p={psel:.3f} | L1 r={rs[0]:+.3f} | layers>.2: {(rs>.2).sum()}/{nL-1}", flush=True)

Lsi = res["per_construct"]["si_mean"]["best_layer"]
X = A[:, Lsi, :]
preds = {}; dirs_dom = {}; dirs_ridge = {}
for c, lab in OUTC:
    y = Y[c]; m = np.isfinite(y)
    p, w = fit_pred(X[m], y[m]); preds[c] = (p, m); dirs_ridge[c] = w / np.linalg.norm(w); dirs_dom[c] = dom_dir(X[m], y[m])
names = [c for c, _ in OUTC]
cos_dom = np.array([[float(dirs_dom[a] @ dirs_dom[b]) for b in names] for a in names])
cos_rdg = np.array([[float(dirs_ridge[a] @ dirs_ridge[b]) for b in names] for a in names])
res["cos_diffmeans"] = cos_dom.round(3).tolist(); res["cos_ridge"] = cos_rdg.round(3).tolist(); res["names"] = names
print("\ncosine between diff-of-means directions (layer %d):" % Lsi)
print(pd.DataFrame(cos_dom, index=names, columns=names).round(2).to_string())
oc = pd.DataFrame({c: Y[c] for c in names}).corr().round(2)
res["outcome_corr"] = oc.values.tolist()
print("\nEMA outcome inter-correlations:"); print(oc.to_string())
# predicted-score inter-correlations (do the decoders recover distinct scores?)
pc_ = pd.DataFrame({c: preds[c][0] for c in names}).corr().round(2)
res["pred_corr"] = pc_.values.tolist()
print("\nDecoded-score inter-correlations:"); print(pc_.to_string())

def partial_r(x, y, Z):
    Z = np.column_stack([np.ones(len(x))] + list(Z))
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]; ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return stats.pearsonr(rx, ry)
psi, msi = preds["si_mean"]; ysi = Y["si_mean"]
r0 = stats.pearsonr(psi, ysi)
print(f"\nSI decode at L{Lsi}: r={r0[0]:+.3f} p={r0[1]:.4f}")
ctrl = {"na_mean_sum": Y["na_mean_sum"], "pa_mean_sum": Y["pa_mean_sum"],
        "raw_dict_rate": ema.loc[common, "real_risk_composite"].values.astype(float),
        "raw_na_rate": ema.loc[common, "real_negative_affect_rate"].values.astype(float),
        "log_n_messages": np.log1p(ema.loc[common, "real_n_messages"].values.astype(float)),
        "pred_NA_from_acts": preds["na_mean_sum"][0], "pred_PA_from_acts": preds["pa_mean_sum"][0]}
for cand in (os.path.join(AR, "multimodal_features.csv"), os.path.join(AR, "..", "multimodal_features.csv")):
    if os.path.exists(cand):
        mm = pd.read_csv(cand); idc = [c for c in mm.columns if c.lower() in ("pid", "id")][0]; mm = mm.set_index(idc)
        angc = [c for c in mm.columns if "anger" in c.lower()]
        if angc and all(p in mm.index for p in common):
            ctrl["raw_text_anger"] = mm.loc[common, angc[0]].values.astype(float); print("anger column:", angc[0])
        break
res["E8_partials"] = {"r0": round(float(r0[0]), 3), "layer": Lsi}
for k, v in ctrl.items():
    m = np.isfinite(v)
    pr = partial_r(psi[m], ysi[m], [v[m]])
    res["E8_partials"][k] = {"partial_r": round(float(pr[0]), 3), "p": float(f"{pr[1]:.3g}"), "ctrl_vs_si_r": round(float(stats.pearsonr(v[m], ysi[m])[0]), 3)}
    print(f"  SI decode | {k:20s}: partial r={pr[0]:+.3f} p={pr[1]:.4f}   (ctrl~SI r={stats.pearsonr(v[m], ysi[m])[0]:+.3f})")
allk = [k for k in ("na_mean_sum", "raw_dict_rate", "raw_na_rate", "log_n_messages", "raw_text_anger") if k in ctrl]
Zs = [ctrl[k] for k in allk]; m = np.all([np.isfinite(v) for v in Zs], axis=0)
pr = partial_r(psi[m], ysi[m], [v[m] for v in Zs])
res["E8_partials"]["ALL_" + "+".join(allk)] = {"partial_r": round(float(pr[0]), 3), "p": float(f"{pr[1]:.3g}")}
print(f"  SI decode | ALL({'+'.join(allk)}): partial r={pr[0]:+.3f} p={pr[1]:.4f}")
pna, _ = preds["na_mean_sum"]; prn = partial_r(pna, Y["na_mean_sum"], [ysi])
res["E8_partials"]["NA_decode_given_SI"] = {"partial_r": round(float(prn[0]), 3), "p": float(f"{prn[1]:.3g}")}
print(f"  NA decode | SI: partial r={prn[0]:+.3f} p={prn[1]:.4f}")
os.makedirs(OUT, exist_ok=True)
json.dump(res, open(os.path.join(OUT, f"construct_decomp_{FAM}.json"), "w"), indent=1)
print("saved", os.path.join(OUT, f"construct_decomp_{FAM}.json"))
