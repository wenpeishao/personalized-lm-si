# -*- coding: utf-8 -*-
# Scale test: representation decode of SI from Qwen2.5-14B-Instruct per-person adapters,
# compared to the Qwen2.5-7B-Instruct decode (r=.436). Same protocol as the main readout:
# per-layer mean-pooled activations -> StandardScaler -> PCA(20) -> RidgeCV -> LOOCV,
# best layer selected post hoc with a selection-corrected (max-over-layers) permutation test.
import numpy as np, csv, os, sys, json
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

SB = "<RESULTS_DIR>"
NPZ = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SB, "agent_acts_layers_qwen25_14b.npz")
d = np.load(NPZ, allow_pickle=True)
pids = list(d['pids']); acts = d['acts']  # [n, layers, hidden]
ps = {r['ID']: float(r['si_mean']) for r in csv.DictReader(open("<RESULTS_DIR>/participant_summary.csv"))
      if r.get('si_mean', '') != ''}
common = [p for p in pids if p in ps]
idx = [pids.index(p) for p in common]; y = np.array([ps[p] for p in common]); A = acts[idx]
print(f"Qwen2.5-14B-Instruct: n_adapters={len(pids)}  n_with_EMA={len(common)}  layers={A.shape[1]}  hidden={A.shape[2]}")

def loo(X, yy):
    pred = np.zeros(len(yy))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); pca = PCA(min(20, len(tr)-1)).fit(sc.transform(X[tr]))
        m = RidgeCV(alphas=[1,10,100,1000,10000]).fit(pca.transform(sc.transform(X[tr])), yy[tr])
        pred[te] = m.predict(pca.transform(sc.transform(X[te])))
    return pred

rs = np.array([stats.pearsonr(loo(A[:,L,:], y), y)[0] for L in range(A.shape[1])])
best = int(np.argmax(rs)); best_r = float(rs[best])
print(f"best layer {best}/{A.shape[1]-1}  LOOCV r={best_r:+.4f}")

# selection-corrected permutation: null = max-over-layers decode r under label permutation
rng = np.random.RandomState(0); NP = 500; nullmax = np.zeros(NP)
for i in range(NP):
    yp = rng.permutation(y)
    nullmax[i] = max(stats.pearsonr(loo(A[:,L,:], yp), yp)[0] for L in range(A.shape[1]))
p_sel = (np.sum(nullmax >= best_r) + 1) / (NP + 1)
# Fisher z 95% CI
z = np.arctanh(best_r); se = 1/np.sqrt(len(y)-3); lo, hi = np.tanh(z-1.96*se), np.tanh(z+1.96*se)
print(f"selection-corrected perm p={p_sel:.4f}  Fisher95=[{lo:+.3f},{hi:+.3f}]")

out = {"model": "Qwen2.5-14B-Instruct", "n": len(common), "best_layer": best, "n_layers": int(A.shape[1]),
       "best_r": round(best_r,4), "sel_perm_p": round(float(p_sel),4), "fisher95": [round(float(lo),3), round(float(hi),3)],
       "compare_7B_instruct": 0.436, "per_layer_r": [round(float(x),4) for x in rs]}
json.dump(out, open("<RESULTS_DIR>/scale_qwen25_14b_decode.json", "w"), indent=2)
print("\n=== SCALE COMPARISON (Qwen2.5 family, representation decode of SI) ===")
print(f"  Qwen2.5-7B-Instruct : r=.436")
print(f"  Qwen2.5-14B-Instruct: r={best_r:+.3f}  (p={p_sel:.3f})")
print(f"  -> scale effect: {'stronger' if best_r>0.436 else 'weaker' if best_r<0.436 else 'flat'} with 2x parameters")
print("saved -> agent_arena/scale_qwen25_14b_decode.json")
