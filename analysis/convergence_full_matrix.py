# -*- coding: utf-8 -*-
# Full pairwise cross-architecture convergence matrix.
# Extends probe_universality.py (Qwen3<->Llama only) to ALL pairs among the
# text families (Qwen3, Llama, Qwen2.5-base, Qwen2.5-inst) + Gemma-3n.
# Per family: pick best decoding layer (LOOCV ridge), compute diff-of-means
# direction per-person scores (LOOCV), then correlate scores across every pair.
import numpy as np, csv, os, json
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneOut

SB = "<RESULTS_DIR>"
FILES = {
    "Qwen3-8B":            "agent_acts_layers_qwen3.npz",
    "Llama-3.1-8B":        "agent_acts_layers_llama.npz",
    "Qwen2.5-7B-base":     "agent_acts_layers_qwen25base.npz",
    "Qwen2.5-7B-Instruct": "agent_acts_layers_qwen25inst.npz",
    "Gemma-3n-E4B":        "gemma_perlayer.npz",
}
ps = {r['ID']: float(r['si_mean']) for r in csv.DictReader(open("<RESULTS_DIR>/participant_summary.csv"))
      if r.get('si_mean', '') != ''}

def load_family(fn):
    d = np.load(os.path.join(SB, fn), allow_pickle=True)
    pids = list(d['pids'])
    if 'acts' in d:
        acts = d['acts']  # [n, layers, hidden]
    else:
        # gemma per-layer format: keys layer_0..layer_L each [n, hidden]
        lk = sorted([k for k in d.keys() if k.startswith('layer_')], key=lambda s: int(s.split('_')[1]))
        acts = np.stack([d[k] for k in lk], axis=1)
    return pids, acts

fam = {name: load_family(fn) for name, fn in FILES.items()}
for name, (pids, acts) in fam.items():
    print(f"{name:22s} n={len(pids):3d} layers={acts.shape[1]:3d} hidden={acts.shape[2]}")

def loo_decode_y(X, yy):
    pred = np.zeros(len(yy))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); pca = PCA(min(20, len(tr)-1)).fit(sc.transform(X[tr]))
        m = RidgeCV(alphas=[1,10,100,1000,10000]).fit(pca.transform(sc.transform(X[tr])), yy[tr])
        pred[te] = m.predict(pca.transform(sc.transform(X[te])))
    return pred

def best_layer(A, y):
    rs = [stats.pearsonr(loo_decode_y(A[:,Ld,:], y), y)[0] for Ld in range(A.shape[1])]
    b = int(np.argmax(rs)); return b, rs[b]

def loo_dir_score(X, y):
    med = np.median(y); s = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr]); Xtr = sc.transform(X[tr]); Xte = sc.transform(X[te])
        d = Xtr[y[tr] > med].mean(0) - Xtr[y[tr] <= med].mean(0); d /= np.linalg.norm(d)
        s[te] = Xte @ d
    return s

# per-family best layer + direction scores, on each family's own EMA-matched sample
scores = {}; blayer = {}; bdecode = {}
for name, (pids, acts) in fam.items():
    common = [p for p in pids if p in ps]
    idx = [pids.index(p) for p in common]; y = np.array([ps[p] for p in common])
    A = acts[idx]
    b, r = best_layer(A, y); blayer[name] = (b, r, common)
    scores[name] = dict(zip(common, loo_dir_score(A[:, b, :], y)))
    bdecode[name] = r
    print(f"[decode] {name:22s} best layer {b:3d}  LOOCV r={r:+.3f}  (n={len(common)})")

def partial(a, b, c):
    ra = a - np.polyval(np.polyfit(c, a, 1), c); rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return stats.pearsonr(ra, rb)[0]

names = list(FILES.keys())
print("\n=== FULL PAIRWISE CONVERGENCE (direction-score r ; [partial-SI] below diag) ===")
hdr = "".join(f"{n[:10]:>12s}" for n in names)
print(f"{'':22s}{hdr}")
mat = {}
for i, a in enumerate(names):
    row = ""
    for j, b in enumerate(names):
        if a == b:
            row += f"{'--':>12s}"; continue
        common = [p for p in scores[a] if p in scores[b] and p in ps]
        xa = np.array([scores[a][p] for p in common]); xb = np.array([scores[b][p] for p in common])
        y = np.array([ps[p] for p in common])
        r = stats.pearsonr(xa, xb)[0]; rp = partial(xa, xb, y)
        mat[f"{a}|{b}"] = {"r": round(float(r), 3), "partial_si": round(float(rp), 3), "n": len(common)}
        row += f"{r:+.3f}".rjust(12) if j > i else f"[{rp:+.2f}]".rjust(12)
    print(f"{a:22s}{row}")

# summary: 4-family (text) pairwise stats, excluding Gemma
text = names[:4]
pairs = [(a, b) for i, a in enumerate(text) for b in text[i+1:]]
rr = [mat[f"{a}|{b}"]["r"] for a, b in pairs]
print(f"\nText-family (4) all {len(pairs)} pairs: r range [{min(rr):.3f}, {max(rr):.3f}], mean {np.mean(rr):.3f}")
qanch = [mat[f"Qwen3-8B|{b}"]["r"] for b in text[1:]]
nonq = [mat[f"{a}|{b}"]["r"] for a, b in pairs if a != "Qwen3-8B" and b != "Qwen3-8B"]
print(f"  Qwen3-anchored pairs: {[round(x,3) for x in qanch]}  mean {np.mean(qanch):.3f}")
print(f"  non-Qwen3 pairs     : {[round(x,3) for x in nonq]}  mean {np.mean(nonq):.3f}")

out = {"decode_best_r": {k: round(v,3) for k,v in bdecode.items()},
       "best_layer": {k: blayer[k][0] for k in blayer},
       "pairwise": mat,
       "text4_range": [round(min(rr),3), round(max(rr),3)], "text4_mean": round(float(np.mean(rr)),3),
       "qwen3_anchored_mean": round(float(np.mean(qanch)),3), "nonqwen3_mean": round(float(np.mean(nonq)),3)}
json.dump(out, open("<RESULTS_DIR>/convergence_full_matrix.json", "w"), indent=2)
print("\nsaved -> agent_arena/convergence_full_matrix.json")
