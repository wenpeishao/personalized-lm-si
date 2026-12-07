# -*- coding: utf-8 -*-
# Co-author request: report passive/active ideation, planning and desire in the results.
# The expression arm already breaks these out (Table 3); the representation arm had only
# ever been decoded for the SI composite. This decodes each SI sub-outcome from the same
# activations, at each family's best SI layer, matching the discriminant convention already
# used in repr_control_battery.py so the numbers are directly comparable.
import os, json, sys
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import LeaveOneOut
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")
SB = "<RESULTS_DIR>"
AR = "<RESULTS_DIR>"

FAMILIES = {  # npz, best SI layer (as reported in Appendix D.2 / Table 1)
    "Qwen3-8B":            ("agent_acts_layers_qwen3.npz",      1),
    "Llama-3.1-8B":        ("agent_acts_layers_llama.npz",     18),
    "Qwen2.5-7B-base":     ("agent_acts_layers_qwen25base.npz", 1),
    "Qwen2.5-7B-Instruct": ("agent_acts_layers_qwen25inst.npz", 1),
}
OUTCOMES = [("si_mean", "SI composite"), ("passive_si_mean", "Passive ideation"),
            ("active_si_mean", "Active ideation"), ("planning_mean", "Planning"),
            ("desire_mean", "Desire")]

ema = pd.read_csv(os.path.join(AR, "arena_analysis_expanded.csv"))
idc = [c for c in ema.columns if c.lower() in ("id", "pid")][0]
ema = ema[~ema["si_mean"].isna()].set_index(idc)

def loo_decode(X, y):
    pred = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        sc = StandardScaler().fit(X[tr])
        pc = PCA(n_components=20).fit(sc.transform(X[tr]))
        m = RidgeCV(alphas=[1, 10, 100, 1000, 10000]).fit(pc.transform(sc.transform(X[tr])), y[tr])
        pred[te] = m.predict(pc.transform(sc.transform(X[te])))
    return stats.pearsonr(pred, y)

out = {}
for fam, (npz, layer) in FAMILIES.items():
    path = os.path.join(SB, npz)
    if not os.path.exists(path):
        print(f"{fam}: npz missing, skipped"); continue
    z = np.load(path, allow_pickle=True)
    pids = [str(p) for p in z["pids"]]
    idx = {p: i for i, p in enumerate(pids)}
    common = [p for p in ema.index if p in idx]
    A = z["acts"][[idx[p] for p in common], layer, :]
    out[fam] = {"best_si_layer": layer, "n": len(common)}
    print(f"\n=== {fam} (layer {layer}, n={len(common)}) ===")
    for col, label in OUTCOMES:
        y = ema.loc[common, col].values.astype(float)
        m = ~np.isnan(y)
        r, p = loo_decode(A[m], y[m])
        out[fam][col] = dict(r=round(float(r), 3), p=float(f"{p:.3g}"), n=int(m.sum()))
        star = "**" if p < .01 else ("*" if p < .05 else "")
        print(f"  {label:18s} r={r:+.3f} p={p:.3f} {star}")

json.dump(out, open(os.path.join(AR, "repr_si_suboutcomes.json"), "w"), indent=1)
print("\nsaved -> agent_arena/repr_si_suboutcomes.json")
