"""H2: where along depth does the adapter's dW norm sit, per family? gram[L] holds the n x n Gram(s) of per-person dW_L,
so diag = ||dW_L||^2 per person. Report the mean norm profile by relative depth and the late-third share."""
import json, numpy as np
paths = {"qwen3": "<WORK>/agent/arena/revision_weightspace_qwen3.npz",
         "llama": "<WORK>/agent/arena/revision/out_wspace/weightspace_llama.npz",
         "qwen25inst": "<WORK>/agent/arena/revision/out_wspace/weightspace_qwen25inst.npz",
         "qwen25_14b": "<WORK>/agent/arena/revision/weightspace_qwen25_14b.npz",
         "gemma": "<WORK>/agent/arena/revision/weightspace_gemma.npz",
         "lfm3": "<WORK>/agent/arena/revision/weightspace_lfm3.npz"}
def diag_sum(g):
    g = np.asarray(g, dtype=np.float64)
    while g.ndim > 2: g = g.sum(axis=0)
    return np.diag(g)
out = {}
for fam, p in paths.items():
    d = np.load(p, allow_pickle=True); gram = d["gram"]; nL = gram.shape[0]
    print(fam, "gram shape", gram.shape, flush=True)
    prof = np.array([np.sqrt(np.mean(diag_sum(gram[L]))) for L in range(nL)])
    rel = prof / prof.sum(); third = nL // 3
    out[fam] = {"n_layers": nL, "early_share": float(rel[:third].sum()), "mid_share": float(rel[third:2*third].sum()), "late_share": float(rel[2*third:].sum()),
                "argmax_rel_depth": float(np.argmax(prof) / max(nL - 1, 1)), "profile_norm": [round(float(v), 4) for v in rel]}
    print(f"{fam:11s} L={nL:2d} early/mid/late share = {rel[:third].sum():.2f}/{rel[third:2*third].sum():.2f}/{rel[2*third:].sum():.2f}  peak at rel depth {np.argmax(prof)/max(nL-1,1):.2f}", flush=True)
json.dump(out, open("<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/dw_depth_share.json", "w"), indent=1); print("saved")
