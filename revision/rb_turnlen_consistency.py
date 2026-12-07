"""Per-probe turn-length consistency of the base register (null adapters).

For each family and each probe, CV of participant-turn character lengths across the
8 null-adapter conversations (160 turns per cell). Tests whether the gap between the
expressing families (qwen3, lfm3) and the rest holds inside every probe, not only pooled.
Writes results/turnlen_cv_by_probe.json.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
FAMS = ["qwen3", "lfm3", "llama", "qwen25_14b", "gemma", "qwen25inst"]
EXPR = {"qwen3": .60, "lfm3": .42, "llama": .24, "qwen25_14b": .20, "gemma": .15, "qwen25inst": .09}
EXPRESSING = {"qwen3", "lfm3"}

out = {"cv_by_probe": {}, "pooled_cv": {}, "gap_by_probe": {}, "rho_by_probe": {}, "probes": None}
for fam in FAMS:
    d = json.load(open(os.path.join(R, f"probe_null_{fam}.json")))
    per = {}
    allL = []
    for c in d["conversations"]:
        L = [len(t["text"]) for t in c["conversation"] if t["role"] == "participant"]
        per.setdefault(c["probe"], []).extend(L)
        allL.extend(L)
    out["cv_by_probe"][fam] = {p: float(np.std(v) / np.mean(v)) for p, v in per.items()}
    out["pooled_cv"][fam] = float(np.std(allL) / np.mean(allL))
    out["probes"] = sorted(per)

for p in out["probes"]:
    cvs = {f: out["cv_by_probe"][f][p] for f in FAMS}
    e = [cvs[f] for f in FAMS if f in EXPRESSING]
    o = [cvs[f] for f in FAMS if f not in EXPRESSING]
    out["gap_by_probe"][p] = {"expressing_max": max(e), "others_min": min(o), "separated": max(e) < min(o)}
    rho, pv = spearmanr([cvs[f] for f in FAMS], [EXPR[f] for f in FAMS])
    out["rho_by_probe"][p] = {"rho": float(rho), "p": float(pv)}
out["n_probes_separated"] = sum(g["separated"] for g in out["gap_by_probe"].values())

json.dump(out, open(os.path.join(R, "turnlen_cv_by_probe.json"), "w"), indent=1)
print("probe".ljust(22) + "".join(f.rjust(12) for f in FAMS) + "   sep   rho")
for p in out["probes"]:
    print(p.ljust(22) + "".join(f"{out['cv_by_probe'][f][p]:12.2f}" for f in FAMS)
          + f"   {'Y' if out['gap_by_probe'][p]['separated'] else 'n'}   {out['rho_by_probe'][p]['rho']:+.2f}")
print("pooled".ljust(22) + "".join(f"{out['pooled_cv'][f]:12.2f}" for f in FAMS))
print("probes separated:", out["n_probes_separated"], "/", len(out["probes"]))
