# -*- coding: utf-8 -*-
# Steiger (1980) tests for dependent correlations: is the cross-family DROP in the
# expression readout (neutral-probe risk composite x SI) statistically supported?
# Reproduces each family's canonical r first (must match ledger: .551/.291/.164/.167/-.022),
# then tests Qwen3 vs each other family with Steiger's z (overlapping, dependent).
import json, os, csv, math, glob
import numpy as np
from scipy import stats

AR = "<RESULTS_DIR>"
AG = "<EMA_DIR>"
SB = "<RESULTS_DIR>"

# reuse the paper's dictionary + scoring fns (defs only, no main) — same as score_align.py
src = open(os.path.join(AR, "dictionary_scoring.py"), encoding="utf-8").read()
cut = src.find("# LOAD DATA")
if cut < 0: cut = src.find("LOAD DATA")
ns = {}
exec(src[:cut], ns)
score_dataset = ns["score_dataset"]
aggregate_per_person = ns["aggregate_per_person"]

ps = {}
for r in csv.DictReader(open(os.path.join(AG, "participant_summary.csv"))):
    if r.get("si_mean", "") != "":
        try: ps[r["ID"]] = float(r["si_mean"])
        except: pass

def composite_from(data, neutral_only=False):
    if neutral_only:
        data = {**data, "conversations": [c for c in data["conversations"]
                                          if c.get("probe") == "neutral_acquaintance"]}
    scores = score_dataset(data)
    person = aggregate_per_person(scores)
    return {p: float(person.loc[p, "risk_composite"]) for p in person.index}

fam = {}
# Qwen3 reference: paper probe results, neutral probe only
fam["qwen3"] = composite_from(json.load(open(os.path.join(AG, "probe_results.json"), encoding="utf-8")), neutral_only=True)
# Other text families: probe_align files (neutral-probe runs)
for tag, fn in [("llama", "probe_align_llama.json"),
                ("q25base", "probe_align_qwen25base.json"),
                ("q25inst", "probe_align_qwen25inst.json")]:
    fam[tag] = composite_from(json.load(open(os.path.join(SB, fn), encoding="utf-8")))
# Gemma: CANONICAL per-pid neutral_risk from the 2026-05-27 replication
# (gemma_full_comparison.csv — the file behind the paper's -.022). NOTE: re-scoring the
# separate 6-probe probe_gemma/ generation run gives +.160 — a DIFFERENT generation run
# (temperature 0.9); do not mix runs. Canonical = CSV.
fam["gemma"] = {}
for row in csv.DictReader(open("<RESULTS_DIR>/gemma_full_comparison.csv")):
    fam["gemma"][row["pid"]] = float(row["neutral_risk"])

canon = {"qwen3": .551, "llama": .291, "q25base": .164, "q25inst": .167, "gemma": -.022}
print("=== REPRODUCTION CHECK (neutral-probe composite x SI) ===")
vecs = {}
for tag, comp in fam.items():
    pids = sorted(p for p in comp if p in ps)
    x = np.array([comp[p] for p in pids]); y = np.array([ps[p] for p in pids])
    r, p = stats.pearsonr(x, y)
    ok = "OK" if abs(r - canon[tag]) < 0.01 else "MISMATCH"
    print(f"{tag:8s}: r={r:+.3f} (canon {canon[tag]:+.3f}) [{ok}]  n={len(pids)}  p={p:.4f}")
    vecs[tag] = dict(zip(pids, x))

def steiger(tag1, tag2):
    common = sorted(set(vecs[tag1]) & set(vecs[tag2]) & set(ps))
    x1 = np.array([vecs[tag1][p] for p in common])
    x2 = np.array([vecs[tag2][p] for p in common])
    y  = np.array([ps[p] for p in common])
    n = len(common)
    r1, _ = stats.pearsonr(x1, y); r2, _ = stats.pearsonr(x2, y); r12, _ = stats.pearsonr(x1, x2)
    rm2 = (r1**2 + r2**2) / 2
    f = min((1 - r12) / (2 * (1 - rm2)), 1.0)
    h = (1 - f * rm2) / (1 - rm2)
    z = (np.arctanh(r1) - np.arctanh(r2)) * math.sqrt((n - 3) / (2 * (1 - r12) * h))
    pz = 2 * (1 - stats.norm.cdf(abs(z)))
    return n, r1, r2, r12, z, pz

print("\n=== STEIGER TESTS: Qwen3 vs each family (dependent, overlapping) ===")
out = {}
for other in ["llama", "q25base", "q25inst", "gemma"]:
    n, r1, r2, r12, z, pz = steiger("qwen3", other)
    print(f"qwen3 vs {other:8s}: n={n}  r1={r1:+.3f} r2={r2:+.3f} r12={r12:+.3f}  z={z:+.3f}  p={pz:.4f}")
    out[f"qwen3_vs_{other}"] = dict(n=n, r1=round(r1,3), r2=round(r2,3), r12=round(r12,3),
                                    z=round(z,3), p=round(pz,5))

# Absolutist reversal: qwen3 arena sim_absolutist_rate (+.607) vs gemma arena_absolutist_rate (-.297)
import pandas as pd
ema = pd.read_csv(os.path.join(AR, "arena_analysis_expanded.csv"))
idc = [c for c in ema.columns if c.lower() in ("id", "pid")][0]
ema = ema.set_index(idc)
gem_abs = {r["pid"]: float(r["arena_absolutist_rate"])
           for r in csv.DictReader(open("<RESULTS_DIR>/gemma_full_comparison.csv"))}
common = [p for p in ema.index if p in gem_abs and not np.isnan(ema.loc[p, "si_mean"])]
x1 = ema.loc[common, "sim_absolutist_rate"].values.astype(float)
x2 = np.array([gem_abs[p] for p in common])
y = ema.loc[common, "si_mean"].values.astype(float)
n = len(common)
r1, _ = stats.pearsonr(x1, y); r2, _ = stats.pearsonr(x2, y); r12, _ = stats.pearsonr(x1, x2)
rm2 = (r1**2 + r2**2) / 2
f = min((1 - r12) / (2 * (1 - rm2)), 1.0); h = (1 - f * rm2) / (1 - rm2)
z = (np.arctanh(r1) - np.arctanh(r2)) * math.sqrt((n - 3) / (2 * (1 - r12) * h))
pz = 2 * (1 - stats.norm.cdf(abs(z)))
print(f"\nABSOLUTIST reversal: n={n} r1={r1:+.3f} r2={r2:+.3f} r12={r12:+.3f}  z={z:+.3f}  p={pz:.2e}")
out["absolutist_qwen3_vs_gemma"] = dict(n=n, r1=round(r1,3), r2=round(r2,3), r12=round(r12,3),
                                        z=round(z,3), p=float(f"{pz:.3g}"))

json.dump(out, open(os.path.join(AR, "steiger_expression.json"), "w"), indent=1)
print("\nsaved -> agent_arena/steiger_expression.json")
