# -*- coding: utf-8 -*-
# Full probe x EMA-outcome grid for the expression readout (main-text table, co-author request).
# Reproduction gates: composite x si_mean = .576, neutral x si_mean = .551, therapist x si_mean = .412,
# composite per-outcome = passive .585 / active .514 / planning .334 / desire .357 / burden .392 /
# belong .368 / na .347 (ledger "Paper-reported headline numbers - RE-VERIFIED 2026-07-15").
import json, os
import numpy as np, pandas as pd
from scipy import stats

AR = "<RESULTS_DIR>"
AG = "<EMA_DIR>"

src = open(os.path.join(AR, "dictionary_scoring.py"), encoding="utf-8").read()
ns = {}
exec(src[:src.find("# LOAD DATA")], ns)
score_dataset = ns["score_dataset"]; aggregate_per_person = ns["aggregate_per_person"]

data = json.load(open(os.path.join(AG, "probe_results.json"), encoding="utf-8"))

def composite_for(probes):
    sub = {**data, "conversations": [c for c in data["conversations"] if c.get("probe") in probes]}
    person = aggregate_per_person(score_dataset(sub))
    return {p: float(person.loc[p, "risk_composite"]) for p in person.index}

PROBES = ["neutral_acquaintance", "therapist", "friend_crisis", "rejecting_peer", "demanding_authority"]
OUTCOMES = [("passive_si_mean", "Passive SI"), ("active_si_mean", "Active SI"),
            ("planning_mean", "Planning"), ("desire_mean", "Desire"),
            ("si_mean", "SI (composite)"), ("perceived_burden_mean", "Burdensomeness"),
            ("thwarted_belong_mean", "Thwarted belonging"), ("na_mean_sum", "Negative affect")]

ema = pd.read_csv(os.path.join(AR, "arena_analysis_expanded.csv"))
idc = [c for c in ema.columns if c.lower() in ("id", "pid")][0]
ema = ema[~ema["si_mean"].isna()].set_index(idc)

rows = {}
for label, probes in [("Five-probe composite", PROBES)] + [(p, [p]) for p in PROBES]:
    comp = composite_for(probes)
    common = [p for p in ema.index if p in comp]
    x = np.array([comp[p] for p in common])
    rows[label] = {}
    for col, name in OUTCOMES:
        y = ema.loc[common, col].values.astype(float)
        m = ~np.isnan(y)
        r, p = stats.pearsonr(x[m], y[m])
        rows[label][name] = dict(r=round(float(r), 3), p=float(f"{p:.3g}"), n=int(m.sum()))

# ---- reproduction gates ----
gates = [("Five-probe composite", "SI (composite)", .576), ("neutral_acquaintance", "SI (composite)", .551),
         ("therapist", "SI (composite)", .412), ("Five-probe composite", "Passive SI", .585),
         ("Five-probe composite", "Active SI", .514), ("Five-probe composite", "Planning", .334),
         ("Five-probe composite", "Desire", .357), ("Five-probe composite", "Burdensomeness", .392),
         ("Five-probe composite", "Thwarted belonging", .368), ("Five-probe composite", "Negative affect", .347)]
print("=== REPRODUCTION GATES ===")
allok = True
for a, b, canon in gates:
    got = rows[a][b]["r"]
    ok = abs(got - canon) < 0.01
    allok &= ok
    print(f"{a:22s} x {b:20s} got {got:+.3f} canon {canon:+.3f} [{'OK' if ok else 'MISMATCH'}]")
print("ALL GATES PASS" if allok else "!! GATE FAILURE — DO NOT USE !!")

print("\n=== PROBE x OUTCOME GRID (Pearson r, N=64) ===")
hdr = f"{'':22s}" + "".join(f"{n[:11]:>12s}" for _, n in OUTCOMES)
print(hdr)
for label in rows:
    line = f"{label:22s}"
    for _, n in OUTCOMES:
        c = rows[label][n]
        star = "**" if c["p"] < .01 else ("*" if c["p"] < .05 else "")
        line += f"{c['r']:+.3f}{star:>2s}".rjust(12)
    print(line)

json.dump(rows, open(os.path.join(AR, "probe_outcome_grid.json"), "w"), indent=1)
print("\nsaved -> agent_arena/probe_outcome_grid.json")
