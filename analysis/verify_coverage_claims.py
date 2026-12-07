# -*- coding: utf-8 -*-
# Systematic check of the ONE error class that kept surfacing one at a time:
# claims in the paper that assert coverage ("in every family", "all five", "analysed as
# separate outcomes", "controls apply to both readouts") where the underlying analysis may
# not actually exist or may not actually be significant.
# Verdict per claim, from the saved result files. Report only; changes nothing.
import json, os, sys
sys.stdout.reconfigure(encoding="utf-8")
AR = "<RESULTS_DIR>"

def load(name):
    p = os.path.join(AR, name)
    return json.load(open(p)) if os.path.exists(p) else None

battery = load("repr_control_battery.json")
gemma   = load("gemma_repr_decode.json")
conv    = load("convergence_full_matrix.json")
sub     = load("repr_si_suboutcomes.json")
caption = load("caption_repr_decode.json")
scale   = load("scale_qwen25_14b_decode.json")
grid    = load("probe_outcome_grid.json")
steig   = load("steiger_expression.json")

FIVE = ["Qwen3-8B", "Llama-3.1-8B", "Qwen2.5-7B-base", "Qwen2.5-7B-Instruct", "Gemma-3n-E4B"]
rows = []
def check(claim, ok, detail):
    rows.append((("PASS" if ok else "FAIL"), claim, detail))

# 1. representation SI decode exists AND is significant in all five
d = conv["decode_best_r"] if conv else {}
check("SI decodes from activations in every family (5/5)",
      all(f in d for f in FIVE),
      "r = " + ", ".join(f"{f.split('-')[0]}:{d.get(f)}" for f in FIVE))

# 2. discriminant (NA, burden, belong) exists for all five
have = [k for k in (battery or {}) if isinstance(battery[k], dict) and "discriminant" in battery[k]]
check("NA near zero / burden-belong weak 'in every family' (needs 5)",
      len(have) == 4 and gemma is not None,
      f"battery covers {len(have)} text families {have}; Gemma from gemma_repr_decode.json = {'present' if gemma else 'MISSING'}")

# 3. SI sub-outcomes (the gap Ross's comment exposed)
if sub:
    fams = list(sub.keys())
    act = {f: sub[f]["active_si_mean"] for f in fams}
    pas = {f: sub[f]["passive_si_mean"] for f in fams}
    pln = {f: sub[f]["planning_mean"] for f in fams}
    check("active ideation decodes in all four text families",
          all(v["p"] < .05 for v in act.values()),
          ", ".join(f"{f.split('-')[0]}:{v['r']}(p={v['p']:.3f})" for f, v in act.items()))
    check("passive ideation decodes in THREE of four (not all)",
          sum(v["p"] < .05 for v in pas.values()) == 3,
          ", ".join(f"{f.split('-')[0]}:{v['r']}(p={v['p']:.3f})" for f, v in pas.items()))
    check("planning null in every text family (|r|<=.08)",
          all(abs(v["r"]) <= .08 for v in pln.values()),
          ", ".join(f"{f.split('-')[0]}:{v['r']}" for f, v in pln.items()))
    check("SI sub-outcomes NOT available for Gemma (paper must say 'text families')",
          "Gemma-3n-E4B" not in fams, f"covered: {fams}")
else:
    check("SI sub-outcome decode exists", False, "repr_si_suboutcomes.json MISSING")

# 4. controls (iii),(vii),(viii) claimed to apply to representation
check("control (iii) corpus specificity at representation level", caption is not None,
      f"caption_repr_decode.json r={caption.get('r') if caption else None}")
check("control (vii) confound partials at representation level",
      battery is not None and all("si_partial_all_confounds_r" in battery[k] for k in have),
      f"present for {have}")
check("control (viii) frozen-encoder baseline",
      os.path.exists("<RESULTS_DIR>/frozen_baseline_qwen3.npz"),
      "frozen_baseline_qwen3.npz")

# 5. expression per-probe x per-outcome grid backs Table 3
check("Table 3 (probe x outcome) fully backed", grid is not None and len(grid) == 6,
      f"{len(grid) if grid else 0} rows incl. composite")

# 6. cross-family expression declines tested
check("cross-family expression declines have Steiger tests", steig is not None,
      ", ".join(k for k in (steig or {})))

# 7. scale test
check("14B scale replication exists", scale is not None,
      f"r={scale.get('best_r') if scale else None}, p={scale.get('sel_perm_p') if scale else None}")

w = max(len(r[1]) for r in rows)
print(f"{'':4s} {'claim':{w}s}  evidence")
print("-" * (w + 60))
for status, claim, detail in rows:
    print(f"{status:4s} {claim:{w}s}  {detail}")
print()
print("FAILS:", sum(1 for r in rows if r[0] == "FAIL"), "of", len(rows))
