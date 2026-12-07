"""Dose-response view of decoding constraints: realised mean reply length (constrained /
unconstrained) against the constrained-run r, per family and run, from
length_vs_si_by_family.json (+ the Qwen3 cap files). -> results/floor_dose.md
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
J = lambda n: json.load(open(os.path.join(R, n)))
lv = J("length_vs_si_by_family.json"); lv.update({k: v for k, v in J("llama_length_vs_si.json").items() if k in ("fixedlen", "floor", "identity", "e12_llama_unpinned")})
# family -> (unconstrained key in lv, [(label, constrained key)])
RUNS = {
 "Qwen3-8B": ("qwen3_e12", [("min 30 (run 1)", "qwen3_floor"), ("max 60 (run 1)", "qwen3_cap60"), ("no minimum / max 600", "qwen3_cap600")]),
 "Llama-3.1-8B-Instruct": ("llama_e12", [("min 30 + max 60 (run 1)", "fixedlen"), ("min 30 (floor only)", "floor"), ("none (identity control)", "identity"), ("no minimum / max 600", "llama_cap600")]),
 "Qwen2.5-7B-Base": ("qwen25base_e12", [("min 30", "q25base_floor"), ("min 233", "q25base_floor233"), ("no minimum / max 600", "q25base_cap600")]),
 "Qwen2.5-7B-Instruct": ("qwen25inst_e12", [("min 30", "q25inst_floor"), ("min 80", "q25inst_floor80"), ("no minimum / max 600", "q25inst_cap600")]),
 "LFM3-1.7B-Base": (None, [("min 30", "lfm3_floor"), ("min 389 / max 600", "lfm3_floor389"), ("min 200 = max 200", "lfm3_floor200"), ("no minimum / max 600", "lfm3_cap600")]),
 "Gemma-3n-E4B-it": ("gemma_e12", [("min 135 / max 400", "gemma_floor135")]),
 "Qwen3.5-4B-Base": (None, [("min 30", "q35_4b_floor")]),
 "Qwen3.5-2B-Base": (None, [("min 30", "q35_2b_floor")]),
}
# unconstrained mean lengths for families without an e12 row (from the 5-probe files' length means)
UNC_LEN = {"LFM3-1.7B-Base": J("length_partial_5probe_lfm3_q25base.json")["lfm3_5probe_2runs"]["mean_len"],
           "Qwen3.5-4B-Base": J("expression_5probe_q35_4b.json")["mean_len"], "Qwen3.5-2B-Base": J("expression_5probe_q35_2b.json")["mean_len"]}
UNC_R = {r["family"]: r["expr_r"] for r in J("family_table.json")}
out = ["| family | constraint | realised mean reply (chars) | ratio to unconstrained | constrained r | unconstrained stable r |", "|---|---|---|---|---|---|"]
for fam, (uk, runs) in RUNS.items():
    base_len = lv[uk]["mean_len"] if uk else UNC_LEN[fam]
    for label, key in runs:
        if key not in lv: out.append(f"| {fam} | {label} | pending | | | {UNC_R.get(fam, float('nan')):.2f} |"); continue
        d = lv[key]; out.append(f"| {fam} | {label} | {d['mean_len']:.0f} | {d['mean_len']/base_len:.2f} | {d['r_comp_si']:.2f} | {UNC_R.get(fam, float('nan')):.2f} |")
out.append(""); out.append("Ratio = constrained mean reply length / unconstrained mean reply length (same family, neutral probe unless noted). Qwen3 multi-run constrained means: floor .48 (two runs), cap .49 (three runs); Qwen2.5-7B base cap-lifted two runs .42 / .19, mean .39, agreement .18; LFM3 cap-lifted two runs %.2f / %.2f, mean %.2f, agreement %.2f; LFM3 forced-min two runs .13 / .23, mean .21; Qwen3-8B cap-lifted two runs %.2f / %.2f, mean %.2f, agreement %.2f." % (tuple(J("expression_cap600_lfm3_2run.json")[k] for k in ("r_run1","r_run2","r_mean","agree")) + tuple(J("expression_cap600_qwen3_2run.json")[k] for k in ("r_run1","r_run2","r_mean","agree"))))
md = "\n".join(out); open(os.path.join(R, "floor_dose.md"), "w", encoding="utf-8").write(md + "\n"); print(md.encode("ascii", "replace").decode())
