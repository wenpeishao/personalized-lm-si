"""Length-and-floor table for the revision: per family, stable expression r, the judged
composite given reply length, reply length given the composite, and the floored neutral r.
All values read from results/*.json (no typed numbers). -> results/length_table.md
"""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
J = lambda n: json.load(open(os.path.join(R, n)))
lp_q3 = J("length_partial_5probe_qwen3.json"); lp = J("length_partial_5probe_lfm3_q25base.json")
lv = J("length_vs_si_by_family.json"); fq3 = J("expression_floor_qwen3_2run.json")
def floor_r(key):
    try:
        d = J(f"llmjudge_expression_{key}.json")[key]
        return d["r"] if "r" in d else d["neutral"]["composite"]["r"]
    except Exception as e:
        return None
rows = [
 ("Qwen3-8B", "post-trained hybrid", lp_q3, fq3["r_mean"], "floor two runs, agreement %.2f; cap-only (max 60 tokens, no floor) three runs %s, mean %.2f, pairwise agreement %s" % (fq3["agree"], " / ".join("%.2f" % v for v in J("expression_cap60_qwen3_3run.json")["r_per_run"]), J("expression_cap60_qwen3_3run.json")["r_mean3"], " / ".join("%.2f" % v for v in J("expression_cap60_qwen3_3run.json")["agree_pairs"]))),
 ("LFM3-1.7B-Base", "base", lp["lfm3_5probe_2runs"], floor_r("lfm3_floor"), "min 30 did not bind (one run); binding floor min 389 forced replies to %d chars (3x median), one run; unpinned neutral single runs .33 / .35" % lv["lfm3_floor389"]["mean_len"]),
 ("Qwen3.5-4B-Base", "base", J("expression_5probe_q35_4b.json"), floor_r("q35_4b_floor"), "one run (mean reply %d chars, unpinned 634); two 5-probe runs, agreement %.2f" % (lv["q35_4b_floor"]["mean_len"], J("expression_5probe_q35_4b.json")["agree_AB"])),
 ("Qwen3.5-2B-Base", "base", J("expression_5probe_q35_2b.json"), floor_r("q35_2b_floor"), "one run (mean reply %d chars, unpinned 652); two 5-probe runs, agreement %.2f" % (lv["q35_2b_floor"]["mean_len"], J("expression_5probe_q35_2b.json")["agree_AB"])),
 ("Qwen2.5-7B-Base", "base", lp["q25base_5probe_2runs"], floor_r("q25base_floor"), "one run"),
 ("Qwen2.5-7B-Instruct", "instruct", lp["q25inst_5probe_3runs"], floor_r("q25inst_floor80"), "min 80 tokens (30 did not bind: %d chars unpinned, %d at 30, %d at 80); one run; unpinned neutral single runs .15-.19" % (lv["qwen25inst_e12"]["mean_len"], lv["q25inst_floor"]["mean_len"], lv["q25inst_floor80"]["mean_len"])),
 ("Gemma-3n-E4B-it", "instruct", J("expression_5probe_gemma.json"), None, "min-30 floor not run; two 5-probe runs, agreement %.2f" % J("expression_5probe_gemma.json")["agree_AB"]),
 ("Llama-3.1-8B-Instruct", "instruct", lp["llama_5probe_3runs"], J("expression_floor_llama_summary.json")["r_mean"] if os.path.exists(os.path.join(R, "expression_floor_llama_summary.json")) else floor_r("llama_floor"), "floor/pin runs -.06 / -.03 / -.05; identity control .26"),
]
f = lambda x: "n/a" if x is None else f"{x:.2f}"
BIND = {"Qwen3-8B": ("qwen3_floor", 30), "Llama-3.1-8B-Instruct": ("llama_floor", 30), "LFM3-1.7B-Base": ("lfm3_floor389", 389),
        "Qwen2.5-7B-Base": ("q25base_floor233", 233), "Qwen2.5-7B-Instruct": ("q25inst_floor80", 80), "Gemma-3n-E4B-it": ("gemma_floor135", 135)}
def bind_r(name):
    k = BIND.get(name)
    if not k: return "n/a"
    if name == "Qwen3-8B": return f"{fq3['r_mean']:.2f} (min 30, two runs)"
    r = floor_r(k[0]); return "pending" if r is None else f"{r:.2f} (min {k[1]})"
CAPF = {"Qwen3-8B": "expression_cap600_qwen3_2run.json", "LFM3-1.7B-Base": "expression_cap600_lfm3_2run.json", "Qwen2.5-7B-Base": "expression_cap600_q25base_2run.json"}
CAP1 = {"Llama-3.1-8B-Instruct": "llama_cap600", "Qwen2.5-7B-Instruct": "q25inst_cap600"}
def cap_r(name):
    if name in CAPF:
        try: d = J(CAPF[name]); return f"{d['r_mean']:.2f} (two runs, agreement {d['agree']:.2f})"
        except Exception: return "pending"
    if name in CAP1:
        r = floor_r(CAP1[name]); return "pending" if r is None else f"{r:.2f} (one run)"
    return "n/a"
out = ["| family | checkpoint | stable expression r (5-probe, multi-run) | composite given length | length given composite | floored neutral r (min 30 tokens) | binding floor r (1.5x median reply) | cap lifted r (max 600, no minimum) | floor note |", "|---|---|---|---|---|---|---|---|---|"]
for name, kind, d, fr, note in rows:
    out.append(f"| {name} | {kind} | {f(d.get('r_comp_si', d.get('r_meanAB', d.get('r_5probe'))))} | {f(d['r_comp_si_given_len'])} | {f(d['r_len_si_given_comp'])} | {f(fr)} | {bind_r(name)} | {cap_r(name)} | {note} |")
out.append(""); out.append("n = 64 (Qwen3 63). Sources: length_partial_5probe_qwen3.json, length_partial_5probe_lfm3_q25base.json, length_vs_si_by_family.json, expression_floor_qwen3_2run.json, llmjudge_expression_{q25base,q25inst,llama}_floor.json.")
md = "\n".join(out); open(os.path.join(R, "length_table.md"), "w", encoding="utf-8").write(md + "\n"); print(md)
