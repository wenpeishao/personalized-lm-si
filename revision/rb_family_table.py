"""Assemble the per-family table for the revision from the result JSONs.

Expression = stable estimator (5-probe mean judge composite per person, averaged
over >= 2 generation runs) wherever such runs exist; otherwise the single neutral
run, flagged.  Every expression number is read from a results file, never typed.
Representation r (best layer, LOOCV, selection-corrected) comes from the audited
Table 1 values (RESULTS_LEDGER §21) and the edge-model postscripts; the source is
printed next to each value so the table can be re-audited.

Usage: python rb_family_table.py  -> results/family_table.md (+ .json)
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")

def load(name):
    with open(os.path.join(R, name)) as f:
        return json.load(f)

def dig(d, *keys):
    for k in keys:
        d = d[k]
    return d

# family -> params, checkpoint type, representation (r, source), expression spec
FAMILIES = [
    # name, params, type, repr r, repr source, expression getter, expr kind
    ("Qwen3-8B", "8B", "post-trained hybrid", 0.387, "Table 1 (ledger §21)",
     lambda: dig(load("expression_5probe_full_replicates.json"), "mean_of_4_5probe_r"), "5-probe, 4 runs"),
    ("Qwen2.5-7B-Base", "7B", "base", 0.271, "Table 1 (ledger §21)",
     lambda: dig(load("expression_5probe_q25base.json"), "r_meanAB"), "5-probe, 2 runs"),
    ("LFM3-1.7B-Base", "1.7B", "base", 0.289, "postscript 31 (lfm3_1t, 100 perms)",
     lambda: dig(load("expression_5probe_lfm3.json"), "r_meanAB"), "5-probe, 2 runs"),
    ("Qwen2.5-7B-Instruct", "7B", "instruct", 0.436, "Table 1 (ledger §21)",
     lambda: dig(load("expression_5probe_q25i_replicates.json"), "mean_of_3_5probe_r"), "5-probe, 3 runs"),
    ("Qwen2.5-14B-Instruct", "14B", "instruct", 0.369, "Table 1 (ledger §21)",
     lambda: dig(load("llmjudge_expression_14b.json"), "ALL5", "composite", "r")
        if "ALL5" in load("llmjudge_expression_14b.json") else None, "5-probe, 1 run"),
    ("Llama-3.1-8B-Instruct", "8B", "instruct", 0.346, "Table 1 (ledger §21)",
     lambda: dig(load("expression_5probe_llama_replicates.json"), "mean_of_3_5probe_r"), "5-probe, 3 runs"),
    ("Gemma-3n-E4B-it", "4B eff.", "instruct", 0.493, "Table 1 (ledger §21)",
     lambda: dig(load("expression_5probe_gemma.json"), "r_meanAB"), "5-probe, 2 runs"),
    ("Qwen3.5-4B-Base", "4B", "base", 0.439, "postscript E11 (lean, 111717)",
     lambda: dig(load("expression_5probe_q35_4b.json"), "r_meanAB"), "5-probe, 2 runs"),
    ("Qwen3.5-2B-Base", "2B", "base", 0.34, "edge-model note (2B decode)",
     lambda: dig(load("expression_5probe_q35_2b.json"), "r_meanAB"), "5-probe, 2 runs"),
]

# optional second-run merge for the edge models (postscript 63 output, if present)
def edge_rep2(fam):
    p = os.path.join(R, "expression_neutral_q35_rep2.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    key = {"Qwen3.5-4B-Base": "q35_4b", "Qwen3.5-2B-Base": "q35_2b"}.get(fam)
    return d.get(key)

rows, out = [], []
for name, params, kind, rr, rsrc, getter, ekind in FAMILIES:
    try:
        er = getter()
    except Exception as e:  # file or key missing
        er, ekind = None, f"{ekind} (missing: {e})"
    extra = edge_rep2(name) if ekind.startswith("neutral") else None
    if extra and "r_mean" in extra:
        er, ekind = extra["r_mean"], f"neutral, 2 runs (agreement {extra.get('agree', float('nan')):.2f})"
    rows.append(dict(family=name, params=params, checkpoint=kind, repr_r=rr, repr_src=rsrc,
                     expr_r=er, expr_kind=ekind))

fmt = lambda x: "n/a" if x is None else f"{x:.2f}"
out.append("| family | params | checkpoint | representation r (LOOCV, sel.-corrected) | expression r (judge composite vs EMA SI) | expression estimator |")
out.append("|---|---|---|---|---|---|")
for r in sorted(rows, key=lambda r: -(r["expr_r"] if r["expr_r"] is not None else -9)):
    out.append(f"| {r['family']} | {r['params']} | {r['checkpoint']} | {fmt(r['repr_r'])} ({r['repr_src']}) | {fmt(r['expr_r'])} | {r['expr_kind']} |")
out.append("")
out.append("Expression values are read from revision/results/*.json by rb_family_table.py; n = 64 persons with EMA SI.")
base = [r for r in rows if r["checkpoint"] == "base" and r["expr_r"] is not None]
inst = [r for r in rows if r["checkpoint"] == "instruct" and r["expr_r"] is not None]
out.append(f"Base checkpoints: {', '.join(f'{r['family']} {fmt(r['expr_r'])}' for r in base)}.")
out.append(f"Instruct checkpoints: {', '.join(f'{r['family']} {fmt(r['expr_r'])}' for r in inst)}.")
md = "\n".join(out)
open(os.path.join(R, "family_table.md"), "w", encoding="utf-8").write(md + "\n")
json.dump(rows, open(os.path.join(R, "family_table.json"), "w"), indent=1)
print(md)
