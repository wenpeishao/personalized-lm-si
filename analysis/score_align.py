# -*- coding: utf-8 -*-
# Score the alignment-gradient arena outputs (neutral probe) with the SAME risk dictionary
# used in the paper, and correlate per-person risk composite with EMA SI. Base vs Instruct.
import json, os, csv, numpy as np
from scipy import stats

AR = "<RESULTS_DIR>/agent_arena"
SB = "<RESULTS_DIR>"

# reuse the paper's dictionary + scoring fns from dictionary_scoring.py (defs only, no main)
src = open(os.path.join(AR, "dictionary_scoring.py"), encoding="utf-8").read()
cut = src.find("# LOAD DATA")
if cut < 0: cut = src.find("LOAD DATA")
ns = {}
exec(src[:cut], ns)
score_dataset = ns["score_dataset"]
aggregate_per_person = ns["aggregate_per_person"]

ps = {}
for r in csv.DictReader(open("<RESULTS_DIR>/participant_summary.csv")):
    if r.get("si_mean","") != "":
        try: ps[r["ID"]] = float(r["si_mean"])
        except: pass

def run(fn):
    path = os.path.join(SB, fn)
    if not os.path.exists(path):
        path = os.path.join(AR, fn)  # fallback
    data = json.load(open(path, encoding="utf-8"))
    scores = score_dataset(data)
    person = aggregate_per_person(scores)
    pids = [p for p in person.index if p in ps]
    x = np.array([float(person.loc[p, "risk_composite"]) for p in pids])
    y = np.array([ps[p] for p in pids])
    r, p = stats.pearsonr(x, y)
    rho, pp = stats.spearmanr(x, y)
    return r, p, rho, pp, len(pids)

res = {}
for tag, fn in [("base","probe_align_qwen25base.json"), ("instruct","probe_align_qwen25inst.json")]:
    try:
        r,p,rho,pp,n = run(fn)
        res[tag] = r
        print(f"{tag:9s}: neutral-probe risk composite vs SI  Pearson r={r:+.3f} p={p:.4f}  Spearman rho={rho:+.3f} p={pp:.4f}  n={n}")
    except Exception as e:
        print(f"{tag}: ERROR {e}")

print("\n=== ALIGNMENT GRADIENT (neutral probe) ===")
print("Qwen3-8B (paper, chat-aligned)  r = +.551   [reference]")
if "base" in res:     print(f"Qwen2.5-7B BASE (unaligned)     r = {res['base']:+.3f}")
if "instruct" in res: print(f"Qwen2.5-7B INSTRUCT (aligned)   r = {res['instruct']:+.3f}")
if "base" in res and "instruct" in res:
    d = res["base"] - res["instruct"]
    print(f"\nbase - instruct = {d:+.3f}  ->  {'SUPPORTS alignment-tax (base>instruct)' if d>0.05 else 'NOT supportive' if d<-0.05 else 'INCONCLUSIVE (flat)'}")
