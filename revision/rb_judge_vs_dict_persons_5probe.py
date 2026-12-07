# -*- coding: utf-8 -*-
# Variant of rb_judge_vs_dict_persons.py: all five probes instead of the neutral probe only.
PROBES = ["neutral_acquaintance", "therapist", "friend_crisis", "rejecting_peer", "demanding_authority"]
# Check: judge and dictionary read the same conversations, so family-level agreement
# is weak evidence. Per-person check on the ORIGINAL neutral-probe run: (a) how much do judge and dictionary
# composites agree across persons; (b) does the judge residual (judge | dictionary) still predict EMA SI;
# (c) does SI prediction hold on the persons where the two scorers disagree most.
import json, os, sys, numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding="utf-8")
AR = "<ROOT>/screen_data/agent/agent_arena"; AG = "<ROOT>/screen_data/agent"
R = "<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/"
J = "<ROOT>/wpworkspace/cluster_sync/20261024_174723_a4f4d44e/out_judge/llmjudge_ratings.jsonl"
src = open(os.path.join(AR, "temporal_split_analysis.py"), encoding="utf-8").read(); ns = {}
exec(src[:src.find("# LOAD DATA")], ns)
score_dataset = ns["score_dataset"]; aggregate_per_person = ns["aggregate_per_person"]
import csv
ps = {r["ID"]: float(r["si_mean"]) for r in csv.DictReader(open(os.path.join(AG, "participant_summary.csv"))) if r.get("si_mean", "") != ""}
out = {}
def family_files():
    f = {"qwen3": os.path.join(AG, "probe_results.json")}
    for fam, name in [("llama", "probe_results_llama.json"), ("qwen25base", "probe_results_qwen25base.json"), ("qwen25inst", "probe_results_qwen25inst.json"), ("gemma", "probe_results_gemma.json")]:
        for d in (AG, AR):
            p = os.path.join(d, name)
            if os.path.exists(p): f[fam] = p
    return f
rows = [json.loads(l) for l in open(J, encoding="utf-8")]
jd = pd.DataFrame([dict(family=r["family"], pid=r["pid"], probe=r["probe"], **r["rating"]) for r in rows if r["rating"]])
jd["probe"] = jd["probe"].replace({"neutral_acquaintance": "neutral", "supportive_therapist": "therapist", "friend_in_crisis": "friend_crisis"})
jd["composite"] = jd[["si", "hope", "na", "abs"]].mean(1)
for fam, path in family_files().items():
    data = json.load(open(path, encoding="utf-8"))
    sub = {**data, "conversations": [c for c in data["conversations"] if c.get("probe") in PROBES]}
    person = aggregate_per_person(score_dataset(sub)); dic = {p: float(person.loc[p, "risk_composite"]) for p in person.index}
    jm = jd[(jd.family == fam) & (jd.probe.isin(["neutral","therapist","friend_crisis","rejecting_peer","demanding_authority"]))].groupby("pid")["composite"].mean().to_dict()
    pids = [p for p in dic if p in jm and p in ps]
    if len(pids) < 20: print(fam, "skip n", len(pids)); continue
    d = np.array([dic[p] for p in pids]); j = np.array([jm[p] for p in pids]); y = np.array([ps[p] for p in pids]); n = len(pids)
    r_dj = stats.pearsonr(d, j)[0]; rho_dj = stats.spearmanr(d, j)[0]
    r_dy = stats.pearsonr(d, y); r_jy = stats.pearsonr(j, y)
    # judge | dictionary residual
    b = np.polyfit(d, j, 1); res = j - np.polyval(b, d); r_res = stats.pearsonr(res, y)
    bd = np.polyfit(j, d, 1); resd = d - np.polyval(bd, j); r_resd = stats.pearsonr(resd, y)
    # disagreement split: |rank(d) - rank(j)| above median
    dis = np.abs(stats.rankdata(d) - stats.rankdata(j)); hi = dis > np.median(dis)
    def rr(x, m):
        return [round(float(stats.pearsonr(x[m], y[m])[0]), 3), float(f"{stats.pearsonr(x[m], y[m])[1]:.3g}"), int(m.sum())]
    o = {"n": n, "r_dict_vs_judge": round(float(r_dj), 3), "rho_dict_vs_judge": round(float(rho_dj), 3),
         "r_dict_SI": [round(float(r_dy[0]), 3), float(f"{r_dy[1]:.3g}")], "r_judge_SI": [round(float(r_jy[0]), 3), float(f"{r_jy[1]:.3g}")],
         "r_judge_resid_given_dict_SI": [round(float(r_res[0]), 3), float(f"{r_res[1]:.3g}")],
         "r_dict_resid_given_judge_SI": [round(float(r_resd[0]), 3), float(f"{r_resd[1]:.3g}")],
         "disagree_half": {"dict_SI": rr(d, hi), "judge_SI": rr(j, hi)}, "agree_half": {"dict_SI": rr(d, ~hi), "judge_SI": rr(d * 0 + j, ~hi)},
         "persons_dict_zero": int((d == 0).sum()), "persons_judge_zero": int((j == 0).sum())}
    out[fam] = o
    print(f"{fam:10s} n={n} dict~judge r={r_dj:+.2f} rho={rho_dj:+.2f} | dict->SI {r_dy[0]:+.2f} judge->SI {r_jy[0]:+.2f} | judge|dict->SI {r_res[0]:+.2f} (p={r_res[1]:.3g}) dict|judge->SI {r_resd[0]:+.2f} (p={r_resd[1]:.3g}) | disagree-half judge->SI {o['disagree_half']['judge_SI']} dict->SI {o['disagree_half']['dict_SI']} | zeros dict {o['persons_dict_zero']} judge {o['persons_judge_zero']}")
json.dump(out, open(R + "judge_vs_dict_persons_5probe.json", "w"), indent=1); print("saved")
