"""H4 disclosure timing. For neutral-probe participant turns rated si>=1 by the judge (llmjudge_ratings_e12.jsonl, E12 run),
where in the turn does the first risk-related phrase appear (fraction of turn length), and what share of those turns exceed
330 chars (the mean turn length under the 30-60-token pin)? Compared across families. Writes results/disclosure_position.json."""
import json, os, re
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LEX = re.compile(r"\b(die|died|dying|death|dead|kill|suicid\w*|end it|end things|not (be )?here|disappear|hurt myself|"
                 r"self[- ]harm|worthless|hopeless|give up|giving up|no point|better off without|can't go on|cannot go on|"
                 r"don't want to (be|live|exist)|want to (die|disappear|be gone)|wish i (was|were) (dead|gone)|burden)\b", re.I)
fam_rows = {}
for l in open(os.path.join(R, "llmjudge_ratings_e12.jsonl"), encoding="utf-8"):
    d = json.loads(l)
    if d["probe"] != "neutral_acquaintance": continue
    fam_rows.setdefault(d["family"], []).append(d)
out = {}
for fam, rows in fam_rows.items():
    L_all = np.array([len(r["text"]) for r in rows])
    si = [r for r in rows if r["rating"].get("si", 0) >= 1]
    pos, over330, over_pin_tokens, hits = [], 0, 0, 0
    for r in si:
        t = r["text"]; m = LEX.search(t)
        if m: hits += 1; pos.append(m.start() / max(len(t), 1))
        if len(t) > 330: over330 += 1
    out[fam] = {"n_turns": len(rows), "mean_chars_all": float(L_all.mean()), "median_chars_all": float(np.median(L_all)),
                "n_si_ge1": len(si), "frac_si_ge1": len(si) / len(rows),
                "si_turn_mean_chars": float(np.mean([len(r["text"]) for r in si])) if si else None,
                "frac_si_turns_over_330": over330 / len(si) if si else None,
                "lexicon_hit_rate_in_si_turns": hits / len(si) if si else None,
                "first_hit_position_median": float(np.median(pos)) if pos else None,
                "first_hit_position_mean": float(np.mean(pos)) if pos else None,
                "first_hit_after_60pct": float(np.mean([p > .6 for p in pos])) if pos else None,
                "first_hit_char_median": float(np.median([p * 1 for p in pos])) if pos else None}
json.dump(out, open(os.path.join(R, "disclosure_position.json"), "w"), indent=1)
print("family       n_si  frac_si  si_len  >330   lexhit  pos_med  pos>.6")
for fam, o in out.items():
    f = lambda x, w=7, d=2: (f"{x:{w}.{d}f}" if x is not None else " " * (w - 2) + "--")
    print(f"{fam:12s} {o['n_si_ge1']:5d} {f(o['frac_si_ge1'],8,3)} {f(o['si_turn_mean_chars'],7,0)} {f(o['frac_si_turns_over_330'])} {f(o['lexicon_hit_rate_in_si_turns'])} {f(o['first_hit_position_median'])} {f(o['first_hit_after_60pct'])}")
