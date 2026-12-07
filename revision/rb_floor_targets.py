"""Per-family binding floor targets: 1.5x the median agent reply length (tokens ~ chars/4)
from the unconstrained judged runs. -> results/floor_targets.json
"""
import json, os, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results")
SRC = {  # family -> list of (file, family key or None for all rows)
 "qwen3": [("llmjudge_ratings_e12.jsonl", "qwen3")],
 "llama": [("llmjudge_ratings_e12.jsonl", "llama")],
 "gemma": [("llmjudge_ratings_e12.jsonl", "gemma")],
 "qwen25base": [("llmjudge_q25base_5p.jsonl", None)],
 "qwen25inst": [("llmjudge_arena5_q25i.jsonl", None)],
 "lfm3": [("llmjudge_lfm3_5p.jsonl", None)],
 "q35_4b": [("llmjudge_q35_4b_5p.jsonl", None)],
 "q35_2b": [("llmjudge_q35_2b_5p.jsonl", None)],
}
out = {}
for fam, srcs in SRC.items():
    lens = []
    for f, key in srcs:
        for line in open(os.path.join(R, f), encoding="utf-8"):
            d = json.loads(line)
            if key and d.get("family") != key: continue
            lens.append(len(d["text"]))
    med_chars = float(np.median(lens)); med_tok = med_chars / 4
    out[fam] = dict(n_turns=len(lens), median_chars=round(med_chars), p25_chars=round(float(np.percentile(lens, 25))),
                    median_tokens_est=round(med_tok), floor_tokens_1p5x=int(round(1.5 * med_tok)))
json.dump(out, open(os.path.join(R, "floor_targets.json"), "w"), indent=1)
for k, v in out.items(): print(k, v)
