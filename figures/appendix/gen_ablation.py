# Generates figA_ablation.tex: per-probe and five-probe risk composite vs EMA SI under the original
# (disclosure-encouraging) and the minimal participant prompt (Qwen3-8B agents, N = 64).
# Values: appendix "Prompt Ablation" (composite .576 -> .430, Neutral Acquaintance .551 -> .235,
# Rejecting Peer .410 after outlier removal) and Table tab:correlations (original prompt).
# Supportive Therapist, Friend in Crisis and Demanding Authority under the minimal prompt (.158, .214,
# .183) are not in the text: they are the earlier figure's values, re-derived
# read-only from <ROOT>/screen_data/agent/agent_arena/results/probe_results_neutral_prompt.json with the
# scoring of original/agent_arena/prompt_ablation_analysis.py.
# Rejecting Peer, minimal prompt: the text's r = .410 is reproduced exactly by dropping the 7 agents
# above the upper Tukey fence (Q3 + 1.5 IQR) of that probe's composite, so n = 57. On all 64 agents
# r = .610 (the earlier figure's value); Spearman rho on all 64 recomputes to .467 (text: .468).
# usage: python3 gen_ablation.py OUT.tex   (forest.py must sit next to this file)
import sys
from forest import render

N = 64
ROWS = [("Neutral Acquaintance", .551, (.235, N, "")),
        ("Supportive Therapist", .412, (.158, N, "")),
        ("Rejecting Peer",       .326, (.410, 57, r"\rlap{\textsuperscript{\,\textdagger}}")),
        ("Friend in Crisis",     .316, (.214, N, "")),
        ("Demanding Authority",  .119, (.183, N, ""))]
COMPOSITE = (.576, .430)

lines = []
for lab, orig, (mini, n_mini, mark) in ROWS:
    lines.append(("row", lab, [("orig", orig, N, ""), ("min", mini, n_mini, mark)]))
lines += [("gap", 5), ("row", "Five-probe composite",
                       [("orig", COMPOSITE[0], N, ""), ("min", COMPOSITE[1], N, "")], {"bold": True})]

tex, log = render(lines, series={"orig": {"color": "expr"}, "min": {"color": "ctrl"}},
                  legend=[("dot", "expr", "Original prompt"),
                          ("dot", "ctrl", "Minimal prompt"),
                          ("open", "ink2", "open marker: CI includes 0")],
                  xlabel=r"Correlation with EMA suicidal ideation ($r$)")
open(sys.argv[1], "w").write(tex)
sys.stderr.write("\n".join(log) + "\n")
