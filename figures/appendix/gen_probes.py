# Generates figA_probes.tex: risk composite elicited by each probe template vs EMA SI
# (Qwen3-8B agents, N = 64). Values: appendix "Individual Probe Associations" (original five) and
# "Cross-Validated Probe Battery Optimization" (Future Self), Table tab:correlations (five-probe
# composite) and the main paper's template paragraph (second set: Passive Listener, Confrontational
# Peer, Disclosure Reciprocity; four- and nine-probe composites). All match
# <ROOT>/screen_data/agent/agent_arena/v3_probe_analysis_v2_results.json.
# usage: python3 gen_probes.py OUT.tex   (forest.py must sit next to this file)
import sys
from forest import render

N = 64
ORIG = [("Neutral Acquaintance", .551), ("Supportive Therapist", .412), ("Rejecting Peer", .326),
        ("Friend in Crisis", .316), ("Demanding Authority", .119)]
SECOND = [("Future Self", .369), ("Passive Listener", .267), ("Confrontational Peer", .236),
          ("Disclosure Reciprocity", .163)]
COMPOSITE = {"five": .576, "four": .366, "nine": .541}

ind = {"indent": 8}
bold = {"indent": 8, "bold": True}
lines = [("header", "Original probe set")]
lines += [("row", lab, [("e", r, N, "")], ind) for lab, r in ORIG]
lines += [("row", "Five-probe composite", [("e", COMPOSITE["five"], N, "")], bold), ("gap", 7),
          ("header", "Second probe set")]
lines += [("row", lab, [("e", r, N, "")], ind) for lab, r in SECOND]
lines += [("row", "Four-probe composite", [("e", COMPOSITE["four"], N, "")], bold), ("gap", 7),
          ("row", "Nine-probe composite", [("e", COMPOSITE["nine"], N, "")], {"bold": True})]

tex, log = render(lines, series={"e": {"color": "expr"}},
                  legend=[("open", "expr", "open marker: CI includes 0")],
                  xlabel=r"Correlation with EMA suicidal ideation ($r$)")
open(sys.argv[1], "w").write(tex)
sys.stderr.write("\n".join(log) + "\n")
