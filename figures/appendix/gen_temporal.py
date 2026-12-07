# Generates figA_temporal.tex: five-probe risk composite vs four EMA outcomes for adapters trained on
# all of a participant's messages or on its first / second chronological half (Qwen3-8B).
# Values: <ROOT>/screen_data/agent/agent_arena/temporal_split_results.json (analysis_B_clinical); the full-
# adapter values are Table tab:correlations, the half-adapter SI values are in the appendix text
# ("Temporal Stability"). Half-adapter correlations have n = 60 (the old figure used 66 for its CIs).
# usage: python3 gen_temporal.py OUT.tex   (forest.py must sit next to this file)
import sys
from forest import render

# outcome: (all messages, first half, second half)
ROWS = [("Suicidal ideation",        .576, .359, .396),
        ("Perceived burdensomeness", .392, .088, .345),
        ("Thwarted belonging",       .368, .115, .399),
        ("Negative affect",          .347, .076, .342)]
N_FULL, N_HALF = 64, 60

lines = []
for i, (lab, full, first, second) in enumerate(ROWS):
    if i:
        lines.append(("gap", 3))
    lines.append(("row", lab, [("full", full, N_FULL, ""), ("first", first, N_HALF, ""),
                               ("second", second, N_HALF, "")]))

tex, log = render(lines,
                  series={"full": {"color": "expr"}, "first": {"color": "ctrllight"},
                          "second": {"color": "ctrl"}},
                  legend=[("dot", "expr", r"Full adapters ($N=64$)"),
                          ("dot", "ctrllight", r"First half ($N=60$)"),
                          ("dot", "ctrl", r"Second half ($N=60$)"),
                          ("open", "ink2", "open marker: CI includes 0")],
                  xlabel=r"Correlation with the EMA outcome ($r$)")
open(sys.argv[1], "w").write(tex)
sys.stderr.write("\n".join(log) + "\n")
