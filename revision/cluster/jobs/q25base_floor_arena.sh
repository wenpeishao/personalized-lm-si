#!/bin/bash
# Floor on the second expressing base checkpoint: Qwen2.5-7B base adapters, neutral, MIN 30 / MAX 200.
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=30 ARENA_MAX_NEW=200
M=<WORK>/wpworkspace/models/Qwen2.5-7B
PY=<WORK>/wpworkspace/conda_env/qwen_ocr_mental_health/bin/python
date; $PY arena_probes_fixedlen.py --model $M --adapters $A/adapters_align_qwen25base --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_q25base_floor_neutral.json; date
cp $A/revision/out_fixedlen/*q25base_floor*.json $RB/results/ 2>/dev/null
echo FLOOR_Q25BASE_END
