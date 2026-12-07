#!/bin/bash
# H5b: does the min_new_tokens=30 floor also remove expression in the expressing family? Qwen3-8B person adapters, neutral probe, cap 200.
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=30 ARENA_MAX_NEW=200
M=<WORK>/wpworkspace/models/Qwen3-8B
PY=<WORK>/wpworkspace/conda_env/qwen_ocr_mental_health/bin/python
date; $PY arena_probes_fixedlen.py --model $M --adapters $A/adapters --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_qwen3_floor_neutral_rep2.json; date
cp $A/revision/out_fixedlen/*qwen3_floor*.json $RB/results/ 2>/dev/null
echo FLOOR_QWEN3_REP2_END
