#!/bin/bash
# Floor on the Qwen2.5-7B-Instruct adapters (prediction: instruct expression is reply length, so the floor removes it).
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=30 ARENA_MAX_NEW=200
M=<WORK>/wpworkspace/models/Qwen2.5-7B-Instruct
PY=<WORK>/wpworkspace/conda_env/qwen_ocr_mental_health/bin/python
date; $PY arena_probes_fixedlen.py --model $M --adapters $A/adapters_align_qwen25inst --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_q25inst_floor_neutral.json; date
cp $A/revision/out_fixedlen/*q25inst_floor*.json $RB/results/ 2>/dev/null
echo FLOOR_Q25INST_END
