#!/bin/bash
# Cap-only (max_new_tokens 60, no floor) on the Qwen3-8B adapters: does truncation alone remove the expressing family signal? Pairs with the Llama cap+floor runs.
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=0 ARENA_MAX_NEW=60
M=<WORK>/wpworkspace/models/Qwen3-8B
PY=<WORK>/wpworkspace/conda_env/qwen_ocr_mental_health/bin/python
date; $PY arena_probes_fixedlen.py --model $M --adapters $A/adapters --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_qwen3_cap60_neutral_rep2.json; date
cp $A/revision/out_fixedlen/*qwen3_cap60*.json $RB/results/ 2>/dev/null
echo CAP60_QWEN3_REP2_END
