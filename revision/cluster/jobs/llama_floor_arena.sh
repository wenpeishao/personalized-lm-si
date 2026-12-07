#!/bin/bash
# H5: floor-only pin (min_new_tokens 30, cap left at the default 200). Llama person adapters, neutral probe.
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=30 ARENA_MAX_NEW=200
M=<WORK>/wpworkspace/models/Llama-3.1-8B-Instruct
date; python arena_probes_fixedlen.py --model $M --adapters $A/revision/adapters_null/llama --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_null_llama_floor.json; date
python arena_probes_fixedlen.py --model $M --adapters $A/adapters_align_llama --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_llama_floor_neutral.json; date
cp $A/revision/out_fixedlen/*floor*.json $RB/results/ 2>/dev/null
echo FLOOR_LLAMA_END
