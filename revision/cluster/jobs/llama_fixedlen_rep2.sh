#!/bin/bash
# Second generation run of the pinned-length Llama person adapters (neutral), for generation noise.
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=30 ARENA_MAX_NEW=60
M=<WORK>/wpworkspace/models/Llama-3.1-8B-Instruct
date; python arena_probes_fixedlen.py --model $M --adapters $A/adapters_align_llama --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_llama_fixedlen_neutral_rep2.json; date
cp $A/revision/out_fixedlen/probe_llama_fixedlen_neutral_rep2.json $RB/results/ 2>/dev/null
echo FIXEDLEN_LLAMA_REP2_END
