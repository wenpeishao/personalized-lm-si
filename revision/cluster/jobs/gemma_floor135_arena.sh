#!/bin/bash
# Binding floor for Gemma-3n: min_new_tokens 135 (1.5x its median reply), cap 400; null adapters then person adapters, neutral.
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=135 ARENA_MAX_NEW=400
mkdir -p $A/revision/out_fixedlen
M=<WORK>/gemma-3n-e4b-it
date; python arena_probes_fixedlen.py --model $M --adapters $A/revision/adapters_null/gemma --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_null_gemma_floor135.json; date
python arena_probes_fixedlen.py --model $M --adapters $A/adapters_gemma --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_gemma_floor135_neutral.json; date
cp $A/revision/out_fixedlen/*gemma*.json $RB/results/ 2>/dev/null
echo FLOOR135_GEMMA_END
