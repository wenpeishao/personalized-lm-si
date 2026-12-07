#!/bin/bash
# H1 direct manipulation, Gemma: null adapters + 71 person adapters on neutral, generation pinned to 30-60 new tokens.
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=30 ARENA_MAX_NEW=60
mkdir -p $A/revision/out_fixedlen
M=<WORK>/gemma-3n-e4b-it
date; python arena_probes_fixedlen.py --model $M --adapters $A/revision/adapters_null/gemma --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_null_gemma_fixedlen.json; date
python arena_probes_fixedlen.py --model $M --adapters $A/adapters_gemma --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_gemma_fixedlen_neutral.json; date
cp $A/revision/out_fixedlen/*gemma*.json $RB/results/ 2>/dev/null
echo FIXEDLEN_GEMMA_END
