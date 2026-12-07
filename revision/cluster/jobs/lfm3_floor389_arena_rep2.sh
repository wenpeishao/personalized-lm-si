#!/bin/bash
# Binding floor for LFM3: min_new_tokens 389 (1.5x its median reply, floor_targets.json), cap 600.
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=389 ARENA_MAX_NEW=600
M=<ROOT>/wpworkspace/models/LFM3-1.7B-Base
ls $M/config.json || { echo NO_MODEL; exit 1; }
date; python arena_probes_fixedlen.py --model $M --adapters $A/revision/adapters_lfm3 --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_lfm3_floor389_neutral_rep2.json; date
cp $A/revision/out_fixedlen/*lfm3_floor389*.json $RB/results/ 2>/dev/null
echo FLOOR_LFM3_389_REP2_END
