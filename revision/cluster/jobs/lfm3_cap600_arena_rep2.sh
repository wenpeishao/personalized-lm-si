#!/bin/bash
# Cap lifted for LFM3: no minimum, max 600 new tokens (default arena caps at 200, which LFM3 hits on most turns).
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=0 ARENA_MAX_NEW=600
M=<ROOT>/wpworkspace/models/LFM3-1.7B-Base
ls $M/config.json || { echo NO_MODEL; exit 1; }
date; python arena_probes_fixedlen.py --model $M --adapters $A/revision/adapters_lfm3 --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_lfm3_cap600_neutral_rep2.json; date
cp $A/revision/out_fixedlen/*lfm3_cap600*.json $RB/results/ 2>/dev/null
echo FLOOR_LFM3_389_END
