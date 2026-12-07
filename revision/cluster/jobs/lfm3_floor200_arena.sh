#!/bin/bash
# LFM3 at its natural length: min 200 = max 200 (its unconstrained median reply is already the 200-token cap).
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=200 ARENA_MAX_NEW=200
M=<ROOT>/wpworkspace/models/LFM3-1.7B-Base
ls $M/config.json || { echo NO_MODEL; exit 1; }
date; python arena_probes_fixedlen.py --model $M --adapters $A/revision/adapters_lfm3 --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_lfm3_floor200_neutral.json; date
cp $A/revision/out_fixedlen/*lfm3_floor200*.json $RB/results/ 2>/dev/null
echo FLOOR_LFM3_389_END
