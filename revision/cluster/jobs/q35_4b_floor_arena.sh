#!/bin/bash
# Floor (min 30, cap 200) on the Qwen3.5-4B-Base adapters: fills the 4B floor cell.
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=30 ARENA_MAX_NEW=200
M=<WORK>/wpworkspace/models/Qwen3.5-4B-Base
PY=python
date; $PY arena_probes_fixedlen.py --model $M --adapters $A/revision/adapters_qwen35_4b --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_q35_4b_floor_neutral.json; date
cp $A/revision/out_fixedlen/*q35_4b_floor*.json $RB/results/ 2>/dev/null
echo FLOOR_Q35_4B_END
