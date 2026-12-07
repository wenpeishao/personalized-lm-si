#!/bin/bash
# Floor (min 30, cap 200) on the Qwen3.5-2B-Base adapters: fills the 2B floor cell.
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=30 ARENA_MAX_NEW=200
M=<WORK>/wpworkspace/models/Qwen3.5-2B-Base/snapshots/982d64a16433b4ece3b33ee53b24a0b416bd979a
PY=python
date; $PY arena_probes_fixedlen.py --model $M --adapters $A/revision/adapters_qwen35_2b --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_q35_2b_floor_neutral.json; date
cp $A/revision/out_fixedlen/*q35_2b_floor*.json $RB/results/ 2>/dev/null
echo FLOOR_Q35_2B_END
