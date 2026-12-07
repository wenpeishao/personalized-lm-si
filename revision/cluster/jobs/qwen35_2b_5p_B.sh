#!/bin/bash
# Qwen3.5-2B-Base person adapters, all five probes, run B (stable-estimator pair).
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
M4=<WORK>/wpworkspace/models/Qwen3.5-2B-Base/snapshots/982d64a16433b4ece3b33ee53b24a0b416bd979a
ls $M4/tokenizer.json || { echo NO_TOKENIZER; exit 1; }
cd $A/../transfer
date; python arena_probes.py --model $M4 --adapters $A/revision/adapters_qwen35_2b --turns 20 --output $A/revision/out_qwen35_2b/probe_qwen35_2b_5probe_B.json; date
cp $A/revision/out_qwen35_2b/probe_qwen35_2b_5probe_B.json $RB/results/ 2>/dev/null
echo Q35_2B_5P_B_END
