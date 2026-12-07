#!/bin/bash
# Qwen3.5-4B-Base person adapters, all five probes, run B (stable-estimator pair).
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
M4=<WORK>/wpworkspace/models/Qwen3.5-4B-Base
ls $M4/tokenizer.json || { echo NO_TOKENIZER; exit 1; }
cd $A/../transfer
date; python arena_probes.py --model $M4 --adapters $A/revision/adapters_qwen35_4b --turns 20 --output $A/revision/out_qwen35_4b/probe_qwen35_4b_5probe_B.json; date
cp $A/revision/out_qwen35_4b/probe_qwen35_4b_5probe_B.json $RB/results/ 2>/dev/null
echo Q35_4B_5P_B_END
