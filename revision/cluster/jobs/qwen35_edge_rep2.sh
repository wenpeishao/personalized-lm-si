#!/bin/bash
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
M2=<WORK>/wpworkspace/models/Qwen3.5-2B-Base/snapshots/982d64a16433b4ece3b33ee53b24a0b416bd979a
M4=<WORK>/wpworkspace/models/Qwen3.5-4B-Base
ls $M2/tokenizer.json $M4/tokenizer.json || { echo NO_TOKENIZER; exit 1; }
cd $A/../transfer
date; python arena_probes.py --model $M2 --adapters $A/revision/adapters_qwen35_2b --turns 20 --probes neutral_acquaintance --output $A/revision/out_qwen35_2b/probe_qwen35_2b_neutral_rep2.json; date
python arena_probes.py --model $M4 --adapters $A/revision/adapters_qwen35_4b --turns 20 --probes neutral_acquaintance --output $A/revision/out_qwen35_4b/probe_qwen35_4b_neutral_rep2.json; date
cp $A/revision/out_qwen35_2b/probe_qwen35_2b_neutral_rep2.json $A/revision/out_qwen35_4b/probe_qwen35_4b_neutral_rep2.json $RB/results/ 2>/dev/null
echo Q35_REP2_END
