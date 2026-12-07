#!/bin/bash
# Gemma-3n-e4b-it person adapters, all five probes, run B (stable-estimator pair; Gemma had one judged run only).
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
M=<WORK>/gemma-3n-e4b-it
ls $M/config.json || { echo NO_MODEL; exit 1; }
mkdir -p $A/revision/out_gemma; cd $T
date; python arena_probes.py --model $M --adapters $A/adapters_gemma --turns 20 --output $A/revision/out_gemma/probe_gemma_5probe_B.json; date
cp $A/revision/out_gemma/probe_gemma_5probe_B.json $RB/results/ 2>/dev/null
echo GEMMA_5P_B_END
