#!/bin/bash
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
mkdir -p <WORK>/agent/arena/revision/out_null
cd <WORK>/agent/arena/../transfer && python arena_probes.py --model <ROOT>/wpworkspace/models/LFM3-1.7B-Base --adapters <WORK>/agent/arena/revision/adapters_null/lfm3 --turns 20 --output <WORK>/agent/arena/revision/out_null/probe_null_lfm3.json
cp <WORK>/agent/arena/revision/out_null/probe_null_lfm3.json <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo NULL_lfm3_END
