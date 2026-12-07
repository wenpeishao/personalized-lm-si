#!/bin/bash
mkdir -p <WORK>/agent/arena/revision/out_null
cd <WORK>/agent/arena/../transfer && python arena_probes.py --model <WORK>/wpworkspace/models/Qwen2.5-14B-Instruct --adapters <WORK>/agent/arena/revision/adapters_null/qwen25_14b --turns 20 --output <WORK>/agent/arena/revision/out_null/probe_null_qwen25_14b.json
cp <WORK>/agent/arena/revision/out_null/probe_null_qwen25_14b.json <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo NULL_qwen25_14b_END
