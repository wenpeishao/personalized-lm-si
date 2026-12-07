#!/bin/bash
mkdir -p <WORK>/agent/arena/revision/out_null
cd <WORK>/agent/arena/../transfer && python arena_probes.py --model <WORK>/wpworkspace/models/Qwen3-8B --adapters <WORK>/agent/arena/revision/adapters_null/qwen3 --turns 20 --output <WORK>/agent/arena/revision/out_null/probe_null_qwen3.json
cp <WORK>/agent/arena/revision/out_null/probe_null_qwen3.json <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo NULL_qwen3_END
