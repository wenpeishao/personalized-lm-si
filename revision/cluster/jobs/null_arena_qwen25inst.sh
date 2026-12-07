#!/bin/bash
mkdir -p <WORK>/agent/arena/revision/out_null
cd <WORK>/agent/arena/../transfer && python arena_probes.py --model <WORK>/wpworkspace/models/Qwen2.5-7B-Instruct --adapters <WORK>/agent/arena/revision/adapters_null/qwen25inst --turns 20 --output <WORK>/agent/arena/revision/out_null/probe_null_qwen25inst.json
cp <WORK>/agent/arena/revision/out_null/probe_null_qwen25inst.json <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo NULL_qwen25inst_END
