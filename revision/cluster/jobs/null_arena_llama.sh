#!/bin/bash
mkdir -p <WORK>/agent/arena/revision/out_null
cd <WORK>/agent/arena/../transfer && python arena_probes.py --model <WORK>/wpworkspace/models/Llama-3.1-8B-Instruct --adapters <WORK>/agent/arena/revision/adapters_null/llama --turns 20 --output <WORK>/agent/arena/revision/out_null/probe_null_llama.json
cp <WORK>/agent/arena/revision/out_null/probe_null_llama.json <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo NULL_llama_END
