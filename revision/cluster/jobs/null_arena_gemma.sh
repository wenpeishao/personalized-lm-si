#!/bin/bash
mkdir -p <WORK>/agent/arena/revision/out_null
cd <WORK>/agent/arena/../transfer && python arena_probes.py --model <WORK>/gemma-3n-e4b-it --adapters <WORK>/agent/arena/revision/adapters_null/gemma --turns 20 --output <WORK>/agent/arena/revision/out_null/probe_null_gemma.json
cp <WORK>/agent/arena/revision/out_null/probe_null_gemma.json <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo NULL_gemma_END
