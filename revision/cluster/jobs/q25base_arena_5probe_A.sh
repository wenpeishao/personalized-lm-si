#!/bin/bash
mkdir -p <WORK>/agent/arena/revision/out_q25base
cd <WORK>/agent/arena/../transfer && python arena_probes.py --model <WORK>/wpworkspace/models/Qwen2.5-7B --adapters <WORK>/agent/arena/adapters_align_qwen25base --turns 20 --output <WORK>/agent/arena/revision/out_q25base/probe_q25base_5probe_A.json
cp <WORK>/agent/arena/revision/out_q25base/probe_q25base_5probe_A.json <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo Q25BASE_5P_A_END
