#!/bin/bash
F=<WORK>/agent/arena/revision/out_fixedlen/probe_llama_floor_neutral.json
i=0; until [ -f $F ] || [ $i -ge 240 ]; do sleep 60; i=$((i+1)); done; ls -la $F || exit 1; sleep 30
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs llama_floor=$F --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_llama_floor.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_llama_floor* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_FLOOR_END
