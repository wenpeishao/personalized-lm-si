#!/bin/bash
F=<WORK>/agent/arena/revision/out_fixedlen/probe_q35_2b_floor_neutral.json
i=0; until [ -f $F ] || [ $i -ge 300 ]; do sleep 60; i=$((i+1)); done; ls -la $F || exit 1; sleep 30
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs q35_2b_floor=$F --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_q35_2b_floor.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_q35_2b_floor* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_Q35_2B_FLOOR_END
