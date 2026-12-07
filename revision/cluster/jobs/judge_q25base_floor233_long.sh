#!/bin/bash
F=<WORK>/agent/arena/revision/out_fixedlen/probe_q25base_floor233_neutral.json
i=0; until [ -f $F ] || [ $i -ge 1500 ]; do sleep 60; i=$((i+1)); done; ls -la $F || exit 1; sleep 30
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs q25base_floor233=$F --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_q25base_floor233.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_q25base_floor233* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_Q25BASE_FLOOR233_END
