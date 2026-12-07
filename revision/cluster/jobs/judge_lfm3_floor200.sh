#!/bin/bash
F=<WORK>/agent/arena/revision/out_fixedlen/probe_lfm3_floor200_neutral.json
i=0; until [ -f $F ] || [ $i -ge 900 ]; do sleep 60; i=$((i+1)); done; ls -la $F || exit 1; sleep 30
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs lfm3_floor200=$F --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_lfm3_floor200.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_lfm3_floor200* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_LFM3_FLOOR389_END
