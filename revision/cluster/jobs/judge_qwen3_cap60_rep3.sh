#!/bin/bash
F=<WORK>/agent/arena/revision/out_fixedlen/probe_qwen3_cap60_neutral_rep3.json
i=0; until [ -f $F ] || [ $i -ge 300 ]; do sleep 60; i=$((i+1)); done; ls -la $F || exit 1; sleep 30
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs qwen3_cap60_rep3=$F --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_qwen3_cap60_rep3.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_qwen3_cap60_rep3* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_QWEN3_CAP60_REP3_END
