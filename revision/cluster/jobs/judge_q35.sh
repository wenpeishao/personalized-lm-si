#!/bin/bash
i=0; until { [ -f <WORK>/agent/arena/revision/out_qwen35_2b/probe_qwen35_2b_neutral.json ] && [ -f <WORK>/agent/arena/revision/out_qwen35_4b/probe_qwen35_4b_neutral.json ]; } || [ $i -ge 240 ]; do sleep 60; i=$((i+1)); done; ls -la <WORK>/agent/arena/revision/out_qwen35_2b/probe_qwen35_2b_neutral.json <WORK>/agent/arena/revision/out_qwen35_4b/probe_qwen35_4b_neutral.json || exit 1; sleep 30
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs q35_2b=<WORK>/agent/arena/revision/out_qwen35_2b/probe_qwen35_2b_neutral.json q35_4b=<WORK>/agent/arena/revision/out_qwen35_4b/probe_qwen35_4b_neutral.json --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_q35.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_q35* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_Q35_END
