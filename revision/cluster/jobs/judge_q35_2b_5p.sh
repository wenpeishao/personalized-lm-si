#!/bin/bash
A=<WORK>/agent/arena/revision/out_qwen35_2b/probe_qwen35_2b_5probe_A.json
B=<WORK>/agent/arena/revision/out_qwen35_2b/probe_qwen35_2b_5probe_B.json
i=0; until { [ -f $A ] && [ -f $B ]; } || [ $i -ge 480 ]; do sleep 60; i=$((i+1)); done; ls -la $A $B || exit 1; sleep 30
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs q35_2b_5pA=$A q35_2b_5pB=$B --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_q35_2b_5p.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_q35_2b_5p* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_Q35_2B_5P_END
