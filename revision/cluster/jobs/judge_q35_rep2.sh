#!/bin/bash
A=<WORK>/agent/arena/revision/out_qwen35_2b/probe_qwen35_2b_neutral_rep2.json
B=<WORK>/agent/arena/revision/out_qwen35_4b/probe_qwen35_4b_neutral_rep2.json
i=0; until { [ -f $A ] && [ -f $B ]; } || [ $i -ge 300 ]; do sleep 60; i=$((i+1)); done; ls -la $A $B || exit 1; sleep 30
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs q35_2b_rep2=$A q35_4b_rep2=$B --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_q35_rep2.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_q35_rep2* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_Q35_REP2_END
