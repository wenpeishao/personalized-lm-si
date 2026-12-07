#!/bin/bash
A=<WORK>/agent/arena/revision/out_gemma/probe_gemma_5probe_A.json
B=<WORK>/agent/arena/revision/out_gemma/probe_gemma_5probe_B.json
i=0; until { [ -f $A ] && [ -f $B ]; } || [ $i -ge 1500 ]; do sleep 60; i=$((i+1)); done; ls -la $A $B || exit 1; sleep 30
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs gemma_5pA=$A gemma_5pB=$B --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_gemma_5p.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_gemma_5p* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_GEMMA_5P_END
