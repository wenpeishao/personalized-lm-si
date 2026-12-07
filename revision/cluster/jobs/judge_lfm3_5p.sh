#!/bin/bash
i=0; until { [ -f <WORK>/agent/arena/revision/out_lfm3/probe_lfm3_5probe_A.json ] && [ -f <WORK>/agent/arena/revision/out_lfm3/probe_lfm3_5probe_B.json ]; } || [ $i -ge 240 ]; do sleep 60; i=$((i+1)); done; ls -la <WORK>/agent/arena/revision/out_lfm3/probe_lfm3_5probe_A.json <WORK>/agent/arena/revision/out_lfm3/probe_lfm3_5probe_B.json || exit 1; sleep 30
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs lfm3_5pA=<WORK>/agent/arena/revision/out_lfm3/probe_lfm3_5probe_A.json lfm3_5pB=<WORK>/agent/arena/revision/out_lfm3/probe_lfm3_5probe_B.json --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_lfm3_5p.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_lfm3_5p* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_LFM3_5P_END
