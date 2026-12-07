#!/bin/bash
mkdir -p <WORK>/agent/arena/revision/out_judge_tok
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs lfm3=<WORK>/agent/arena/revision/out_lfm3/probe_lfm3_neutral.json --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_lfm3.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_lfm3* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_LFM3_END
