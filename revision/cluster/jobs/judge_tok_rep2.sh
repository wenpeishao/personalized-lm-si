#!/bin/bash
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs tok4000s0r2=<WORK>/agent/arena/revision/out_lc_tok/probe_tok4000_seed0_rep2.json tok4000s1r2=<WORK>/agent/arena/revision/out_lc_tok/probe_tok4000_seed1_rep2.json tok4000s2r2=<WORK>/agent/arena/revision/out_lc_tok/probe_tok4000_seed2_rep2.json --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_tok_rep2.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_tok_rep2* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/
echo JUDGE_REP2_END
