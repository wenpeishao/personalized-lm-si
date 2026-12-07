#!/bin/bash
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs lfm3rep2=<WORK>/agent/arena/revision/out_lfm3/probe_lfm3_neutral_rep2.json tok2000s0rep2=<WORK>/agent/arena/revision/out_lc_tok/probe_tok2000_seed0_rep2.json tok2000s1rep2=<WORK>/agent/arena/revision/out_lc_tok/probe_tok2000_seed1_rep2.json tok2000s2rep2=<WORK>/agent/arena/revision/out_lc_tok/probe_tok2000_seed2_rep2.json tok8000s0rep2=<WORK>/agent/arena/revision/out_lc_tok/probe_tok8000_seed0_rep2.json --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_rep2b.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_rep2b* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_REP2B_END
