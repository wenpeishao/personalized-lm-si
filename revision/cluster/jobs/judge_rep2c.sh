#!/bin/bash
i=0; until [ -f <WORK>/agent/arena/revision/out_lc_tok/probe_tok8000_seed1_rep2.json ] || [ $i -ge 60 ]; do sleep 30; i=$((i+1)); done; ls -la <WORK>/agent/arena/revision/out_lc_tok/probe_tok8000_seed1_rep2.json || exit 1; sleep 20
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs tok8000s1rep2=<WORK>/agent/arena/revision/out_lc_tok/probe_tok8000_seed1_rep2.json tok8000s2rep2=<WORK>/agent/arena/revision/out_lc_tok/probe_tok8000_seed2_rep2.json --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_rep2c.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_rep2c* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_REP2C_END
