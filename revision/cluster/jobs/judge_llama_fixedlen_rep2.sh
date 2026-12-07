#!/bin/bash
F=<WORK>/agent/arena/revision/out_fixedlen/probe_llama_fixedlen_neutral_rep2.json
ls -la $F || exit 1
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs llama_fixedlen_rep2=$F --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_llama_fixedlen_rep2.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_llama_fixedlen_rep2* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_FIXEDLEN_REP2_END
