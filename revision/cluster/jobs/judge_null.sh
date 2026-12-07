#!/bin/bash
python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_llmjudge.py --inputs null_qwen3=<WORK>/agent/arena/revision/out_null/probe_null_qwen3.json null_llama=<WORK>/agent/arena/revision/out_null/probe_null_llama.json null_qwen25inst=<WORK>/agent/arena/revision/out_null/probe_null_qwen25inst.json null_qwen25_14b=<WORK>/agent/arena/revision/out_null/probe_null_qwen25_14b.json null_gemma=<WORK>/agent/arena/revision/out_null/probe_null_gemma.json null_lfm3=<WORK>/agent/arena/revision/out_null/probe_null_lfm3.json --out <WORK>/agent/arena/revision/out_judge_tok/llmjudge_null.jsonl
cp <WORK>/agent/arena/revision/out_judge_tok/llmjudge_null* <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/ 2>/dev/null
echo JUDGE_NULL_END
