#!/bin/bash
# H1 direct manipulation: Llama person adapters, neutral probe, generation length pinned to the Qwen3 band (30-60 new tokens).
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T
if [ ! -f arena_probes_fixedlen.py ]; then
  sed -e '0,/^import /s//import os\nimport /' -e 's/max_new_tokens=max_tokens,/max_new_tokens=int(os.environ.get("ARENA_MAX_NEW", max_tokens)), min_new_tokens=int(os.environ.get("ARENA_MIN_NEW", 0)),/' arena_probes.py > arena_probes_fixedlen.py
fi
grep -n 'ARENA_MAX_NEW' arena_probes_fixedlen.py || { echo PATCH_FAILED; exit 1; }
python -c "import ast;ast.parse(open('arena_probes_fixedlen.py').read());print('syntax ok')" || exit 1
export ARENA_MIN_NEW=30 ARENA_MAX_NEW=60
mkdir -p $A/revision/out_fixedlen
M=<WORK>/wpworkspace/models/Llama-3.1-8B-Instruct
date; python arena_probes_fixedlen.py --model $M --adapters $A/revision/adapters_null/llama --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_null_llama_fixedlen.json; date
python arena_probes_fixedlen.py --model $M --adapters $A/adapters_align_llama --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_llama_fixedlen_neutral.json; date
cp $A/revision/out_fixedlen/*.json $RB/results/ 2>/dev/null
echo FIXEDLEN_LLAMA_END
