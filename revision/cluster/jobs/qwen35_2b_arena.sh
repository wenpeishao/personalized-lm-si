#!/bin/bash
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; M=<WORK>/wpworkspace/models/Qwen3.5-2B-Base
mkdir -p $A/revision/out_qwen35_2b
python -c "import transformers,peft;print('tf',transformers.__version__,'peft',peft.__version__)"
cd $A/../transfer && date && python arena_probes.py --model $M --adapters $A/revision/adapters_qwen35_2b --turns 20 --probes neutral_acquaintance --output $A/revision/out_qwen35_2b/probe_qwen35_2b_neutral.json && date
cp $A/revision/out_qwen35_2b/probe_qwen35_2b_neutral.json <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/
echo Q35_2B_ARENA_END
