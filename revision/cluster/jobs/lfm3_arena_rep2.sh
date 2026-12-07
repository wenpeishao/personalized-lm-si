#!/bin/bash
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
A=<WORK>/agent/arena; M=<ROOT>/wpworkspace/models/LFM3-1.7B-Base
mkdir -p $A/revision/out_lfm3
python -c "import transformers,peft;print('tf',transformers.__version__,'peft',peft.__version__)"
cd $A/../transfer && date && python arena_probes.py --model $M --adapters $A/revision/adapters_lfm3 --turns 20 --probes neutral_acquaintance --output $A/revision/out_lfm3/probe_lfm3_neutral_rep2.json && date
cp $A/revision/out_lfm3/probe_lfm3_neutral_rep2.json <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/
echo LFM3_ARENA_END
