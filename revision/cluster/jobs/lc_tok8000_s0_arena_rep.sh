#!/bin/bash
cd <WORK>/agent/arena/../transfer && <WORK>/wpworkspace/conda_env/qwen_ocr_mental_health/bin/python arena_probes.py --model <WORK>/wpworkspace/models/Qwen3-8B --adapters <WORK>/agent/arena/revision/lc_tok_s0/adapters_tok8000 --turns 20 --probes neutral_acquaintance --output <WORK>/agent/arena/revision/out_lc_tok/probe_tok8000_seed0_rep2.json
echo ARENA_REP_END
