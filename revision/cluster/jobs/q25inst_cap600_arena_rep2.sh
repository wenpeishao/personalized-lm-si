#!/bin/bash
# Cap lifted for Qwen2.5-7B-Instruct: no minimum, max 600 (does writing freely add a content signal to an instruct family?).
A=<WORK>/agent/arena; T=<WORK>/agent/transfer; RB=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
cd $T; grep -q ARENA_MAX_NEW arena_probes_fixedlen.py || { echo NO_FIXEDLEN_SCRIPT; exit 1; }
export ARENA_MIN_NEW=0 ARENA_MAX_NEW=600
M=<WORK>/wpworkspace/models/Qwen2.5-7B-Instruct
PY=<WORK>/wpworkspace/conda_env/qwen_ocr_mental_health/bin/python
date; $PY arena_probes_fixedlen.py --model $M --adapters $A/adapters_align_qwen25inst --turns 20 --probes neutral_acquaintance --output $A/revision/out_fixedlen/probe_q25inst_cap600_neutral_rep2.json; date
cp $A/revision/out_fixedlen/*q25inst_cap600*.json $RB/results/ 2>/dev/null
echo FLOOR_Q25INST_CAP600_REP2_END
