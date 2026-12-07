#!/bin/bash
# E11b (revision, Ross 2026-10-30): LFM3-1.7B-Base per-person LoRA adapters + representation decode.
set -u
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
M=<ROOT>/wpworkspace/models/LFM3-1.7B-Base
O=<WORK>/agent/arena/revision/adapters_lfm3
A=<WORK>/agent/arena/revision/acts_lfm3.npz
[ -d "$M" ] || { echo "[FAIL] model missing $M"; exit 1; }
python -c "import transformers;print(\"transformers\",transformers.__version__)"
date; python "$R/rb_finetune_any_tf5.py" --model "$M" --output "$O" --acts_out "$A" || { echo "[FAIL] finetune"; exit 1; }
date; python "$R/cluster/rb_decode_acts_lean.py" "$A" lfm3 300
date; echo LFM3_JOB_END
