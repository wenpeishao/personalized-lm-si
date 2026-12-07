#!/bin/bash
export PYTHONPATH=<WORK>/wpworkspace/pylib/tf512
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
M=<ROOT>/wpworkspace/models/LFM3-1.7B-Base
AD=<WORK>/agent/arena/revision/adapters_lfm3
W=<WORK>/agent/arena/revision/weightspace_lfm3.npz
ACTS=<WORK>/agent/arena/revision/acts_lfm3.npz
OUT=$R/results/weightspace_decode_lfm3.json
python "$R/rb_weightspace_lfm3.py" --model "$M" --adapters "$AD" --output "$W" || exit 1
python "$R/cluster/rb_decode_weightspace_lfm3.py" "$W" "$ACTS" "$OUT" 200 2>&1 | tee "$R/results/weightspace_decode_lfm3.log"
echo LFM3_WS_END
