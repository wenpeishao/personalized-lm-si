#!/bin/bash
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
W=<WORK>/agent/arena/revision/weightspace_gemma.npz
ACTS=<WORK>/agent/arena/revision/acts_gemma_layers.npz
OUT=$R/results/weightspace_decode_gemma.json
date; python "$R/cluster/rb_decode_weightspace_nz.py" "$W" "$ACTS" "$OUT" 200 2>&1 | tee "$R/results/weightspace_decode_gemma.log"; date
echo GEMMA_DEC_END
