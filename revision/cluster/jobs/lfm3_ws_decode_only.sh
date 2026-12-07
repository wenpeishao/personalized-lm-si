#!/bin/bash
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
W=<WORK>/agent/arena/revision/weightspace_lfm3.npz
ACTS=<WORK>/agent/arena/revision/acts_lfm3.npz
OUT=$R/results/weightspace_decode_lfm3.json
date; python "$R/cluster/rb_decode_weightspace_nz.py" "$W" "$ACTS" "$OUT" 200 2>&1 | grep -v "RuntimeWarning\|explained_variance\|updated_\|new_unnorm\|T = new" | tee "$R/results/weightspace_decode_lfm3.log"; date
echo LFM3_DEC_END
