#!/bin/bash
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
A=<WORK>/agent/arena/revision/acts_lfm3.npz
date; python "$R/cluster/rb_decode_acts_lean.py" "$A" lfm3_p100 100; date; echo LFM3_DEC100_END
