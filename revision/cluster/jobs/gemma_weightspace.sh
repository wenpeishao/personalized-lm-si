#!/bin/bash
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
M=<WORK>/gemma-3n-e4b-it
AD=<WORK>/agent/arena/adapters_gemma
W=<WORK>/agent/arena/revision/weightspace_gemma.npz
ACTS=<WORK>/agent/arena/revision/acts_gemma_layers.npz
OUT=$R/results/weightspace_decode_gemma.json
python "$R/cluster/gemma_acts_convert.py" <WORK>/agent/arena/gemma_perlayer.npz "$ACTS" || exit 1
python "$R/rb_weightspace_gemma.py" --model "$M" --adapters "$AD" --output "$W" || exit 1
python "$R/cluster/rb_decode_weightspace_lfm3.py" "$W" "$ACTS" "$OUT" 200 2>&1 | tee "$R/results/weightspace_decode_gemma.log"
echo GEMMA_WS_END
