#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
W=<WORK>/agent/arena/revision/weightspace_qwen25_14b.npz
ACTS=<ROOT>/wpworkspace/cluster_sync/agent_acts_layers_qwen25_14b.npz
OUT=$R/results/weightspace_decode_qwen25_14b.json
date; python "$R/cluster/rb_decode_weightspace_nz.py" "$W" "$ACTS" "$OUT" 200 2>&1 | grep -v "RuntimeWarning\|explained_variance\|updated_\|new_unnorm\|T = new" | tee "$R/results/weightspace_decode_qwen25_14b.log"; date; echo Q14_DEC6H_END
