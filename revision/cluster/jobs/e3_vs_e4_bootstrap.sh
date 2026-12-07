#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
F=$(ls <WORK>/agent/arena/revision/weightspace_*.npz <WORK>/agent/arena/revision/revision_weightspace_*.npz <ROOT>/wpworkspace/cluster_sync/*weightspace*.npz 2>/dev/null | sort -u)
echo FILES; echo "$F"
date; python "$R/cluster/rb_e3_vs_e4_bootstrap.py" "$R/results/e3_vs_e4_bootstrap.json" $F 2>&1 | grep -v Warning; date; echo E3E4_END
