#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
A=<WORK>/agent/arena
SB=<ROOT>/wpworkspace/cluster_sync
date; python "$R/cluster/rb_e3_vs_e4_bootstrap.py" "$R/results/e3_vs_e4_bootstrap_all.json" $A/revision_weightspace_qwen3.npz $SB/20261024_185832_610364d4/out_wspace/weightspace_llama.npz $A/revision/out_wspace/weightspace_qwen25inst.npz $A/revision/weightspace_lfm3.npz $A/revision/weightspace_gemma.npz $A/revision/weightspace_qwen25_14b.npz 2>&1 | grep -v Warning; date; echo E3E4ALL_END
