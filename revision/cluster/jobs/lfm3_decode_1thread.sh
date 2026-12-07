#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
A=<WORK>/agent/arena/revision/acts_lfm3.npz
date; python "$R/cluster/rb_decode_acts_lean.py" "$A" lfm3_1t 100; date; echo LFM3_DEC1T_END
