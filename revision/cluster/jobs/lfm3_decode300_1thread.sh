#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
date; python "$R/cluster/rb_decode_acts_lean.py" <WORK>/agent/arena/revision/acts_lfm3.npz lfm3 300; date; echo LFM3_DEC300_END
