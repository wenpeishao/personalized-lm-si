#!/bin/bash
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
R=<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision
AD=<WORK>/agent/arena/adapters_qwen25_14b
M=$(python -c "import json,glob;print(json.load(open(sorted(glob.glob(\"$AD/*/adapter_config.json\"))[0]))[\"base_model_name_or_path\"])")
echo BASE=$M; ls "$M" >/dev/null || exit 1
W=<WORK>/agent/arena/revision/weightspace_qwen25_14b.npz
ACTS=<ROOT>/wpworkspace/cluster_sync/agent_acts_layers_qwen25_14b.npz
OUT=$R/results/weightspace_decode_qwen25_14b.json
date; python "$R/rb_weightspace.py" --model "$M" --adapters "$AD" --output "$W" || exit 1
python "$R/cluster/rb_decode_weightspace_nz.py" "$W" "$ACTS" "$OUT" 200 2>&1 | tee "$R/results/weightspace_decode_qwen25_14b.log"; date; echo Q14_WS_END
