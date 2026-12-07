#!/bin/bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
D=<WORK>/agent/arena/revision/lc_tok_s0; mkdir -p $D <WORK>/agent/arena/revision/out_lc_tok <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/lc_npz
<WORK>/wpworkspace/conda_env/qwen_ocr_mental_health/bin/python <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/rb_subsample_tokens.py 20000 $D 0 <WORK>/wpworkspace/models/Qwen3-8B || exit 1
<WORK>/wpworkspace/conda_env/qwen_ocr_mental_health/bin/python <WORK>/agent/arena/align_batch_finetune.py --model <WORK>/wpworkspace/models/Qwen3-8B --text_dir $D/training_text_tok20000 --output $D/adapters_tok20000 --epochs 3 || exit 1
<WORK>/wpworkspace/conda_env/qwen_ocr_mental_health/bin/python <WORK>/agent/arena/extract_activations_layers_v2.py --model <WORK>/wpworkspace/models/Qwen3-8B --adapters $D/adapters_tok20000 --output <WORK>/agent/arena/revision/out_lc_tok/acts_tok20000_seed0.npz || exit 1
cp <WORK>/agent/arena/revision/out_lc_tok/acts_tok20000_seed0.npz <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/lc_npz/
cp $D/subsample_tokens_summary.json <ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision/results/lc_npz/subsample_tokens_summary_seed0_T20000.json
cd <WORK>/agent/arena/../transfer && <WORK>/wpworkspace/conda_env/qwen_ocr_mental_health/bin/python arena_probes.py --model <WORK>/wpworkspace/models/Qwen3-8B --adapters $D/adapters_tok20000 --turns 20 --probes neutral_acquaintance --output <WORK>/agent/arena/revision/out_lc_tok/probe_tok20000_seed0.json
echo LC_TOK20000_END
