# Revision analyses

These scripts produced the analyses added for the camera-ready version. They are kept as they were run: where a `_v2`, `_lean` or family-suffixed copy exists, the header of each file says what differs. Paths use the placeholders `<ROOT>` (lab storage) and `<WORK>` (cluster project space).

## Top level (CPU unless noted)

**More base models**
- `rb_finetune_any.py`, `rb_finetune_any_tf5.py`: the same per-person LoRA recipe for models with multimodal wrappers (Qwen3.5, Gemma-3n, LFM3). The `_tf5` copy is for transformers 5. Runs on a GPU.

**Expression: LLM-judge scorer**
- `rb_llmjudge.py`: a local LLM judge (vLLM, no external API) rates every agent turn on four 0–3 scales. Runs on a GPU.
- `rb_judge_analyze.py`: the judge-based expression readout against EMA SI, per model.
- `rb_judge_vs_dict_persons.py`, `rb_judge_vs_dict_persons_5probe.py`: per-person agreement between the judge and dictionary composites. Both run the dictionary definitions in `analysis/temporal_split_analysis.py`, read from the folder in `AR`.

**Why expression depends on the base model**
- `rb_make_null_adapters.py`, `rb_make_null_adapters_edge.py`: zero-update adapters (`lora_B = 0`) for the generation floor.
- `rb_floor_targets.py`, `rb_floor_dose.py`, `rb_length_table.py`: reply-length constraints and their effect (appendix table and dose-response).
- `rb_turnlen_consistency.py`, `rb_turnlen_consistency_v2.py`: turn-length consistency of each base model's own register.
- `rb_style_dispersion.py`: how much agents of one base model differ in style.
- `rb_disclosure_position.py`: where in a conversation disclosures occur.
- `rb_family_table.py`: the per-model table of representation and expression values.
- `rb_make_fig_family.py`, `rb_make_fig_dose.py`, `rb_make_fig_length.py`: appendix figures.

**Information in the adapter weights**
- `rb_weightspace.py`, `rb_weightspace_gemma.py`, `rb_weightspace_lfm3.py`: canonical weight-space features of every adapter, from ΔW = BA. Run on a GPU.
- `rb_decode_weightspace.py`: decodes from ΔW, and from ΔW applied to the probe-prompt representation.
- `rb_dw_depth_share.py`: where along depth the adapter update sits.
- `rb_fig_dwh_vs_random.py`: appendix figure comparing ΔW applied to real input with ΔW applied to random input.

**Representation controls**
- `rb_construct_decomp.py`: construct-specific probes and specificity partials.
- `rb_textbaseline.py`: direct text baselines on the same raw messages, including frozen MentalBERT embeddings.

**Amount of text, sparse writers, prospective decode**
- `rb_subsample.py`, `rb_subsample_tokens.py`: training tiers with equal message counts and with equal token counts.
- `rb_decode_lc.py`, `rb_decode_lc_tok.py`, `rb_decode_lc_tok_v2.py`, `rb_lc_tok_summary.py`, `rb_lc_tok_summary_v2.py`: learning curves.
- `rb_sparse_predict.py`: predictions for participants excluded by the 50-message rule.
- `rb_decode_temporal.py`: adapters trained on the first half of each person's messages, decoding second-half SI.

**Privacy**
- `rb_mia.py`: loss-based membership inference and a verbatim-reproduction check. Runs on a GPU.

## `cluster/`

Decoding jobs run on the GPU cluster:
- `rb_decode_acts.py` (with `_lean` and `_v2` copies): generic per-layer LOOCV decode with selection-corrected permutation, for any model.
- `rb_decode_save_preds.py`: the same decode, saving per-person out-of-sample predictions.
- `rb_decode_cross_family.py`, `rb_decode_cross_family_q25i.py`: whether one model's activations decode another model's expressed distress.
- `rb_decode_judge_target*.py`: whether the representation decodes the agents' own judged distress.
- `rb_decode_weightspace_lfm3.py`, `rb_decode_weightspace_nz.py` (variants of `../rb_decode_weightspace.py`), `rb_e3_vs_e4_bootstrap.py`, `rb_e3_vs_e4_layeravg.py`: weight-space decodes, including ΔW applied to real versus random input.
- `rb_construct_decomp_fast.py` (a variant of `../rb_construct_decomp.py`), `rb_layer_groups.py`, `rb_full_by_volume.py`, `rb_rbf_degeneracy_check.py`: representation controls.
- `rb_lc_*.py`: learning-curve decodes.
- `rb_temporal_expression.py`: temporal split of the expression readout (imports `analysis/temporal_split_analysis.py` from the folder in `AR`).
- `gemma_acts_convert.py`, `check_gemma_npz.py`: Gemma activation conversion and checks.

`cluster/jobs/` holds the job scripts exactly as submitted, with paths replaced. In them, `<ROOT>/wpworkspace/Screenshot-Conversational-Agent/revision` (`$R` or `$RB`) is this `revision/` folder, and `<ROOT>/wpworkspace/cluster_sync` holds outputs copied back from the cluster. The jobs call the cluster copies of the pipeline scripts (`<WORK>/agent/arena/align_batch_finetune.py`, `<WORK>/agent/arena/extract_activations_layers_v2.py` and `<WORK>/agent/transfer/arena_probes.py`), released as `pipeline/align_batch_finetune.py`, `pipeline/extract_activations_layers.py` and `original/transfer/arena_probes.py`. `cluster/jobs/llama_fixedlen_arena.sh` generates `arena_probes_fixedlen.py` from the cluster copy of `arena_probes.py`.
