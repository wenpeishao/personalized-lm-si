# Personalized Language Models Encode Suicidal Ideation Even When They Do Not Express It

Code for the AAAI-27 paper (AI for Social Impact track) by **Wenpei Shao, Brooke Ammerman and Ross Jacobucci** (University of Wisconsin–Madison).

We fine-tune one LoRA adapter per participant on the text that participant typed on their phone, extracted from screenshots captured every 5 s over 28 days. Each personalized model is then read in two ways:

- **Expression**: what the agent *says* in standardized conversations with five probe personas, scored for risk language.
- **Representation**: what the agent *encodes* when it processes five fixed neutral prompts, decoded with a linear probe (leave-one-out).

Both readouts are validated against suicidal ideation measured by ecological momentary assessment (EMA, six times a day for 28 days; N = 64). The representation readout decodes ideation in every model tested. The expression readout depends on the base model.

## What is and is not here

This repository contains the training, readout and analysis code, plus the sources and aggregate numbers for the figures of the paper and its technical appendix.

It contains **no participant data**. Three kinds of material are withheld because they are identifying or can leak training text:

- the raw screenshots and typed messages;
- the per-person adapters;
- the generated conversations (the figure sources reproduce only the short excerpts printed in the paper and its appendix).

The paper's Ethical Statement explains why; for example, a membership-inference attack on the adapters reaches AUC .63.

## Layout

| Folder | Contents |
|---|---|
| `pipeline/` | Per-person LoRA training, probe conversations (expression) and layer-wise activation extraction (representation). |
| `analysis/` | Decoding, controls, convergence and statistics in the submitted paper. |
| `original/` | The original arena and expression-analysis scripts behind the technical appendix, as they were run. Indexed in [`original/README.md`](original/README.md). |
| `revision/` | Analyses added for the camera-ready version: four more base models, weight-space readout, LLM-judge scorer, learning curves, privacy audit and more. Indexed in [`revision/README.md`](revision/README.md). |
| `revision/cluster/` | Jobs that ran on our GPU cluster. `jobs/` holds the job scripts as they were run. |
| `figures/` | LaTeX/pgfplots sources for the paper's Figures 1–3 and for the technical appendix's figures (`figures/appendix/`), with the aggregate numbers they plot. `figures/build.sh` and `figures/build_appendix.sh` rebuild the PDFs into `figures/build/`. |

## Paper → code

| Paper | Code |
|---|---|
| Per-person personalization (LoRA rank 8, q/v, 3 epochs) | `pipeline/align_batch_finetune.py` (`_reuse` variant for large bases); `revision/rb_finetune_any*.py` (Gemma-3n, LFM3, Qwen3.5) |
| Expression readout: probe conversations and risk dictionaries | `pipeline/arena_probes.py`; `analysis/dictionary_scoring.py`, `analysis/score_align.py` |
| Probe × outcome grid (Appendix B.4) | `analysis/probe_outcome_grid.py` |
| Expression across base models, Steiger tests (Table 1) | `analysis/steiger_expression.py`; `revision/rb_family_table.py` |
| LLM-judge scorer (non-dictionary expression readout) | `revision/rb_llmjudge.py`, `revision/rb_judge_analyze.py`, `revision/rb_judge_vs_dict_persons*.py` |
| Representation readout: layer-wise LOOCV decode, selection-corrected permutation | `pipeline/extract_activations_layers.py`; `analysis/probe_layers.py`, `analysis/probe_activations.py`; `revision/cluster/rb_decode_acts*.py` |
| Representation across models and scale (Table 1, Figure 3; per-layer curves in Appendix D.2) | `analysis/probe_universality.py`, `analysis/gemma_decode.py`, `analysis/scale_decode.py`, `analysis/probe_qwen25_cell.py` |
| Information in the adapter weights (ΔW = BA) | `analysis/weight_biomarker.py`; `revision/rb_weightspace*.py`, `revision/rb_decode_weightspace.py`, `revision/rb_dw_depth_share.py`, `revision/cluster/rb_e3_vs_e4_*.py` |
| Cross-architecture convergence (Appendix D.3) | `analysis/convergence_full_matrix.py` |
| Representation controls: construct specificity, confounds, frozen encoders, corpus substitution | `analysis/repr_control_battery.py`, `analysis/repr_si_suboutcomes.py`, `analysis/frozen_decode.py`, `analysis/caption_decode.py`; `revision/rb_construct_decomp.py`, `revision/rb_textbaseline.py` |
| Expression controls: shuffle, generation floor, corpus substitution, prompt ablation, second persona set, amplification over raw text | `analysis/score_align.py`, `analysis/multimodal_incremental.py`; `original/` (see its README); `revision/rb_make_null_adapters*.py`, `revision/rb_floor_*.py`, `revision/rb_length_table.py` |
| Expression–representation dissociation | `analysis/probe_qwen25_cell.py`, `analysis/gemma_decode.py`; `revision/cluster/rb_decode_judge_target*.py`, `revision/cluster/rb_decode_cross_family*.py` |
| Trait vs state, prospective decode | `analysis/within_person_delta.py`, `analysis/temporal_split_analysis.py`; `revision/rb_decode_temporal.py`, `revision/cluster/rb_temporal_expression.py` |
| Amount of text and sparse writers | `revision/rb_subsample*.py`, `revision/rb_decode_lc*.py`, `revision/cluster/rb_lc_*.py`, `revision/rb_sparse_predict.py` |
| Privacy audit (membership inference, verbatim reproduction) | `revision/rb_mia.py` |
| p-values for the main-text correlations of the submitted paper | `analysis/pvalues_for_paper.py` |
| Figures 1–3 and the technical appendix's figures | `figures/` |

## Running the code

The scripts are released as they were run; they are not packaged as a library. Each one keeps its original paths, with the storage roots replaced by placeholders. Set these to your own locations:

- `pipeline/` and `analysis/` use `<MODELS_DIR>` (Hugging Face base models), `<DATA_DIR>`, `<RESULTS_DIR>`, `<OUTPUT_DIR>` and `<EMA_DIR>`; `analysis/temporal_split_analysis.py` uses `<ROOT>`.
- `original/` and `revision/` use `<ROOT>` (lab storage) and `<WORK>` (cluster project space).

In the job scripts the placeholders are unquoted, so replace them before running a job: bash would otherwise read `<WORK>` as a redirection.

Some scripts load another script of this repository at run time, from the folder named in a path variable; point that variable at the folder that holds the module:

- `analysis/probe_outcome_grid.py`, `analysis/pvalues_for_paper.py`, `analysis/score_align.py` and `analysis/steiger_expression.py` run the definitions in `analysis/dictionary_scoring.py`, read from `AR`;
- `analysis/within_person_delta.py` imports `analysis/temporal_split_analysis.py` from `ARENA`;
- the scripts in `original/` and `revision/` that do the same are listed in their READMEs.

The expected inputs are:

- one text file per participant, holding one message per line;
- a person-level outcome file with columns `ID` and `si_mean`.

Install the dependencies:

```bash
pip install -r requirements.txt
```

All experiments ran on single 48 GB NVIDIA L40S GPUs; the decoding scripts also run on a CPU. The LFM3 runs used transformers 5.22.1 and peft 0.21.2 (`revision/cluster/jobs/lfm3_preflight.sh`).

## Responsible use

Activation-level probing could be applied covertly to any model fine-tuned on a person's data. We recommend that documentation and risk-management standards for personalized models include representation-level audits, not only behavioral tests. The signal is trait-level and moderate in size, so it is unsuitable for decisions about individuals.

## Citation

```bibtex
@inproceedings{shao2027personalized,
  title     = {Personalized Language Models Encode Suicidal Ideation Even When They Do Not Express It},
  author    = {Shao, Wenpei and Ammerman, Brooke and Jacobucci, Ross},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License and contact

The code is released under the MIT License (see `LICENSE`). Questions go to Wenpei Shao (wshao33@wisc.edu).
