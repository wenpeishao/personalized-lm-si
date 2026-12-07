# Original expression-arm scripts

The scripts in this folder ran the conversation arenas and the expression analyses that the technical appendix reports. `pipeline/` and `analysis/` hold cleaned versions of the core steps. These are the originals, kept as they were run, with paths replaced by `<ROOT>`.

| Script | Appendix analysis |
|---|---|
| `agent_arena/arena.py`, `agent_arena/arena_v2.py` | All-pairs arena (paradigm 1) |
| `agent_arena/arena_v2_vlm.py` | Caption-trained arena (paradigm 2) |
| `transfer/arena_probes.py` | Standardized probe arena (paradigm 3); cleaned copy in `pipeline/arena_probes.py` |
| `transfer/arena_probes_v3.py`, `agent_arena/v3_probe_analysis.py`, `agent_arena/v3_probe_analysis_v2.py` | Second, independently written set of four probe personas |
| `agent_arena/arena_v2_shuffle.py`, `agent_arena/arena_multi_shuffle.py` | Adapter shuffle control |
| `transfer/arena_probes_noloRA.py` | No-LoRA floor control |
| `transfer/arena_probes_neutral_prompt.py`, `agent_arena/prompt_ablation_analysis.py` | Prompt ablation (minimal participant prompt) |
| `transfer/finetune_temporal_split.py` | Half-corpus adapters for the temporal split |
| `agent_arena/v3_local_analyses.py` | Shuffle validation and cross-validated probe-battery prediction |
| `agent_arena/analyze.py` | Suicide-mention rate against EMA SI |
| `agent_arena/linguistic_profile_analysis.py` | Psycholinguistic markers |
| `agent_arena/volume_controlled_analysis.py` | Verbosity and message-volume controls |
| `agent_arena/reviewer_sensitivity_analyses.py` | Sensitivity analyses |
| `agent_arena/finetune_person.py` | Original per-person trainer; cleaned copy in `pipeline/finetune_person_reference.py` |

In these scripts `<ROOT>/screen_data/agent/agent_arena` is this `agent_arena/` folder. `agent_arena/prompt_ablation_analysis.py` imports the risk dictionaries from `agent_arena/v3_probe_analysis_v2.py` through that `sys.path` entry, so point the entry at your copy of `agent_arena/`.
