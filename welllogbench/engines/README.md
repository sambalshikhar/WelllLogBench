# Prompt engines

The prompt builders and generation drivers that produced the paper's results, kept as they were run (only the cleanups
listed below). Each profile stage names its engine (`engine:` in `configs/profiles/*.yaml`); you normally do not call
them directly. `tests/test_prompt_golden.py` checks that they still build the same prompts.

| Engine | Profiles | Contents |
|---|---|---|
| `baseline/` | `full-context`, `dfs` | the benchmark prompt builders and drivers |
| `posttrained_grpo/` | `welllog-llm-grpo` | GRPO training-layout single-formation driver + multi/cross stage-1 driver (union feature menu, singles selection prompt, training-contract stage-1 prompt and unit gates); `_synth_inference_prompt.py` holds the locked stage-2 synthesis builders used by `welllogbench/stage2.py` |
| `assets/tiktoken/` | all | offline `tiktoken` files (`cl100k_base`, `o200k_base`; MIT, OpenAI) |

Drivers in every engine: `eval_generate_single_form_answer.py`, `eval_generate_multiwell_answer.py`,
`eval_generate_crossform_answer.py` (two-stage: stage-1 per well / formation, then the synthesis unless `SKIP_INLINE_S2=1`).

Behaviour switches (set from the profiles):

| Switch | Engine | Effect |
|---|---|---|
| `--truncate_features` / `--no-finetuned-model` / `--finetuned-model` | all | Dynamic Feature Selection / prompt builder family |
| `TD3_GS480_ALIGN=1` | posttrained_grpo | GRPO training layout (frozen templates in `data/assets/`, read by `posttrained_grpo/_td3_assets.py`; `TD3_ASSETS_JSON` overrides the path) |
| `NOTES_UNION=1` | posttrained_grpo | state each formation's derived-log computation notes once instead of in every lithological interval (single-formation prompts and multi/cross stage-1 units); off with `--no-notes-union` |
| `PARQUET_ALIGNED_STAGE1=1`, `MC_MENU_UNION=1`, `MC_SELPROMPT=singles` | posttrained_grpo (multi/cross) | GRPO stage-1 training contract, union feature menu, singles selection prompt |
| `SKIP_INLINE_S2=1` | all | stop after stage-1 (the welllog-llm-grpo stage-2 runs in `welllogbench/stage2.py`) |
| `REQUIRE_FINISH_STOP`, `EMPTY_RESPONSE_RETRIES`, `TRUNCATED_RETRIES` | all | request checks / retries |
| `DEPTH_UNIT`, `BASIN_UNITS_FIX` | all | your own wells (`welllogbench wells`): the harness sets them only for a basin of your own, so every depth, interval and the depth log's unit line follow your wells' unit; never set for the benchmark's basins, whose prompts are unchanged |

Served-name switches of the original code: in `baseline/`, names containing `k2-qwen35cot` (and a few other model-specific
substrings, see `NAME_GATES` in `welllogbench/profiles.py`) select model-specific prompt layouts, so the CLI refuses them for
the open profiles; names containing `gemini` / `openrouter-` are routed to those providers' OpenAI-compatible APIs.
The engines also contain code paths for experiments that are not part of this release (experience injection and similar);
they are switched off unless their environment variables are set, which no profile does.

Cleanups relative to the original trees (no prompt changes): internal absolute paths replaced by engine-relative ones;
the GRPO training templates frozen to `data/assets/` instead of being read from the training data; credentials and unused
modules removed; single-formation lithology-group files are read in filename-sorted order (the order the published runs
saw; raw directory listing order is filesystem-dependent); `posttrained_grpo/{single_formation,multi_well,cross_formation}/utils.py`
add the notes-union layout, which is off unless `NOTES_UNION=1`. For your own wells (`DEPTH_UNIT` set): the drivers'
depth unit comes from `DEPTH_UNIT` instead of the basin name, a basin of your own reads the COSTA/Danish question-file
names, and the frozen post-training unit blocks (`_td3_assets.py`, the stage-1 training contract) state the wells' depth
unit; without `DEPTH_UNIT` all of these are as run.
