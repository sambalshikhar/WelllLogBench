<!-- BRANDING: logo + colors from welllogbench.com go here -->

# WellLogBench

**An expert-reviewed benchmark and domain-specialized LLM for subsurface well-log interpretation.**

[![Website](https://img.shields.io/badge/website-welllogbench.com-blue)](https://welllogbench.com)
[![Paper](https://img.shields.io/badge/paper-WellLogBench-b31b1b)](https://welllogbench.com)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-sambal%2FWellLogBench-yellow)](https://huggingface.co/datasets/sambal/WellLogBench)
[![K2-Horizon-7B GRPO](https://img.shields.io/badge/%F0%9F%A4%97%20model-K2--Horizon--7B%20GRPO-orange)](https://huggingface.co/sambal/k2-horizon-7b-grpo-checkpoint-200)
[![K2-Horizon-3.7B GRPO](https://img.shields.io/badge/%F0%9F%A4%97%20model-K2--Horizon--3.7B%20GRPO-orange)](https://huggingface.co/sambal/k2-horizon-3.7b-grpo-checkpoint-320)

This repository holds the official data loader, evaluation harness and WellLog-LLM GRPO reproduction for the paper
*Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation* (Shikhar et al., 2026).

## Overview

WellLogBench tests whether a language model can interpret well logs: the long, multivariate, depth-indexed measurements
used to find hydrocarbon-bearing zones and characterize reservoirs.

- **1,075 expert-reviewed QA pairs** from **40 public wells** in **3 basins**: GeoLink (North Sea, mixed clastic–carbonate),
  COSTA (Middle Eastern carbonate) and Danish (mostly Upper Cretaceous–Danian chalk).
- **6 categories**: porosity, permeability, saturation, lithology, hydrocarbon, numerical & QC.
- **3 reasoning levels**: Single-Formation (347), Multi-Well (424) and Cross-Formation (304). Multi-well and cross-formation
  questions are answered in two stages: one analysis per well or formation, then a synthesis.
- **Structured contexts**: the [Petrophys](https://petrophys.netlify.app) library turns raw LAS logs into compact,
  lithology-aware statistics per well, formation and lithology group; models answer from these contexts.
- **Dynamic Feature Selection (DFS)**: the model first sees only the context schema with the question, selects the keys
  it needs, and answers from the reduced context (up to 70% fewer input tokens).
- **Splits**: public60 (646 questions, references included) and private40 (429 questions, references held out for the
  leaderboard).

## Quickstart

```bash
git clone https://github.com/sambalshikhar/WelllLogBench.git && cd WelllLogBench
pip install -e .                 # Python >= 3.10; installs the `welllogbench` command
welllogbench download            # benchmark + contexts from huggingface.co/datasets/sambal/WellLogBench into data/

# serve a model (vLLM installed separately; any OpenAI-compatible server works)
cp configs/vllm/custom-model.example.yaml my-model.yaml      # edit model / served_model_name / tensor_parallel_size
welllogbench serve --vllm-config my-model.yaml --port 8000

# serve the numerical judge (Qwen3-Next-80B-A3B-Instruct, 4 GPUs)
welllogbench serve --vllm-config qwen3-next-numerical-judge --port 8001

# answer, judge and score the public split
export OPENAI_API_KEY=sk-...     # reference judge (GPT-5)
welllogbench run --profile full-context --served-model-name my-model --endpoint http://localhost:8000/v1 \
    --split public60 --run-dir runs/my-model --numerical-endpoint http://localhost:8001/v1
```

Results land in `runs/my-model/RESULTS.md` (table), `results.json` and `scores_per_answer.csv`. Every step resumes where it
stopped when you re-run the same command. Add `--limit 1` for a quick smoke test.

| Command | Does |
|---|---|
| `download` / `setup-data` | fetch the dataset / verify and unpack the context archives |
| `serve` | start a vLLM server from a config in `configs/vllm/` (`--dry-run` prints the command) |
| `run` | inference (`--mode infer`), judging and scoring (`--mode eval`), or both (default) |
| `queue`, `worker` | multi-node runs: a work queue on a shared filesystem and one worker per node |
| `submit-file` | write the leaderboard submission file of a run |
| `scores` | recompute the score tables of a run from its judge files |

## Evaluate any model

Two profiles work with any model behind an OpenAI-compatible endpoint (vLLM, SGLang, or an API provider):

| Profile | Context | Use |
|---|---|---|
| `full-context` | the full structured context | the leaderboard setting for external models |
| `dfs` | Dynamic Feature Selection | smaller prompts; the model selects the context keys it needs first |

```bash
welllogbench run --profile dfs --served-model-name my-model --endpoint http://localhost:8000/v1 --run-dir runs/my-model-dfs ...
```

Pass `--max-model-len` when your server's context is shorter than the profile default (262,144); contexts are trimmed to
fit. Several `--endpoint` URLs shard the work across servers. See [docs/evaluate.md](docs/evaluate.md) for API models,
reasoning models and all options, and [docs/vllm.md](docs/vllm.md) for the serving configs.

## Reproduce WellLog-LLM GRPO (K2-Horizon-7B / 3.7B)

The `welllog-llm-grpo` profile builds the prompts of the GRPO training layout (with DFS) and runs the two-stage
multi-well / cross-formation pipeline, including the stage-2 synthesis.

```bash
hf download sambal/k2-horizon-7b-grpo-checkpoint-200 --local-dir models/k2-horizon-7b-grpo
welllogbench serve --vllm-config k2-horizon-7b-grpo --model models/k2-horizon-7b-grpo --port 8000
welllogbench run --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/k2-horizon-7b-grpo \
    --split public60 --run-dir runs/k2h7b-grpo --numerical-endpoint http://localhost:8001/v1
```

- Use `k2-horizon-3.7b-grpo` and `sambal/k2-horizon-3.7b-grpo-checkpoint-320` for the 3.7B model. Both configs serve the
  name the profile pins (`k2think-horizon7b-grpo`).
- `--tokenizer <checkpoint dir>` (transformers >= 5.13) budgets prompts with the model's own tokenizer, as in the published
  runs; without it, the few prompts that exceed the budget are trimmed at a different point.
- The configs reproduce the serving recipe of the paper (Transformers backend, TP2, TRITON_ATTN, PIECEWISE CUDA graphs,
  temperature 1.0, top_p 0.95). Use the validated vLLM build (0.1.dev19253+g5f76ae224 with transformers 5.14.1);
  `welllogbench serve` refuses vLLM 0.21.x, which replaces K2-Horizon's grouped RMSNorm.
- Notes union is on by default: each formation's processing notes are stated once instead of in every lithological
  interval (shorter prompts; scores unchanged in a full-benchmark validation). `--no-notes-union` rebuilds exactly the
  prompts behind the paper's leaderboard numbers.
- Answers are sampled, so reruns reproduce the prompts, not the exact answer text.

Details: [docs/reproduce.md](docs/reproduce.md).

## Scoring

The **reference judge** (GPT-5) scores each answer against the expert reference; the **numerical judge**
(Qwen3-Next-80B-A3B-Instruct) checks depths, cutoffs and derived values against the context statistics. The 13 sub-metrics
are grouped into four rubrics:

| Rubric | Sub-metrics |
|---|---|
| RA (Response Adequacy) | Accuracy, Petrophysical Claims, Conclusion, Coverage (against the reference) |
| Trust (Trustworthiness) | Faithfulness, Numerical Accuracy (numerical judge), Data Limitations, Log Utilization |
| Style | Clarity, Conciseness, Repetition |
| RQ (Petrophysical Reasoning Quality) | Claims and Chain of Thought, judged without the reference |

**Overall (W) = 0.4·RA + 0.2·(Trust + Style + RQ)**, per answer, averaged over a split, on a 0–100 scale. The reference
judge runs as concurrent calls (`--judge-mode sync`) or through the OpenAI Batch API (`--judge-mode batch`, then
`batch-collect`). Only public60 questions are judged locally. See [docs/scoring.md](docs/scoring.md).

## Leaderboard

| Split | Questions | References | Scored by |
|---|---|---|---|
| public60 | 646 | included | you, with this repository |
| private40 | 429 | held out | the leaderboard on [welllogbench.com](https://welllogbench.com) |

To appear on the leaderboard, answer all 1,075 questions, then write the submission file and upload it on
[welllogbench.com](https://welllogbench.com):

```bash
welllogbench run --profile full-context ... --mode infer --run-dir runs/my-model      # all questions, both splits
welllogbench submit-file --run-dir runs/my-model                                      # -> runs/my-model/submission.jsonl
```

Overall scores (0–100) reported in the paper (public: Table 2; private: Table 27; K2-Horizon base models: Table 18).
External models and base models use the full context; post-trained models use DFS.

| Model | Params | Public | Private |
|---|---|---|---|
| GPT-5.6 Luna (high) | — | 71.8 | 70.9 |
| DeepSeek V4.1 Flash | 763B | 67.4 | 67.6 |
| WellLog-LLM-27B (Qwen3.5-27B) | 27B | 67.0 | 66.9 |
| WellLog-LLM-7B (K2-Horizon-7B) | 7B | 66.6 | 66.6 |
| Gemini 2.5 Pro | — | 65.8 | 66.1 |
| K2-Horizon-7B + GRPO | 7B | 65.8 | 65.6 |
| Qwen3.8-27B | 27B | 65.7 | 64.8 |
| Kimi-K2.6 | 1T | 65.0 | 65.7 |
| WellLog-LLM-3.7B (K2-Horizon-3.7B) | 3.7B | 64.6 | 64.7 |
| GPT-5 | — | 64.4 | 64.5 |
| K2-Horizon-3.7B + GRPO | 3.7B | 63.9 | 64.3 |
| Gemini 3.8 Flash (high) | — | 62.9 | 62.9 |
| Gemma 4 31B IT | 31B | 60.2 | 60.1 |
| Qwen3.5-27B | 27B | 58.1 | 58.2 |
| K2-Horizon-7B | 7B | 57.9 | 56.6 |
| K2-Horizon-3.7B | 3.7B | 54.4 | 54.0 |

The `+ GRPO` rows are the checkpoints this repository serves and evaluates (`welllog-llm-grpo`). The WellLog-LLM rows add
GRCO experience rules at inference time, which are not part of this repository. All rows:
[docs/leaderboard.md](docs/leaderboard.md).

## Cluster runs

For large models, build a work queue on a shared filesystem and start one `worker` per node; each worker serves the
model locally and drains the queue (any scheduler; a Slurm array example is included):

```bash
welllogbench queue build --profile welllog-llm-grpo --run-dir /shared/runs/k2h7b --tokenizer /models/k2-horizon-7b-grpo
RUN=/shared/runs/k2h7b VLLM_CONFIG=configs/vllm/k2-horizon-7b-grpo.yaml MODEL=/models/k2-horizon-7b-grpo \
    sbatch --array=0-15 scripts/cluster/slurm_workers.sbatch
welllogbench queue status --run-dir /shared/runs/k2h7b
welllogbench run --run-dir /shared/runs/k2h7b --mode eval --judge-mode batch --numerical-endpoint http://judge:8001/v1
```

See [docs/cluster.md](docs/cluster.md).

## Repository layout

```
welllogbench/            harness: cli, infer, stage2, answers, judges, score, submit, serve, fleet, benchmark, profiles
welllogbench/engines/    prompt engines that produced the paper's results (see engines/README.md)
welllogbench/judge/      judge prompts (system prompt + user template per judge) and judge internals
configs/profiles/        full-context, dfs, welllog-llm-grpo
configs/vllm/            vLLM serving configs (K2-Horizon GRPO, numerical judge, custom-model template)
scripts/cluster/         Slurm array example for queue workers
data/                    downloaded benchmark data (see data/README.md)
docs/                    data, evaluate, reproduce, vllm, scoring, leaderboard, cluster
tests/                   golden-prompt, end-to-end, multi-worker and unit tests (mock server, no GPUs or keys)
```

Tests: `python tests/test_prompt_golden.py`, `python tests/test_end_to_end_mock.py`, `python tests/test_fleet_mock.py`,
`python tests/test_units.py` (after `welllogbench download`).

## Citation

```bibtex
@article{shikhar2026welllogbench,
  title   = {Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation},
  author  = {Shikhar, Sambal and Lee, Ming Xiang and Kabashev, Zhaksylyk and Lahoud, Jean and Bharadwaj, Sandesh and
             Sahu, Sunil Kumar and Pandit, Onkar and Tak{\'a}{\v{c}}, Martin and Anwer, Rao Muhammad and
             Castanedo, Federico and Cholakkal, Hisham},
  year    = {2026}
}
```

License: TBD.
