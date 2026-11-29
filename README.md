<p align="center">
  <a href="https://welllogbench.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/welllogbench-lockup-dark.png">
      <img src=".github/assets/welllogbench-lockup.png" alt="WellLogBench" width="440">
    </picture>
  </a>
</p>

<p align="center">
  <b>An expert-reviewed benchmark and post-trained models for well-log interpretation.</b><br>
  Evaluate any model on 1,075 expert-reviewed questions, reproduce WellLogLLM, and ask it about your own wells.
</p>

<p align="center">
  <a href="https://welllogbench.com"><img src="https://img.shields.io/badge/website-welllogbench.com-1f78b4" alt="Website"></a>
  <a href="https://welllogbench.com/leaderboard"><img src="https://img.shields.io/badge/leaderboard-welllogbench.com-1f78b4" alt="Leaderboard"></a>
  <a href="https://huggingface.co/datasets/sambal/WellLogBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-sambal%2FWellLogBench-yellow" alt="Dataset"></a>
  <a href="https://huggingface.co/sambal/k2-horizon-7b-grpo-checkpoint-200"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20model-K2--Horizon--7B%20post--trained-6a3d9a" alt="K2-Horizon-7B post-trained"></a>
  <a href="https://huggingface.co/sambal/k2-horizon-3.7b-grpo-checkpoint-320"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20model-K2--Horizon--3.7B%20post--trained-6a3d9a" alt="K2-Horizon-3.7B post-trained"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+">
</p>

<p align="center">
  <a href="https://welllogbench.com"><img src=".github/assets/welllogbench-stack.png" alt="The open stack: Petrophys, WellLogBench, WellLogLLM and PetroHarness" width="520"></a>
</p>

<p align="center">
  <img src=".github/assets/developed-by.png" alt="Developed by MBZUAI Institute of Foundation Models and Inception" width="460">
</p>

This repository holds the data loader, evaluation harness and WellLogLLM reproduction for the paper *Expert-Reviewed
Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation* (Shikhar et al., 2026), and the tools to run
WellLogLLM on wells of your own.

## The open stack

<table>
<tr>
<td width="25%" valign="top" align="center">
<a href="https://welllogbench.com/petrophys/"><img src=".github/assets/petrophys-logo.png" alt="Petrophys" height="40"></a><br><br>
Turns raw well logs into structured, traceable context: the input every model here answers from.
</td>
<td width="25%" valign="top" align="center">
<a href="https://welllogbench.com"><img src=".github/assets/welllogbench-wordmark.png" alt="WellLogBench" height="40"></a><br><br>
This repository: grades every answer against expert-reviewed references.
</td>
<td width="25%" valign="top" align="center">
<a href="https://welllogbench.com"><img src=".github/assets/welllogllm-lockup.png" alt="WellLogLLM" height="40"></a><br><br>
Post-trained models at 3.7B, 7B and 27B that reason over the evidence.
</td>
<td width="25%" valign="top" align="center">
<a href="https://welllogbench.com/petroharness/"><img src=".github/assets/petroharness-logo.png" alt="PetroHarness" height="40"></a><br><br>
An agentic harness that makes formation evaluation auditable and more accurate.
</td>
</tr>
</table>

## Overview

WellLogBench tests whether a language model can interpret well logs: the long, multivariate, depth-indexed measurements
used to find hydrocarbon-bearing zones and characterize reservoirs.

- **1,075 expert-reviewed questions** from **40 public wells** in **3 basins**: GeoLink (North Sea, mixed clastic and
  carbonate), COSTA (Middle Eastern carbonate) and Danish (mostly Upper Cretaceous to Danian chalk).
- **6 categories**: porosity, permeability, saturation, lithology, hydrocarbon, numerical and QC.
- **3 reasoning levels**: single-formation (347), multi-well (424) and cross-formation (304). Multi-well and
  cross-formation questions are answered in two stages: one analysis per well or formation, then a synthesis.
- **Structured contexts**: [Petrophys](https://welllogbench.com/petrophys/) turns raw LAS logs into compact,
  lithology-aware statistics per well, formation and lithology group; models answer from these contexts.
- **Dynamic Feature Selection (DFS)**: the model first sees only the context's schema with the question, selects the keys
  it needs, and answers from the reduced context (up to 70% fewer input tokens).
- **Splits**: public60 (646 questions, references included) and private40 (429 questions, references held out for the
  leaderboard).

## Install

```bash
git clone https://github.com/sambalshikhar/WelllLogBench.git && cd WelllLogBench
pip install -e .                   # Python >= 3.10; the `welllogbench` command
pip install -e ".[wells]"          # optional: Petrophys, for your own wells
welllogbench download              # benchmark and contexts from huggingface.co/datasets/sambal/WellLogBench into data/
```

vLLM is installed separately, in its own environment if you like: `welllogbench serve` runs the `vllm` on your `PATH`.

## Quickstart

Serve a model and the numerical judge, then answer, judge and score the public split:

```bash
# NVIDIA GPUs (vLLM >= 0.30): configs in configs/vllm/nvidia/
welllogbench serve --vllm-config nvidia/k2-horizon-7b-grpo --model models/k2-horizon-7b-grpo --port 8000 --gpus 0
welllogbench serve --vllm-config nvidia/qwen3-next-numerical-judge --port 8001 --gpus 4,5,6,7

export OPENAI_API_KEY=sk-...       # reference judge (GPT-5)
welllogbench run --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/k2-horizon-7b-grpo \
    --split public60 --run-dir runs/k2h7b --numerical-endpoint http://localhost:8001/v1
```

Results land in `runs/k2h7b/RESULTS.md` (table), `results.json` and `scores_per_answer.csv`. Every step resumes where it
stopped when you re-run the same command. Add `--limit 1` for a quick smoke test (one question per basin, type and
category).

| Command | Does |
|---|---|
| `download` / `setup-data` | fetch the dataset / verify and unpack the context archives |
| `serve` | start a vLLM server from a config in `configs/vllm/` (`--dry-run` prints the command) |
| `run` | inference (`--mode infer`), judging and scoring (`--mode eval`), or both (default) |
| `queue`, `worker` | multi-node runs: a work queue on a shared filesystem and one worker per node |
| `submit-file` | write the leaderboard submission file of a run |
| `scores` | recompute the score tables of a run from its judge files |
| `wells` | your own wells: Petrophys contexts from your logs, your questions, answers (`context`, `add`, `ask`, `list`) |
| `ui` | the WellLogLLM page on your computer: a conversation in which you upload a LAS file, see what Petrophys computed, and ask |

## Evaluate any model

Two profiles work with any model behind an OpenAI-compatible endpoint (vLLM, SGLang or an API provider):

| Profile | Context | Use |
|---|---|---|
| `full-context` | the full structured context | the leaderboard setting for external models |
| `dfs` | Dynamic Feature Selection | smaller prompts; the model selects the context keys it needs first |

```bash
cp configs/vllm/custom-model.example.yaml my-model.yaml      # model, served_model_name, tensor_parallel_size
welllogbench serve --vllm-config my-model.yaml --port 8000
welllogbench run --profile full-context --served-model-name my-model --endpoint http://localhost:8000/v1 \
    --split public60 --run-dir runs/my-model --numerical-endpoint http://localhost:8001/v1
```

Pass `--max-model-len` when your server's context is shorter than the profile's (262,144 tokens); contexts are trimmed to
fit. Several `--endpoint` URLs shard the work across servers. See [docs/evaluate.md](docs/evaluate.md) for API models,
reasoning models and every option, and [docs/vllm.md](docs/vllm.md) for the serving configs.

## Reproduce WellLogLLM

The `welllog-llm-grpo` profile builds the prompts of the post-training layout (with DFS) and runs the two-stage multi-well
and cross-formation pipeline, including the stage-2 synthesis. It serves the post-trained K2-Horizon checkpoints:

| Model | Checkpoint | NVIDIA config | AMD (ROCm) config |
|---|---|---|---|
| K2-Horizon-7B post-trained | [sambal/k2-horizon-7b-grpo-checkpoint-200](https://huggingface.co/sambal/k2-horizon-7b-grpo-checkpoint-200) | `nvidia/k2-horizon-7b-grpo` | `k2-horizon-7b-grpo` |
| K2-Horizon-3.7B post-trained | [sambal/k2-horizon-3.7b-grpo-checkpoint-320](https://huggingface.co/sambal/k2-horizon-3.7b-grpo-checkpoint-320) | `nvidia/k2-horizon-3.7b-grpo` | `k2-horizon-3.7b-grpo` |

```bash
hf download sambal/k2-horizon-7b-grpo-checkpoint-200 --local-dir models/k2-horizon-7b-grpo
welllogbench serve --vllm-config nvidia/k2-horizon-7b-grpo --model models/k2-horizon-7b-grpo --port 8000 \
    -- --data-parallel-size 8                                    # one copy per GPU of an 8-GPU node
welllogbench run --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/k2-horizon-7b-grpo \
    --run-dir runs/k2h7b --numerical-endpoint http://localhost:8001/v1
```

- **NVIDIA** (`configs/vllm/nvidia/`): vLLM >= 0.30, which has a native K2-Horizon model and its `k2_horizon` reasoning
  parser. A copy of either model fits on one 80 GB GPU with the full 262,144-token context; `data_parallel_size` (or
  `-- --data-parallel-size N`) runs one copy per GPU behind one port.
- **AMD** (`configs/vllm/`): the recipe the paper's numbers were produced with, on ROCm: the Transformers backend with
  the model's own code, two GPUs per copy, the validated vLLM build `0.1.dev19253+g5f76ae224` with transformers 5.14.1.
  `welllogbench serve` refuses vLLM 0.21.x, which replaces K2-Horizon's grouped RMSNorm.
- Both configs serve the name the profile pins (`k2think-horizon7b-grpo`). `--tokenizer <checkpoint dir>` budgets prompts
  with the model's own tokenizer, as in the published runs.
- Notes union is on by default: each formation's processing notes are stated once instead of in every lithological
  interval (shorter prompts; scores unchanged in a full-benchmark validation). `--no-notes-union` turns it off, as in
  the paper's runs.
- COSTA and Danish prompts state depths in ft, GeoLink prompts in m.

The paper's WellLogLLM rows add GRCO experience rules at inference time, which are not part of this repository. Details:
[docs/reproduce.md](docs/reproduce.md).

## Your own wells

WellLogLLM answers questions about any well Petrophys can read, in a page on your own computer or from the command
line. Either way Petrophys interprets your logs into the benchmark's context layout and the benchmark's own pipeline
answers: for WellLogLLM, the post-trained prompt builder with Dynamic Feature Selection.

### In a page: `welllogbench ui`

```bash
pip install -e ".[wells]"                                     # Petrophys
welllogbench ui --endpoint http://localhost:8000/v1 --open    # http://localhost:7870
```

<p align="center">
  <img src="docs/images/ui-viewer.png" alt="The WellLogLLM page's log viewer: lithology and formations, the measured logs, Petrophys's results, the mineral volumes and the flags" width="860">
</p>

The page works as a conversation, with your conversations listed on the left:

1. **Upload a LAS file**, or pick an example well. The page checks each file as it comes in: the LAS file, the
   formation tops, the lithology if you have it. A table it cannot use is refused with the reason and the layout it
   should have. A well without tops is asked about as one interval.
2. **Say the reservoir type and check the settings.** Before Petrophys interprets the well, the page asks whether the
   reservoir is clastic or carbonate and lists the values Petrophys will use: the clay endpoints, the matrix, Rw, the
   saturation exponents, the cutoffs. Any of them can be changed.
3. **See what Petrophys did.** The logs in a viewer you can move through, zoom and read values from; the steps
   Petrophys ran; its warnings; the formations; the context documents. When no lithology is uploaded, the page says
   that Petrophys worked it out with its mineral solver.
4. **Ask** about a formation, pick two or more formations to compare them, or add wells and compare a formation
   across them. Each answer shows its stages: the keys Dynamic Feature Selection keeps, the prompt as it is sent,
   and the answer as it is written.

<p align="center">
  <img src="docs/images/ui-answer.png" alt="A question answered in the WellLogLLM page: the Petrophys contexts, the keys kept, the prompt and the answer" width="820">
</p>

See [docs/ui.md](docs/ui.md).

### From the command line: `welllogbench wells`

```bash
welllogbench wells context my_logs/ --out my_wells --name myfield --formations formation_tops.csv \
    --setting rw=0.07 --setting rw_meas_temp="230 degF"
welllogbench wells ask --data my_wells --category porosity --well 30_6-5 --formation "BRENT GP" \
    --question "How does effective porosity vary through the Brent Group, and which intervals have the best porosity?" \
    --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/k2-horizon-7b-grpo \
    --run-dir runs/my_wells
```

Your questions are written in the benchmark's record format and the same profiles answer them. Multi-well
(`--type multi --wells ...`) and cross-formation (`--type cross --formations ...`) questions work the same way, and
`--questions FILE.jsonl` adds many at once. See [docs/wells.md](docs/wells.md).

## Scoring

The **reference judge** (GPT-5) scores each answer against the expert reference; the **numerical judge**
(Qwen3-Next-80B-A3B-Instruct) checks depths, cutoffs and derived values against the context statistics. The 13
sub-metrics are grouped into four rubrics:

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
| private40 | 429 | held out | the leaderboard on [welllogbench.com](https://welllogbench.com/leaderboard) |

To appear on the leaderboard, answer all 1,075 questions, write the submission file and upload it:

```bash
welllogbench run --profile full-context ... --mode infer --run-dir runs/my-model       # all questions, both splits
welllogbench submit-file --run-dir runs/my-model --model-name my-model                 # -> runs/my-model/submission.jsonl
```

Then sign in on [welllogbench.com](https://welllogbench.com), open **Submit**, choose the split, and upload
`submission.jsonl`. Submissions are reviewed and scored on the held-out references; their status shows on the site. See
[docs/leaderboard.md](docs/leaderboard.md).

Overall scores (0–100) reported in the paper (public: Table 2; private: Table 27; K2-Horizon base models: Table 18).
External models and base models use the full context; post-trained models use DFS.

| Model | Params | Public | Private |
|---|---|---|---|
| GPT-5.6 Luna (high) | — | 71.8 | 70.9 |
| DeepSeek V4.1 Flash | 763B | 67.4 | 67.6 |
| WellLogLLM-27B (Qwen3.5-27B, ours) | 27B | 67.0 | 66.9 |
| WellLogLLM-7B (K2-Horizon-7B, ours) | 7B | 66.6 | 66.6 |
| Gemini 2.5 Pro | — | 65.8 | 66.1 |
| K2-Horizon-7B post-trained (ours) | 7B | 65.8 | 65.6 |
| Qwen3.8-27B | 27B | 65.7 | 64.8 |
| Kimi-K2.6 | 1T | 65.0 | 65.7 |
| WellLogLLM-3.7B (K2-Horizon-3.7B, ours) | 3.7B | 64.6 | 64.7 |
| GPT-5 | — | 64.4 | 64.5 |
| K2-Horizon-3.7B post-trained (ours) | 3.7B | 63.9 | 64.3 |
| Gemini 3.8 Flash (high) | — | 62.9 | 62.9 |
| Gemma 4 31B IT | 31B | 60.2 | 60.1 |
| Qwen3.5-27B base | 27B | 58.1 | 58.2 |
| K2-Horizon-7B base | 7B | 57.9 | 56.6 |
| K2-Horizon-3.7B base | 3.7B | 54.4 | 54.0 |

The post-trained rows are the checkpoints this repository serves and evaluates (`welllog-llm-grpo`). All rows:
[docs/leaderboard.md](docs/leaderboard.md).

## Cluster runs

For large runs, build a work queue on a shared filesystem and start one `worker` per node; each worker serves the model
locally and drains the queue (any scheduler; a Slurm array example is included):

```bash
welllogbench queue build --profile welllog-llm-grpo --run-dir /shared/runs/k2h7b --tokenizer /models/k2-horizon-7b-grpo
welllogbench worker --run-dir /shared/runs/k2h7b --vllm-config nvidia/k2-horizon-7b-grpo --model /models/k2-horizon-7b-grpo \
    --replicas 8                                                 # on each node: 8 servers, one per GPU
welllogbench queue status --run-dir /shared/runs/k2h7b
welllogbench run --run-dir /shared/runs/k2h7b --mode eval --judge-mode batch --numerical-endpoint http://judge:8001/v1
```

See [docs/cluster.md](docs/cluster.md).

## Repository layout

```
welllogbench/            harness: cli, infer, stage2, answers, judges, score, submit, serve, fleet, benchmark, profiles, wells, trace
welllogbench/ui/         the WellLogLLM page: its server, the Petrophys side, the settings, the log viewer's data, the page itself
welllogbench/engines/    prompt engines that produced the paper's results (see engines/README.md)
welllogbench/judge/      judge prompts (system prompt + user template per judge) and judge internals
configs/profiles/        full-context, dfs, welllog-llm-grpo
configs/vllm/            vLLM serving configs: AMD/ROCm (the paper's recipe) and nvidia/ (CUDA, vLLM >= 0.30)
scripts/cluster/         Slurm array example for queue workers
data/                    downloaded benchmark data (see data/README.md)
docs/                    data, evaluate, reproduce, vllm, scoring, leaderboard, cluster, wells, ui
tests/                   golden-prompt, end-to-end, multi-worker, own-wells, page and unit tests (mock server, no GPUs or keys)
```

Tests (after `welllogbench download`): `python tests/test_units.py`, `python tests/test_prompt_golden.py`,
`python tests/test_end_to_end_mock.py`, `python tests/test_fleet_mock.py`, and `python tests/test_wells.py` and
`python tests/test_ui.py` (both need the `wells` extra).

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
