<p align="center">
  <a href="https://welllogbench.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/assets/welllogbench-lockup-dark.png">
      <img src=".github/assets/welllogbench-lockup.png" alt="WellLogBench" width="440">
    </picture>
  </a>
</p>

<h3 align="center">🎉 Accepted at ICLR 2027</h3>

<p align="center">
  <b>An expert-reviewed benchmark and post-trained models for well-log interpretation.</b><br>
  Evaluate any model on 1,075 expert-reviewed questions, reproduce WellLogLLM, and ask it about your own wells.
</p>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/%F0%9F%8E%89%20Accepted%20at-ICLR%202027-0b5394" alt="Accepted at ICLR 2027"></a>
  <a href="https://arxiv.org/abs/2612.29327"><img src="https://img.shields.io/badge/arXiv-2612.29327-b31b1b?logo=arxiv&amp;logoColor=white" alt="Paper on arXiv"></a>
  <a href="https://welllogbench.com"><img src="https://img.shields.io/badge/WellLogBench-welllogbench.com-1f78b4" alt="WellLogBench website"></a>
  <a href="https://welllogbench.com/leaderboard"><img src="https://img.shields.io/badge/leaderboard-welllogbench.com-1f78b4" alt="Leaderboard"></a>
  <a href="https://welllogbench.com/blog"><img src="https://img.shields.io/badge/blog-welllogbench.com%2Fblog-1f78b4" alt="Blog"></a>
</p>

<p align="center">
  <a href="https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-WellLogBench-yellow" alt="Dataset"></a>
  <a href="https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20model-WellLogLLM--3.7B-6a3d9a" alt="WellLogLLM-3.7B"></a>
  <a href="https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B-GGUF"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-WellLogLLM--3.7B-6a3d9a" alt="WellLogLLM-3.7B GGUF"></a>
</p>

<p align="center">
  <a href="https://welllogbench.com/petrophys/"><img src="https://img.shields.io/badge/Petrophys-welllogbench.com%2Fpetrophys-2a9d8f" alt="Petrophys website"></a>
  <a href="https://github.com/sambalshikhar/petrophys"><img src="https://img.shields.io/badge/GitHub-sambalshikhar%2Fpetrophys-181717?logo=github" alt="Petrophys on GitHub"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey" alt="License: CC BY 4.0"></a>
</p>

<p align="center">
  <a href="https://welllogbench.com"><img src=".github/assets/welllogbench-open-stack.gif" alt="An open stack for well-log interpretation: a raw well log goes through Petrophys, WellLogLLM and PetroHarness to a complete interpretation, and WellLogBench grades the answer against experts" width="100%"></a>
</p>

<p align="center">
  <img src=".github/assets/developed-by.png" alt="Developed by MBZUAI Institute of Foundation Models and Inception42" width="460">
</p>

<p align="center">
  <a href="#news">News</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#leaderboard">Leaderboard</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#evaluate-your-model">Evaluate your model</a> ·
  <a href="#submit-a-model">Submit a model</a> ·
  <a href="#reproduce-welllogllm">Reproduce WellLogLLM</a> ·
  <a href="#your-own-wells">Your own wells</a> ·
  <a href="#scoring">Scoring</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#citation">Citation</a>
</p>

## News

- **December 2026.** 🎉 The paper is accepted at **ICLR 2027** and is on [arXiv](https://arxiv.org/abs/2612.29327).
- **December 2026.** [WellLogLLM-3.7B](https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B) and its
  [GGUF builds](https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B-GGUF) are released.
- **December 2026.** The reference judge is now **Qwen4-35B-A3B**, an open-weight model: GPT-5, the paper's judge, was
  retired on 11 December 2026. The [leaderboard](#leaderboard) is judged again with it.
- **December 2026.** Reference answers **revised_5**: 246 public60 GeoLink multi-well and cross-formation references
  were checked against the contexts and corrected.

## Overview

WellLogBench tests whether a language model can interpret well logs: the long, multivariate, depth-indexed measurements
used to find hydrocarbon-bearing zones and characterize reservoirs. This repository holds the data loader, the
evaluation harness and the WellLogLLM reproduction of the paper
[*Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation*](https://arxiv.org/abs/2612.29327)
(ICLR 2027), and the tools to run WellLogLLM on wells of your own.

| | |
|---|---|
| **Questions** | 1,075, expert-reviewed: **public60** (646, reference answers included) and **private40** (429, reference answers held out for the leaderboard) |
| **Wells** | 40 public wells in 3 basins: GeoLink (North Sea, mixed clastic and carbonate), COSTA (Middle Eastern carbonate) and Danish (mostly Upper Cretaceous to Danian chalk) |
| **Categories** | porosity, permeability, saturation, lithology, hydrocarbon, numerical and QC |
| **Reasoning levels** | single-formation (347), multi-well (424) and cross-formation (304); multi-well and cross-formation questions are answered in two stages: one analysis per well or formation, then a synthesis |
| **Contexts** | [Petrophys](https://welllogbench.com/petrophys/) turns raw LAS logs into compact, lithology-aware statistics per well, formation and lithology group; models answer from these contexts. With **Dynamic Feature Selection (DFS)** the model first sees the context's schema, selects the keys it needs, and answers from the reduced context (up to 70% fewer input tokens) |
| **Well data** | the LAS files, formation tables and lithology codes are in the dataset's [`wells/`](https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench/tree/main/wells) folder; sources and terms in [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md) |
| **Reference answers** | version revised_5 (December 2026) |

The derived logs behind the contexts come from `petrophys.interpret(las, context_profile=...)` with the basin's profile
(`"geolink"`, `"costa"` or `"danish"`), and the formations from each basin's formation table: see
[docs/data.md](docs/data.md).

### The open stack

<table>
<tr>
<td width="25%" valign="top" align="center">
<a href="https://welllogbench.com/petrophys/"><img src=".github/assets/petrophys-logo.png" alt="Petrophys" height="40"></a><br><br>
Turns raw well logs into structured, traceable context: the input every model here answers from.<br>
<a href="https://welllogbench.com/petrophys/">website</a> · <a href="https://github.com/sambalshikhar/petrophys">GitHub</a>
</td>
<td width="25%" valign="top" align="center">
<a href="https://welllogbench.com"><img src=".github/assets/welllogbench-wordmark.png" alt="WellLogBench" height="40"></a><br><br>
This repository: grades every answer against expert-reviewed references.<br>
<a href="https://welllogbench.com">website</a> · <a href="https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench">dataset</a>
</td>
<td width="25%" valign="top" align="center">
<a href="https://welllogbench.com"><img src=".github/assets/welllogllm-lockup.png" alt="WellLogLLM" height="40"></a><br><br>
Post-trained models that reason over the evidence; only WellLogLLM-3.7B is released, with GGUF builds.<br>
<a href="https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B">model</a> · <a href="https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B-GGUF">GGUF</a>
</td>
<td width="25%" valign="top" align="center">
<a href="https://welllogbench.com/petroharness/"><img src=".github/assets/petroharness-logo.png" alt="PetroHarness" height="40"></a><br><br>
An agentic harness that makes formation evaluation auditable and more accurate.<br>
<a href="https://welllogbench.com/petroharness/">website</a> · <a href="https://github.com/sambalshikhar/petroharness">GitHub</a>
</td>
</tr>
</table>

## Leaderboard

Overall score (0–100) of 14 models, ranked by the **Qwen4-35B-A3B** reference judge on the whole benchmark. The last
column is the score reported in the paper, by its GPT-5 judge.

| # | Model | Context | public60 | private40 | **All (1,075)** | GPT-5, paper |
|:-:|---|:-:|:-:|:-:|:-:|:-:|
| 1 | GPT-5.6 Luna | Full | 70.9 | 70.3 | **70.7** | 71.4 |
| 2 | DeepSeek V4.1 Flash | Full | 67.7 | 67.7 | **67.7** | 67.4 |
| 3 | WellLogLLM-27B | DFS | 67.6 | 67.8 | **67.7** | 66.9 |
| 4 | Kimi-K2.6 | Full | 65.8 | 66.5 | **66.1** | 65.3 |
| 5 | WellLogLLM-7B | DFS | 65.6 | 65.0 | **65.3** | 66.6 |
| 6 | Qwen3.8-27B | Full | 64.5 | 63.9 | **64.2** | 65.4 |
| 7 | Gemini 2.5 Pro | Full | 63.7 | 64.5 | **64.0** | 65.9 |
| 8 | Gemini 3.8 Flash | Full | 62.8 | 62.9 | **62.9** | 62.9 |
| 9 | WellLogLLM-3.7B | DFS | 62.0 | 61.7 | **61.9** | 64.6 |
| 10 | Gemma 4 31B IT | Full | 60.0 | 60.0 | **60.0** | 60.1 |
| 11 | Qwen3.5-27B base | Full | 57.0 | 57.1 | **57.1** | 58.1 |
| 12 | K2-Horizon-7B base | DFS | 56.6 | 55.7 | **56.2** | 57.4 |
| 13 | Qwen3.5-27B base | DFS | 54.6 | 54.6 | **54.6** | 56.3 |
| 14 | K2-Horizon-3.7B base | DFS | 49.3 | 48.8 | **49.1** | 54.2 |

**Full** = the full structured context; **DFS** = Dynamic Feature Selection. WellLogLLM-27B, -7B and -3.7B are
post-trained from Qwen3.5-27B, K2-Horizon-7B and K2-Horizon-3.7B; only **WellLogLLM-3.7B** is released. Qwen3.8-27B is scored on the 1,053 questions it
answered. The GPT-5 scores per split are in
[docs/leaderboard.md](docs/leaderboard.md), with the paper's scores of more models.

> [!NOTE]
> **GPT-5 has been retired.** GPT-5, the reference judge of the paper, was retired by OpenAI on **11 December 2026**
> and can no longer be called, so its scores can neither be reproduced nor extended to new submissions. WellLogBench
> therefore moves to **Qwen4-35B-A3B**, an open-weight model, so that the benchmark no longer relies on closed-source
> models. The GPT-5 scores are kept for reference; they were judged against the previous version of the reference
> answers (revised_4). Scores from the two judges should not be compared with each other.

## Getting started

### Install

```bash
git clone https://github.com/sambalshikhar/WelllLogBench.git && cd WelllLogBench
pip install -e .                   # Python >= 3.10; the `welllogbench` command
pip install -e ".[wells]"          # optional: Petrophys, for your own wells
welllogbench download              # the benchmark and its contexts, from Hugging Face into data/
```

vLLM is installed separately, in its own environment if you like: `welllogbench serve` runs the `vllm` on your `PATH`.

### Quickstart

Serve WellLogLLM-3.7B and the two judges, then answer, judge and score the public split:

```bash
# NVIDIA GPUs: configs in configs/vllm/nvidia/
hf download EnergyAI-MBZUAI/WellLogLLM-3.7B --local-dir models/WellLogLLM-3.7B
welllogbench serve --vllm-config nvidia/k2-horizon-3.7b-grpo --model models/WellLogLLM-3.7B --port 8000 --gpus 0
welllogbench serve --vllm-config nvidia/qwen3-next-numerical-judge --port 8001 --gpus 4,5,6,7
welllogbench serve --vllm-config nvidia/qwen4-reference-judge        # on a second 8-GPU node (judge-node), port 8002

welllogbench run --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/WellLogLLM-3.7B \
    --split public60 --run-dir runs/welllogllm-3.7b \
    --judge-base-url http://judge-node:8002/v1 --numerical-endpoint http://localhost:8001/v1
```

- **Results** land in `runs/welllogllm-3.7b/`: `RESULTS.md` (the score table), `results.json` and
  `scores_per_answer.csv`.
- **Re-running** the same command resumes where it stopped. `--limit 1` runs a smoke test: one question per basin,
  reasoning level and category.
- **The reference judge** config runs four copies of Qwen4-35B-A3B on eight GPUs, as in the leaderboard's judging; with
  `data_parallel_size: 1` in a copy of it, one copy runs on two 80 GB GPUs. No API key is needed.

<details>
<summary><b>All commands</b></summary>

| Command | Does |
|---|---|
| `download` / `setup-data` | fetch the dataset / verify and unpack the context archives |
| `serve` | start a vLLM server from a config in `configs/vllm/` (`--dry-run` prints the command) |
| `run` | inference (`--mode infer`), judging and scoring (`--mode eval`), or both (default) |
| `queue`, `worker` | multi-node runs: a work queue on a shared filesystem and one worker per node ([docs/cluster.md](docs/cluster.md)) |
| `submit-file` | write the leaderboard submission file of a run |
| `scores` | recompute the score tables of a run from its judge files |
| `wells` | your own wells: Petrophys contexts from your logs, your questions, answers (`context`, `add`, `ask`, `list`) |
| `ui` | your own wells in a page on your computer |

</details>

## Evaluate your model

Any model behind an OpenAI-compatible endpoint (vLLM, SGLang or an API provider) runs with one of two profiles:

| Profile | Context | Use |
|---|---|---|
| `full-context` | the full structured context | the leaderboard setting for external models |
| `dfs` | Dynamic Feature Selection | smaller prompts: the model selects the context keys it needs first |

```bash
cp configs/vllm/custom-model.example.yaml my-model.yaml      # model, served_model_name, tensor_parallel_size
welllogbench serve --vllm-config my-model.yaml --port 8000
welllogbench run --profile full-context --served-model-name my-model --endpoint http://localhost:8000/v1 \
    --tokenizer /path/to/my-model --split public60 --run-dir runs/my-model --judge-base-url http://judge-node:8002/v1 \
    --numerical-endpoint http://localhost:8001/v1
```

`--tokenizer` is the model's checkpoint folder: prompts are then trimmed by the model's own token count. Pass
`--max-model-len` when your server's context is shorter than the profile's (262,144 tokens): contexts are trimmed
to fit. Several `--endpoint` URLs shard the work across servers. API models, reasoning models and every option:
[docs/evaluate.md](docs/evaluate.md); the serving configs: [docs/vllm.md](docs/vllm.md).

## Submit a model

The private split's questions and contexts come with the dataset, like the public ones; only its expert reference
answers are held out. A model can answer the private questions, but only the WellLogBench team can judge the answers.
The private score shows whether a public score holds on references nobody outside the team has seen: for the 14 models
of the leaderboard, the two differ by 0.9 points at most under the Qwen4 judge.

1. **Answer the questions.** Any profile works. `--mode infer` only answers, so no judge is needed:

   ```bash
   welllogbench run --profile full-context --served-model-name my-model \
       --endpoint http://localhost:8000/v1 --mode infer --run-dir runs/my-model \
       --split private40             # leave --split out to answer both splits
   ```

2. **Write the submission file.**

   ```bash
   welllogbench submit-file --run-dir runs/my-model --model-name my-model
   ```

   `runs/my-model/submission.jsonl` holds one line per answered question (`qa_id`, `question`, `answer`, `type`,
   `basin`, `category`, `split`). `submission_summary.json` counts the answers per split and lists the questions left
   without a usable answer (empty, shorter than 200 characters, or unfinished). These count as missing, so check that
   private40 shows 429 of 429 before you upload.

3. **Upload it** on the [leaderboard page](https://welllogbench.com/leaderboard): sign up with your email (or sign in),
   then submit with:

   | Field | What to enter |
   |---|---|
   | Model Name | the name of your model |
   | Organization | your university or company, or "Independent" |
   | Model Type | open-source or closed-source |
   | Leaderboard Split | **Private split** for the held-out score, or **Public split** |
   | Description / Notes | optional: the architecture, the training, the settings |
   | Results File | `submission.jsonl` (`.jsonl`, `.json` or `.zip`; up to 50 MB, a full file is about 20 MB) |

**After you submit**

- **Limit.** 2 submissions in 30 days for each person, each organization and each model name.
- **Scoring.** The WellLogBench team scores the submission internally against the held-out reference answers, with the
  leaderboard's judges: the Qwen4-35B-A3B reference judge and the numerical judge, with the settings of this repository.
- **Results.** The scores (Overall, RA, Trust, Style, RQ) are sent to the email address you signed up with.
- **On the leaderboard.** A submission whose Overall beats the model's last score and enters the top 10 is shown on the
  [leaderboard](https://welllogbench.com/leaderboard) with its model name and organization. Your name, email and notes
  are not shown.

## Reproduce WellLogLLM

The `welllog-llm-grpo` profile builds the prompts of the post-training layout (with DFS) and runs the two-stage
multi-well and cross-formation pipeline, including the stage-2 synthesis.

| Model | Checkpoint | NVIDIA config | AMD (ROCm) config |
|---|---|---|---|
| WellLogLLM-3.7B (post-trained K2-Horizon-3.7B) | [EnergyAI-MBZUAI/WellLogLLM-3.7B](https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B) ([GGUF](https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B-GGUF)) | `nvidia/k2-horizon-3.7b-grpo` | `k2-horizon-3.7b-grpo` |

```bash
hf download EnergyAI-MBZUAI/WellLogLLM-3.7B --local-dir models/WellLogLLM-3.7B
welllogbench serve --vllm-config nvidia/k2-horizon-3.7b-grpo --model models/WellLogLLM-3.7B --port 8000 \
    -- --data-parallel-size 8                                    # one copy per GPU of an 8-GPU node
welllogbench run --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/WellLogLLM-3.7B \
    --run-dir runs/welllogllm-3.7b --judge-base-url http://judge-node:8002/v1 --numerical-endpoint http://localhost:8001/v1
```

- **NVIDIA:** vLLM >= 0.30, which has a native K2-Horizon model; one copy fits on one 80 GB GPU with the full
  262,144-token context.
- **AMD:** the ROCm recipe the paper's numbers were produced with, two GPUs per copy, on the validated vLLM build.

In the paper, the GRPO checkpoint evaluated this way scores 63.9 on public60 and 64.3 on private40 (GPT-5 judge). The
prompt details, the serving recipes and the validated versions: [docs/reproduce.md](docs/reproduce.md).

## Your own wells

WellLogLLM answers questions about any well Petrophys can read, in a page on your own computer or from the command
line. Petrophys interprets your logs into the benchmark's context layout once; the model selects the context keys the
question needs and answers in one pass.

<p align="center">
  <img src="docs/images/ui-well.png" alt="The WellLogLLM page: the conversations on the left, a well's card with the log viewer, and the question box under it" width="860">
</p>

<p align="center"><sub>Example well 30/6-5: GeoLink data, provided by GEOLINK under NLOD 2.0. See <a href="THIRD_PARTY_DATA.md">THIRD_PARTY_DATA.md</a>.</sub></p>

### In a page: `welllogbench ui`

```bash
pip install -e ".[wells]"          # Petrophys
welllogbench download              # the prompt templates come with the benchmark data
hf download EnergyAI-MBZUAI/WellLogLLM-3.7B --local-dir models/WellLogLLM-3.7B
welllogbench serve --vllm-config nvidia/k2-horizon-3.7b-grpo --model models/WellLogLLM-3.7B --port 8000 --gpus 0
welllogbench ui --endpoint http://localhost:8000/v1 --open     # http://localhost:7870
```

1. **Upload a LAS file**, or pick an example well. Each file is checked as it comes in: the LAS file, the formation
   tops, the lithology if you have it.
2. **Say the reservoir type and check the settings**: the clay endpoints, the matrix, Rw, the saturation exponents and
   the cutoffs Petrophys will use. Any of them can be changed.
3. **See what Petrophys did**: the logs in a viewer, the steps it ran, its warnings, the formations, the context
   documents.
4. **Ask** about one formation, formations of a well compared, or wells compared on a formation they share. Each answer
   shows its stages: the keys DFS keeps, the prompt as sent, the answer as written.

<table>
<tr>
<td width="50%" valign="top" align="center">
<img src="docs/images/ui-setup.png" alt="Setting up a well in the conversation: the formation tops read and checked, the lithology, the reservoir type, and the values Petrophys will use"><br>
Setting up a well: every upload is checked, then the reservoir type and the values Petrophys will use.
</td>
<td width="50%" valign="top" align="center">
<img src="docs/images/ui-answer.png" alt="A question answered in the WellLogLLM page: the Petrophys contexts, the keys kept, the prompt and the answer"><br>
An answer with its stages: the contexts, the keys kept, the prompt, the answer.
</td>
</tr>
</table>

The page is served to your own computer only (`127.0.0.1`) unless you pass `--host`; your files and conversations stay
in the folder given by `--runs` (default `./welllogbench-ui`). Any model behind an OpenAI-compatible endpoint can
answer: for a model other than WellLogLLM, choose `dfs` or `full-context` under **Model**. See [docs/ui.md](docs/ui.md).

### From the command line: `welllogbench wells`

```bash
welllogbench wells context my_logs/ --out my_wells --name myfield --formations formation_tops.csv \
    --setting rw=0.07 --setting rw_meas_temp="230 degF"
welllogbench wells ask --data my_wells --category porosity --well 30_6-5 --formation "BRENT GP" \
    --question "How does effective porosity vary through the Brent Group, and which intervals have the best porosity?" \
    --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/WellLogLLM-3.7B \
    --run-dir runs/my_wells
```

Your questions are written in the benchmark's record format and the same profiles answer them; multi-well
(`--type multi --wells ...`) and cross-formation (`--type cross --formations ...`) questions work the same way. See
[docs/wells.md](docs/wells.md).

## Scoring

Two judges score every answer. The **reference judge**, Qwen4-35B-A3B (open weights, served by you with
`configs/vllm/nvidia/qwen4-reference-judge.yaml`), compares it with the expert reference; the **numerical judge**,
Qwen3-Next-80B-A3B-Instruct, checks depths, cutoffs and derived values against the context statistics. Their 13
sub-metrics form four rubrics:

| Rubric | Sub-metrics |
|---|---|
| RA (Response Adequacy) | Accuracy, Petrophysical Claims, Conclusion, Coverage (against the reference) |
| Trust (Trustworthiness) | Faithfulness, Numerical Accuracy (numerical judge), Data Limitations, Log Utilization |
| Style | Clarity, Conciseness, Repetition |
| RQ (Petrophysical Reasoning Quality) | Claims and Chain of Thought, judged without the reference |

<p align="center"><b>Overall (W) = 0.4·RA + 0.2·(Trust + Style + RQ)</b></p>

W is computed per answer and averaged over a split, on a 0–100 scale. Only public60 is judged locally; private40 is
scored by the team ([Submit a model](#submit-a-model)). The judge settings: [docs/scoring.md](docs/scoring.md).

## Documentation

| Page | Covers |
|---|---|
| [docs/data.md](docs/data.md) | the dataset's files, the derived logs, the formations |
| [docs/evaluate.md](docs/evaluate.md) | profiles, serving, every `run` option, API models, the run directory |
| [docs/scoring.md](docs/scoring.md) | the judges, rubrics and Overall, the reference judge's settings and modes |
| [docs/leaderboard.md](docs/leaderboard.md) | the splits, submitting, the leaderboard with the paper's scores |
| [docs/reproduce.md](docs/reproduce.md) | WellLogLLM: the steps, what the profile does, exact prompts, serving |
| [docs/vllm.md](docs/vllm.md) | the vLLM configs (NVIDIA and AMD) and their schema |
| [docs/cluster.md](docs/cluster.md) | multi-node runs: a work queue, one worker per node, a Slurm example |
| [docs/wells.md](docs/wells.md) | your own wells from the command line |
| [docs/ui.md](docs/ui.md) | the WellLogLLM page |

<details>
<summary><b>Repository layout and tests</b></summary>

```
welllogbench/            harness: cli, infer, stage2, answers, judges, score, submit, serve, fleet, benchmark, profiles, wells, trace
welllogbench/ui/         the WellLogLLM page: its server, the Petrophys side, the settings, the log viewer's data, the page itself
welllogbench/engines/    prompt engines that produced the paper's results (see engines/README.md)
welllogbench/judge/      judge prompts (system prompt + user template per judge) and judge internals
configs/profiles/        full-context, dfs, welllog-llm-grpo
configs/vllm/            vLLM serving configs: AMD/ROCm (the paper's recipe) and nvidia/ (CUDA: the model and both judges)
scripts/cluster/         Slurm array example for queue workers
data/                    downloaded benchmark data (see data/README.md)
docs/                    data, evaluate, scoring, leaderboard, reproduce, vllm, cluster, wells, ui
tests/                   golden-prompt, end-to-end, multi-worker, own-wells, page and unit tests (mock server, no GPUs or keys)
```

Tests, after `welllogbench download` (the last two need the `wells` extra):

```bash
python tests/test_units.py && python tests/test_prompt_golden.py && python tests/test_end_to_end_mock.py && \
python tests/test_fleet_mock.py && python tests/test_wells.py && python tests/test_ui.py
```

</details>

## Citation

*Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation.* International Conference
on Learning Representations (ICLR), 2027. [arXiv:2612.29327](https://arxiv.org/abs/2612.29327)

Sambal Shikhar<sup>1</sup>, Lee Ming Xiang<sup>2</sup>, Zhaksylyk Kabashev<sup>1</sup>, Jean Lahoud<sup>1</sup>,
Sandesh Bharadwaj<sup>1</sup>, Sunil Kumar Sahu<sup>2</sup>, Onkar Pandit<sup>2</sup>, Martin Takáč<sup>1</sup>,
Rao Muhammad Anwer<sup>1</sup>, Federico Castanedo<sup>2</sup>, Hisham Cholakkal<sup>1</sup>

<sup>1</sup>Mohamed Bin Zayed University of Artificial Intelligence · <sup>2</sup>Inception42, UAE

```bibtex
@inproceedings{shikhar2027welllogbench,
  title     = {Expert-Reviewed Benchmark and Domain-Specialized {LLM} for Subsurface Well-Log Interpretation},
  author    = {Shikhar, Sambal and Lee, Ming Xiang and Kabashev, Zhaksylyk and Lahoud, Jean and Bharadwaj, Sandesh and
               Sahu, Sunil Kumar and Pandit, Onkar and Tak{\'a}{\v{c}}, Martin and Anwer, Rao Muhammad and
               Castanedo, Federico and Cholakkal, Hisham},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  eprint    = {2612.29327},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2612.29327}
}
```

If you use the benchmark, also credit the sources of its well data: [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md) lists
the references and the statements their licences ask for.

## License

The code, the documentation and the benchmark's questions, reference answers and contexts are released under the
[Creative Commons Attribution 4.0 International license](LICENSE) (CC BY 4.0).

The well data they were built from keep their suppliers' terms and attributions, which CC BY 4.0 does not replace:

| Data | Supplier | Terms |
|---|---|---|
| GeoLink | GEOLINK; Norwegian Offshore Directorate | Norwegian Licence for Open Government Data (NLOD) 2.0 |
| COSTA | Costa Gomes, Geiger and Arnold, Heriot-Watt University | CC BY |
| Danish | Geological Survey of Denmark and Greenland (GEUS) | GEUS's terms for free Danish subsurface data; formation tops CC BY 4.0 |

Contains data under the Norwegian licence for Open Government data (NLOD) distributed by GEOLINK and by the Norwegian
Offshore Directorate. The full notices, what WellLogBench changed, the terms of the pictures and of the K2-Horizon base
models (Apache License 2.0) are in [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md).
