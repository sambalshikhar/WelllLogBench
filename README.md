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
  Evaluate any model on 1,075 expert-reviewed questions, reproduce WellLogLLM, and ask it about your own wells.<br>
  The paper is accepted at <b>ICLR 2027</b>.
</p>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/ICLR-2027-0b5394" alt="ICLR 2027"></a>
  <a href="https://welllogbench.com"><img src="https://img.shields.io/badge/WellLogBench-welllogbench.com-1f78b4" alt="WellLogBench website"></a>
  <a href="https://welllogbench.com/leaderboard"><img src="https://img.shields.io/badge/leaderboard-welllogbench.com-1f78b4" alt="Leaderboard"></a>
  <a href="https://welllogbench.com/blog"><img src="https://img.shields.io/badge/blog-welllogbench.com%2Fblog-1f78b4" alt="Blog"></a>
  <a href="https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20dataset-WellLogBench-yellow" alt="Dataset"></a>
</p>

<p align="center">
  <a href="https://welllogbench.com/petrophys/"><img src="https://img.shields.io/badge/Petrophys-welllogbench.com%2Fpetrophys-2a9d8f" alt="Petrophys website"></a>
  <a href="https://github.com/sambalshikhar/petrophys"><img src="https://img.shields.io/badge/GitHub-sambalshikhar%2Fpetrophys-181717?logo=github" alt="Petrophys on GitHub"></a>
  <a href="https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20model-WellLogLLM--3.7B-6a3d9a" alt="WellLogLLM-3.7B"></a>
  <a href="https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B-GGUF"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-WellLogLLM--3.7B-6a3d9a" alt="WellLogLLM-3.7B GGUF"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776ab" alt="Python 3.10+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey" alt="License: CC BY 4.0"></a>
</p>

<p align="center">
  <a href="https://welllogbench.com"><img src=".github/assets/welllogbench-open-stack.gif" alt="An open stack for well-log interpretation: a raw well log goes through Petrophys, WellLogLLM and PetroHarness to a complete interpretation, and WellLogBench grades the answer against experts" width="100%"></a>
</p>

<p align="center">
  <img src=".github/assets/developed-by.png" alt="Developed by MBZUAI Institute of Foundation Models and Inception42" width="460">
</p>

This repository holds the data loader, evaluation harness and WellLogLLM reproduction for the paper *Expert-Reviewed
Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation* (Shikhar et al., ICLR 2027), and the tools to run
WellLogLLM on wells of your own.

| To | Read |
|---|---|
| score a model on the benchmark | [Quickstart](#quickstart) and [Evaluate any model](#evaluate-any-model) |
| reproduce WellLogLLM's results | [Reproduce WellLogLLM](#reproduce-welllogllm) |
| ask WellLogLLM about a well of your own | [Your own wells](#your-own-wells): a page in your browser, or the command line |
| put a model on the leaderboard | [The private split and the leaderboard](#the-private-split-and-the-leaderboard) |

## The open stack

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
Post-trained models that reason over the evidence; WellLogLLM-3.7B is open, with GGUF builds.<br>
<a href="https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B">model</a> · <a href="https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B-GGUF">GGUF</a>
</td>
<td width="25%" valign="top" align="center">
<a href="https://welllogbench.com/petroharness/"><img src=".github/assets/petroharness-logo.png" alt="PetroHarness" height="40"></a><br><br>
An agentic harness that makes formation evaluation auditable and more accurate.<br>
<a href="https://welllogbench.com/petroharness/">website</a> · <a href="https://github.com/sambalshikhar/petroharness">GitHub</a>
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
- **Structured contexts**: [Petrophys](https://welllogbench.com/petrophys/) ([GitHub](https://github.com/sambalshikhar/petrophys)) turns raw LAS logs into compact,
  lithology-aware statistics per well, formation and lithology group; models answer from these contexts. The LAS files
  of the 40 wells, their formation tables and the lithology codes are in the dataset's [`wells/`](https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench/tree/main/wells) folder. To get
  the derived logs the contexts were computed from, run `petrophys.interpret(las, context_profile=...)` with the basin's
  profile (`"geolink"`, `"costa"` or `"danish"`): [docs/data.md](docs/data.md#the-derived-logs). The formations come
  from each basin's formation table, for GeoLink the Norwegian Offshore Directorate's picks workbook:
  [docs/data.md](docs/data.md#the-formations).
- **Dynamic Feature Selection (DFS)**: the model first sees only the context's schema with the question, selects the keys
  it needs, and answers from the reduced context (up to 70% fewer input tokens).
- **Public data**: the well data come from GEOLINK and the Norwegian Offshore Directorate (GeoLink), Heriot-Watt
  University (COSTA) and GEUS (Danish), each under its own terms: see [THIRD_PARTY_DATA.md](THIRD_PARTY_DATA.md).
- **Splits**: public60 (646 questions, reference answers included) and private40 (429 questions, reference answers
  held out). You score the public split yourself; the private split is scored through the
  [leaderboard](#the-private-split-and-the-leaderboard).
- **Reference answers**: version revised_5 (December 2026). The GeoLink multi-well and cross-formation references were
  checked against the contexts and corrected (246 public60 references changed).

## Install

```bash
git clone https://github.com/sambalshikhar/WelllLogBench.git && cd WelllLogBench
pip install -e .                   # Python >= 3.10; the `welllogbench` command
pip install -e ".[wells]"          # optional: Petrophys, for your own wells
welllogbench download              # benchmark and contexts from huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench into data/
```

vLLM is installed separately, in its own environment if you like: `welllogbench serve` runs the `vllm` on your `PATH`.

## Quickstart

Serve the model and the two judges, then answer, judge and score the public split:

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

The reference judge config runs four copies of Qwen4-35B-A3B on eight GPUs, as in the leaderboard's judging; with
`data_parallel_size: 1` in a copy of it, one copy runs on two 80 GB GPUs. No API key is needed.

Results land in `runs/welllogllm-3.7b/RESULTS.md` (table), `results.json` and `scores_per_answer.csv`. Every step resumes where it
stopped when you re-run the same command. Add `--limit 1` for a quick smoke test (one question per basin, type and
category).

| Command | Does |
|---|---|
| `download` / `setup-data` | fetch the dataset / verify and unpack the context archives |
| `serve` | start a vLLM server from a config in `configs/vllm/` (`--dry-run` prints the command) |
| `run` | inference (`--mode infer`), judging and scoring (`--mode eval`), or both (default) |
| `queue`, `worker` | multi-node runs: a work queue on a shared filesystem and one worker per node |
| `submit-file` | write the leaderboard submission file of a run (see [the private split](#the-private-split-and-the-leaderboard)) |
| `scores` | recompute the score tables of a run from its judge files |
| `wells` | your own wells: Petrophys contexts from your logs, your questions, answers (`context`, `add`, `ask`, `list`) |
| `ui` | your own wells in a page on your computer: a conversation in which you upload a LAS file, see what Petrophys computed, and ask |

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
    --split public60 --run-dir runs/my-model --judge-base-url http://judge-node:8002/v1 \
    --numerical-endpoint http://localhost:8001/v1
```

Pass `--max-model-len` when your server's context is shorter than the profile's (262,144 tokens); contexts are trimmed to
fit. Several `--endpoint` URLs shard the work across servers. See [docs/evaluate.md](docs/evaluate.md) for API models,
reasoning models and every option, and [docs/vllm.md](docs/vllm.md) for the serving configs.

## Reproduce WellLogLLM

The `welllog-llm-grpo` profile builds the prompts of the post-training layout (with DFS) and runs the two-stage multi-well
and cross-formation pipeline, including the stage-2 synthesis. The post-trained checkpoint is on Hugging Face, with
GGUF builds for llama.cpp and Ollama:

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

- **NVIDIA** (`configs/vllm/nvidia/`): vLLM >= 0.30, which has a native K2-Horizon model and its `k2_horizon` reasoning
  parser. A copy of the model fits on one 80 GB GPU with the full 262,144-token context; `data_parallel_size` (or
  `-- --data-parallel-size N`) runs one copy per GPU behind one port.
- **AMD** (`configs/vllm/`): the recipe the paper's numbers were produced with, on ROCm: the Transformers backend with
  the model's own code, two GPUs per copy, the validated vLLM build `0.1.dev19253+g5f76ae224` with transformers 5.14.1.
  `welllogbench serve` refuses vLLM 0.21.x, which replaces K2-Horizon's grouped RMSNorm.
- Both configs serve the name the profile pins (`k2think-horizon7b-grpo`, the name of the published runs). `--tokenizer <checkpoint dir>` budgets prompts
  with the model's own tokenizer, as in the published runs.
- Notes union is on by default: each formation's processing notes are stated once instead of in every lithological
  interval (shorter prompts; scores unchanged in a full-benchmark validation). `--no-notes-union` turns it off, as in
  the paper's runs.
- COSTA and Danish prompts state depths in ft, GeoLink prompts in m.

In the paper, WellLogLLM-3.7B evaluated this way scores 63.9 on public60 and 64.3 on private40 (GPT-5 judge; see the
[leaderboard](#leaderboard)). Details: [docs/reproduce.md](docs/reproduce.md).

## Your own wells

WellLogLLM answers questions about any well Petrophys can read, in a page on your own computer or from the command
line. Either way Petrophys interprets your logs into the benchmark's context layout and the benchmark's own pipeline
answers: for WellLogLLM, the post-trained prompt builder with Dynamic Feature Selection. There is no agent and no
loop: Petrophys interprets the well once, the model selects the context keys the question needs, and it answers in one
pass.

### In a page: `welllogbench ui`

<p align="center">
  <img src="docs/images/ui-well.png" alt="The WellLogLLM page: the conversations on the left, a well's card with the log viewer, and the question box under it" width="860">
</p>

<p align="center"><sub>Example well 30/6-5: GeoLink data, provided by GEOLINK under NLOD 2.0. See <a href="THIRD_PARTY_DATA.md">THIRD_PARTY_DATA.md</a>.</sub></p>

Serve a model, then start the page:

```bash
pip install -e ".[wells]"          # Petrophys
welllogbench download              # the prompt templates come with the benchmark data
hf download EnergyAI-MBZUAI/WellLogLLM-3.7B --local-dir models/WellLogLLM-3.7B
welllogbench serve --vllm-config nvidia/k2-horizon-3.7b-grpo --model models/WellLogLLM-3.7B \
    --port 8000 --gpus 0
welllogbench ui --endpoint http://localhost:8000/v1 --open     # http://localhost:7870
```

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
4. **Ask.** The question box starts with the kind of question: one formation, formations of a well compared, or
   wells compared on a formation they share. Each answer shows its stages: the keys Dynamic Feature Selection keeps, the prompt as it is sent,
   and the answer as it is written.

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

The page is served to your own computer only (`127.0.0.1`) unless you pass `--host`. The files you upload, the contexts
and your conversations stay in the folder given by `--runs` (default `./welllogbench-ui`). Any model behind an
OpenAI-compatible endpoint can answer: for a model other than WellLogLLM, choose `dfs` or `full-context` under
**Model**. See [docs/ui.md](docs/ui.md) for the table layouts, the viewer and every option.

### From the command line: `welllogbench wells`

```bash
welllogbench wells context my_logs/ --out my_wells --name myfield --formations formation_tops.csv \
    --setting rw=0.07 --setting rw_meas_temp="230 degF"
welllogbench wells ask --data my_wells --category porosity --well 30_6-5 --formation "BRENT GP" \
    --question "How does effective porosity vary through the Brent Group, and which intervals have the best porosity?" \
    --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/WellLogLLM-3.7B \
    --run-dir runs/my_wells
```

Your questions are written in the benchmark's record format and the same profiles answer them. Multi-well
(`--type multi --wells ...`) and cross-formation (`--type cross --formations ...`) questions work the same way, and
`--questions FILE.jsonl` adds many at once. See [docs/wells.md](docs/wells.md).

## Scoring

The **reference judge** (Qwen4-35B-A3B, open weights, served by you with `configs/vllm/nvidia/qwen4-reference-judge.yaml`)
scores each answer against the expert reference; the **numerical judge** (Qwen3-Next-80B-A3B-Instruct) checks depths,
cutoffs and derived values against the context statistics. The 13
sub-metrics are grouped into four rubrics:

| Rubric | Sub-metrics |
|---|---|
| RA (Response Adequacy) | Accuracy, Petrophysical Claims, Conclusion, Coverage (against the reference) |
| Trust (Trustworthiness) | Faithfulness, Numerical Accuracy (numerical judge), Data Limitations, Log Utilization |
| Style | Clarity, Conciseness, Repetition |
| RQ (Petrophysical Reasoning Quality) | Claims and Chain of Thought, judged without the reference |

**Overall (W) = 0.4·RA + 0.2·(Trust + Style + RQ)**, per answer, averaged over a split, on a 0–100 scale. The reference
judge's requests carry the settings of the leaderboard's judging (thinking-mode sampling, reasoning effort high, a
114,688-token reply budget). Only public60 questions are judged locally: the private split's reference answers are
[held out](#the-private-split-and-the-leaderboard). See [docs/scoring.md](docs/scoring.md).

GPT-5, the reference judge of the paper, was retired by OpenAI on 11 December 2026; the [leaderboard](#leaderboard) says
what this changes.

## The private split and the leaderboard

| Split | Questions | Reference answers | Scored by |
|---|---|---|---|
| public60 | 646 | included | you, with this repository |
| private40 | 429 | held out | the WellLogBench team, for the leaderboard on [welllogbench.com](https://welllogbench.com/leaderboard) |

The private split holds 429 of the 1,075 questions: about 40% of every basin, reasoning level and category.

| | GeoLink | COSTA | Danish | Single-formation | Multi-well | Cross-formation |
|---|---|---|---|---|---|---|
| public60 | 400 | 167 | 79 | 205 | 257 | 184 |
| private40 | 267 | 104 | 58 | 142 | 167 | 120 |

Its questions and Petrophys contexts come with the dataset, like the public ones. Only the expert reference answers are
kept back, so a model can answer the private questions but its answers cannot be judged locally. The private score is
the same Overall, from the same judges, on references nobody outside the team has seen: it shows whether a public score
holds on unseen references. For the 14 models of the [leaderboard](#leaderboard), the two scores differ by 0.9 points at
most under the Qwen4 judge (1.3 under the paper's GPT-5 judge).

### Submit a model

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
   without a usable answer (empty, shorter than 200 characters, or unfinished). On the leaderboard these count as
   missing, so check that private40 shows 429 of 429 before you upload.

3. **Upload it.** On [welllogbench.com](https://welllogbench.com), create an account, confirm your email and sign in,
   then open **Submit** and give:

   | Field | What to enter |
   |---|---|
   | Model Name | the name of your model |
   | Model Type | open-source or closed-source |
   | Leaderboard Split | **Private split** for the held-out score, or **Public split** |
   | Description / Notes | optional: the architecture, the training, the settings |
   | Results File | `submission.jsonl` (`.jsonl`, `.json` or `.zip`; up to 50 MB, a full file is about 20 MB) |

### After you submit

- **Scoring.** The team scores the file against the held-out references with the judges of this repository, typically
  within two weeks.
- **Where you see it.** [My Submissions](https://welllogbench.com/submissions) shows each submission as *Submitted*,
  then *Evaluated* with its five scores (Overall, RA, Trust, Style, RQ) and any note from the team, or *Not accepted*
  with the reason. The site sends no emails: the result appears on that page.
- **On the leaderboard.** When the team lists a scored submission, it appears in the table of its split with a
  *Community* mark, under a random name given at upload (for example *Amber Shale 41*). Your name, the model's name and
  your notes are not shown; My Submissions tells you which name is yours.
- **Limits.** Each account can submit twice in 30 days; the Submit page shows how many submissions you have left.
  Submissions are open until 31 December 2026.

More in [docs/leaderboard.md](docs/leaderboard.md).

### Leaderboard

Overall score (0–100), ranked by the Qwen4 judge within each split.

#### Public split (public60, 646 questions)

| Rank | Model | Context | Qwen4 judge | GPT-5 judge (paper) |
|---|---|---|---|---|
| 1 | GPT-5.6 Luna | Full | **70.9** | 71.8 |
| 2 | DeepSeek V4.1 Flash | Full | **67.7** | 67.4 |
| 3 | WellLog-LLM-27B | DFS | **67.6** | 66.0 |
| 4 | Kimi-K2.6 | Full | **65.8** | 65.0 |
| 5 | WellLog-LLM-7B | DFS | **65.6** | 65.8 |
| 6 | Qwen3.8-27B | Full | **64.5** | 65.7 |
| 7 | Gemini 2.5 Pro | Full | **63.7** | 65.8 |
| 8 | Gemini 3.8 Flash | Full | **62.8** | 62.9 |
| 9 | WellLog-LLM-3.7B | DFS | **62.0** | 63.9 |
| 10 | Gemma 4 31B IT | Full | **60.0** | 60.2 |
| 11 | Qwen3.5-27B base | Full | **57.0** | 58.1 |
| 12 | K2-Horizon-7B base | DFS | **56.6** | 57.9† |
| 13 | Qwen3.5-27B base | DFS | **54.6** | 56.2 |
| 14 | K2-Horizon-3.7B base | DFS | **49.3** | 54.4† |

#### Private split (private40, 429 questions)

| Rank | Model | Context | Qwen4 judge | GPT-5 judge (paper) |
|---|---|---|---|---|
| 1 | GPT-5.6 Luna | Full | **70.3** | 70.9 |
| 2 | WellLog-LLM-27B | DFS | **67.8** | 66.0 |
| 3 | DeepSeek V4.1 Flash | Full | **67.7** | 67.6 |
| 4 | Kimi-K2.6 | Full | **66.5** | 65.7 |
| 5 | WellLog-LLM-7B | DFS | **65.0** | 65.6 |
| 6 | Gemini 2.5 Pro | Full | **64.5** | 66.1 |
| 7 | Qwen3.8-27B | Full | **63.9** | 64.8 |
| 8 | Gemini 3.8 Flash | Full | **62.9** | 62.9 |
| 9 | WellLog-LLM-3.7B | DFS | **61.7** | 64.3 |
| 10 | Gemma 4 31B IT | Full | **60.0** | 60.1 |
| 11 | Qwen3.5-27B base | Full | **57.1** | 58.2 |
| 12 | K2-Horizon-7B base | DFS | **55.7** | 56.6† |
| 13 | Qwen3.5-27B base | DFS | **54.6** | 56.5 |
| 14 | K2-Horizon-3.7B base | DFS | **48.8** | 54.0† |

#### Full benchmark (1,075 questions)

| Rank | Model | Context | Qwen4 judge | GPT-5 judge (paper) |
|---|---|---|---|---|
| 1 | GPT-5.6 Luna | Full | **70.7** | 71.4 |
| 2 | DeepSeek V4.1 Flash | Full | **67.7** | 67.4 |
| 3 | WellLog-LLM-27B | DFS | **67.7** | 66.0 |
| 4 | Kimi-K2.6 | Full | **66.1** | 65.3 |
| 5 | WellLog-LLM-7B | DFS | **65.3** | 65.7 |
| 6 | Qwen3.8-27B | Full | **64.2** | 65.4 |
| 7 | Gemini 2.5 Pro | Full | **64.0** | 65.9 |
| 8 | Gemini 3.8 Flash | Full | **62.9** | 62.9 |
| 9 | WellLog-LLM-3.7B | DFS | **61.9** | 64.1 |
| 10 | Gemma 4 31B IT | Full | **60.0** | 60.1 |
| 11 | Qwen3.5-27B base | Full | **57.1** | 58.1 |
| 12 | K2-Horizon-7B base | DFS | **56.2** | 57.4† |
| 13 | Qwen3.5-27B base | DFS | **54.6** | 56.3 |
| 14 | K2-Horizon-3.7B base | DFS | **49.1** | 54.2† |

Context: **Full** = the full structured context; **DFS** = Dynamic Feature Selection, where the model first selects the
statistics it needs. WellLog-LLM-27B, -7B and -3.7B are post-trained from Qwen3.5-27B, K2-Horizon-7B and
K2-Horizon-3.7B. Qwen3.8-27B is scored on the 1,053 questions it answered. † The paper scored the K2-Horizon
base models with the full context; their GPT-5 scores are for that setting.

> **GPT-5 has been retired.** GPT-5, the reference judge used in the paper, was retired by OpenAI on
> **11 December 2026** and can no longer be called, so its scores can neither be reproduced nor extended to new
> submissions. WellLogBench therefore moves to **Qwen4-35B-A3B**, an open-weight model, as its reference judge, so
> that the benchmark no longer relies on closed-source models. The GPT-5 columns are the scores reported in the paper,
> kept for reference; they were judged against the previous version of the reference answers (revised_4). Scores from
> the two judges should not be compared with each other.

The same tables are on the [dataset card](https://huggingface.co/datasets/EnergyAI-MBZUAI/WellLogBench); the paper's
scores of more models, with the four rubrics, are in [docs/leaderboard.md](docs/leaderboard.md).

## Cluster runs

For large runs, build a work queue on a shared filesystem and start one `worker` per node; each worker serves the model
locally and drains the queue (any scheduler; a Slurm array example is included):

```bash
welllogbench queue build --profile welllog-llm-grpo --run-dir /shared/runs/welllogllm-3.7b --tokenizer /models/WellLogLLM-3.7B
welllogbench worker --run-dir /shared/runs/welllogllm-3.7b --vllm-config nvidia/k2-horizon-3.7b-grpo --model /models/WellLogLLM-3.7B \
    --replicas 8                                                 # on each node: 8 servers, one per GPU
welllogbench queue status --run-dir /shared/runs/welllogllm-3.7b
welllogbench run --run-dir /shared/runs/welllogllm-3.7b --mode eval --judge-base-url http://judge-node:8002/v1 \
    --numerical-endpoint http://judge-node:8001/v1
```

See [docs/cluster.md](docs/cluster.md).

## Repository layout

```
welllogbench/            harness: cli, infer, stage2, answers, judges, score, submit, serve, fleet, benchmark, profiles, wells, trace
welllogbench/ui/         the WellLogLLM page: its server, the Petrophys side, the settings, the log viewer's data, the page itself
welllogbench/engines/    prompt engines that produced the paper's results (see engines/README.md)
welllogbench/judge/      judge prompts (system prompt + user template per judge) and judge internals
configs/profiles/        full-context, dfs, welllog-llm-grpo
configs/vllm/            vLLM serving configs: AMD/ROCm (the paper's recipe) and nvidia/ (CUDA: the model and both judges)
scripts/cluster/         Slurm array example for queue workers
data/                    downloaded benchmark data (see data/README.md)
docs/                    data, evaluate, reproduce, vllm, scoring, leaderboard, cluster, wells, ui
tests/                   golden-prompt, end-to-end, multi-worker, own-wells, page and unit tests (mock server, no GPUs or keys)
```

Tests (after `welllogbench download`): `python tests/test_units.py`, `python tests/test_prompt_golden.py`,
`python tests/test_end_to_end_mock.py`, `python tests/test_fleet_mock.py`, and `python tests/test_wells.py` and
`python tests/test_ui.py` (both need the `wells` extra).

## Citation

*Expert-Reviewed Benchmark and Domain-Specialized LLM for Subsurface Well-Log Interpretation.* International Conference
on Learning Representations (ICLR), 2027.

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
  year      = {2027}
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
