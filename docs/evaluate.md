# Evaluate a model

## Profiles

| Profile | Prompts | Two-stage questions |
|---|---|---|
| `full-context` | benchmark prompts, full structured context | stage-1 per well / formation, then the synthesis, both by the prompt driver |
| `dfs` | benchmark prompts with Dynamic Feature Selection: the model first sees the context schema (key paths, no values) and the question, selects the keys it needs, and answers from those values only | same, with DFS at stage-1 |
| `welllog-llm-grpo` | the WellLogLLM post-training (GRPO) layout (see [reproduce.md](reproduce.md)) | stage-1 by the driver, stage-2 synthesis by the harness |

The paper reports external models with full context; applying DFS to nine of them lowered their public Overall by about
one point on average while cutting single-formation input tokens by up to 70%.

## Serve the model

Any OpenAI-compatible endpoint works. With vLLM, copy and edit `configs/vllm/custom-model.example.yaml` (see
[vllm.md](vllm.md)):

```bash
welllogbench serve --vllm-config my-model.yaml --port 8000 --gpus 0,1,2,3,4,5,6,7
```

For reasoning models set the matching `reasoning_parser`, so the reasoning is not part of the answer text. Answers are
cleaned before judging, every model's in the same way:

- text up to the last `</think>`, `</think_fast>` or `</ifm|think>` tag is dropped;
- the layout the benchmark prompts ask for is removed, so that only the answer is scored: a leading `A:`, the closing
  `REASONING:` section (also written as a heading, `## REASONING`), the data-requirement blocks and the `DIFFICULTY:` line;
- answers that are empty, shorter than 200 characters or unfinished reasoning count as missing.

Choose a served name without the substrings `k2-qwen35cot`, `dpo250fr`, `k2v2-mix10k`, `k2think-grpo320-fp32` or
`ministral-3-8b`: the prompt builders treat them as model-specific switches, so the CLI refuses them.

## Run

```bash
welllogbench serve --vllm-config nvidia/qwen4-reference-judge                   # reference judge, port 8002 (8 GPUs)
welllogbench serve --vllm-config nvidia/qwen3-next-numerical-judge --port 8001  # numerical judge (4 GPUs)
welllogbench run --profile full-context --served-model-name my-model --endpoint http://localhost:8000/v1 \
    --tokenizer /path/to/my-model --run-dir runs/my-model --split public60 --judge-base-url http://judge-node:8002/v1 \
    --numerical-endpoint http://judge-node:8001/v1
```

| `--mode` | Does |
|---|---|
| `infer` | generate answers only (`answers.jsonl`) |
| `eval` | judge and score the answers already in the run directory |
| `both` (default) | everything |

Re-running the same command resumes: drivers continue from their output files and judges skip questions already judged.

Options worth knowing:

| Option | Effect |
|---|---|
| `--basins`, `--types`, `--categories`, `--split`, `--limit N` | question selection (`--limit 1` = one question per basin/type/category cell, a smoke test) |
| `--data DIR` | another data root: the benchmark elsewhere (also `WELLLOGBENCH_DATA`), or your own wells from `welllogbench wells context` ([wells.md](wells.md)) |
| `--max-model-len` | the server's context length when below the profile default (262,144); contexts are trimmed to fit it minus the reserved generation tokens |
| `--tokenizer DIR` | count prompt tokens with the model's tokenizer, so that long contexts are trimmed to what the server accepts. Pass it for every local model: the default, tiktoken o200k, can count fewer tokens than the model, and the longest prompts then exceed the context length and stay unanswered |
| `--endpoint URL [URL ...]` | several servers: cells are sharded across them; `--cells-per-endpoint` sets concurrency |
| `--reasoning-effort` | `chat_template_kwargs.reasoning_effort` sent with requests (default `high`) |
| `--select-reasoning-effort` | `welllog-llm-grpo`: the reasoning effort of the feature-selection calls only (default: the same as the answer calls, as in the published runs) |
| `--judge-mode sync\|batch\|batch-collect\|skip` | reference judge (see [scoring.md](scoring.md)) |
| `--judge-base-url` | the reference judge's server (required for the default judge, Qwen4-35B-A3B) |
| `--judge-model` | the reference judge (default `Qwen/Qwen4-35B-A3B`, the leaderboard's judge) |
| `--numerical-endpoint` | the numerical judge server; omit to skip it (Trust then averages three criteria and is not comparable to the leaderboard) |

## API models

Point `--endpoint` at the provider's OpenAI-compatible URL and pass the model id as `--served-model-name` and the key as
`--api-key` (or `OPENAI_API_KEY`). Two routing rules are built into the prompt drivers: a model name containing `gemini`
is sent to Google's OpenAI-compatible endpoint, and `openrouter-<model>` to OpenRouter as `<model>`, both with the key from
`--api-key` / `OPENAI_API_KEY`.

## Outputs (run directory)

| File | Content |
|---|---|
| `answers.jsonl` | one row per question: cleaned `answer`, `answer_raw`, `status` (ok / flagged / missing), `split` |
| `judge_primary.jsonl`, `judge_numerical.jsonl` | judge results (public60 only) |
| `RESULTS.md`, `results.json` | score tables (public60; private40 answered count) |
| `scores_per_answer.csv` | the 0–10 judge criteria per answer |
| `submission.jsonl` | after `welllogbench submit-file` |
| `raw/`, `stage2/`, `logs/`, `eval_subset/` | driver outputs, stage-2 answers, driver logs, the questions being answered |
