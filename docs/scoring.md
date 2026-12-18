# Scoring

## Judges

| Judge | Model | Reads | Scores |
|---|---|---|---|
| Reference (primary) judge | Qwen4-35B-A3B (`--judge-model`, default `Qwen/Qwen4-35B-A3B`; `configs/vllm/nvidia/qwen4-reference-judge.yaml`, served on your own GPUs) | question, expert reference, answer | 12 sub-metrics (plus diagnostics) |
| Numerical judge | Qwen3-Next-80B-A3B-Instruct (`configs/vllm/qwen3-next-numerical-judge.yaml`, served as `qwen3next-judge`) | question, answer and the context statistics | Numerical Accuracy |

The prompts are text files in [`welllogbench/judge/prompts/`](../welllogbench/judge/prompts/README.md): one system prompt
and one user template per judge.

> **GPT-5 has been retired.** GPT-5, the reference judge of the paper, was retired by OpenAI on 11 December 2026 and can
> no longer be called. WellLogBench therefore moved to Qwen4-35B-A3B, an open-weight model, so that every score can be
> reproduced without a closed-source model. The leaderboard was judged again with it; the paper's GPT-5 scores are kept
> next to the new ones for reference and are not comparable with them.

The reference judge's requests carry the settings of the leaderboard's judging (`welllogbench/judges.py`,
`REFERENCE_JUDGES`):

| Setting | Value |
|---|---|
| sampling | temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0 (Qwen4's thinking-mode sampling) |
| reasoning | `chat_template_kwargs.reasoning_effort = "high"` |
| reply budget | `max_tokens` 114,688 (the server's context is 262,144 tokens) |
| retries | a reply that is not a complete judgment (all 17 scores) is asked again: five asks, then up to three more passes over the answers still without one; the first complete judgment is kept |

- Single-formation numerical judging uses the reference answer and the formation's context statistics, restricted to the
  statistics the answer's DFS selection used (else the full context), within a 120K-token budget; the judge server's
  default temperature applies, as in the paper (`--numerical-single-temperature 0` makes it deterministic).
- Multi-well / cross-formation answers are checked unit by unit (each well or formation) against that unit's statistics
  (temperature 0); the question's score is the mean over units.

## Rubrics and Overall

| Rubric (weight) | Sub-metrics (judge key) |
|---|---|
| Response Adequacy, RA (40%) | Accuracy, Petrophysical Claims by Reference, Conclusion by Reference, Coverage |
| Trustworthiness, Trust (20%) | Faithfulness, Numerical Accuracy, Data Limitations Score by Reference, Log Utilization by Reference |
| Style (20%) | Clarity, Conciseness, Repetition |
| Petrophysical Reasoning Quality, RQ (20%) | Petrophysics Claims (Free Thinking), Petrophysics Chain of Thought (Free Thinking) |

Each sub-metric is 0–10. Per answer, each rubric is the mean of its sub-metrics; **Overall = 0.4·RA + 0.2·Trust +
0.2·Style + 0.2·RQ**. A system's score on a split is the mean over its judged answers, reported on 0–100. The judge also
returns Precision, Hallucination, Completeness, Internal Consistency and an overall score; these are diagnostics and enter
no rubric.

The judges read the cleaned answer ([evaluate.md](evaluate.md#run)): reasoning tags and the prompt's layout text (`A:`,
`REASONING:`, `DIFFICULTY:`) are removed first, for every model and for submitted files alike.
Answers that are empty, shorter than 200 characters or unfinished reasoning are not judged and count as missing; every
table shows `n / total`. Without `--numerical-endpoint`, Trust is the mean of its other three sub-metrics and the scores
are not comparable to the leaderboard.

## Reference judge modes

| `--judge-mode` | Does |
|---|---|
| `sync` (default) | concurrent chat-completions calls to `--judge-base-url` (`--judge-concurrency`) |
| `batch` | an OpenAI model given with `--judge-model`: submits the requests to the OpenAI Batch API and exits; re-run with `batch-collect` once the batch has finished |
| `batch-collect` | downloads the batch results |
| `skip` | no reference judge |

The default judge needs `--judge-base-url`, the address of its server (`welllogbench serve --vllm-config
nvidia/qwen4-reference-judge`, port 8002). Another `--judge-model` is sent with the provider's defaults; scores from
another judge are not comparable to the leaderboard.

## Private split

Only public60 questions are judged and scored locally. private40 questions have no reference answer in the release: they
are never sent to either judge, `RESULTS.md` lists them as answered but not scored, and the leaderboard scores them from
your submission file ([leaderboard.md](leaderboard.md)).

`welllogbench scores --run-dir R` recomputes `RESULTS.md`, `results.json` and `scores_per_answer.csv` from the judge files
without new judge calls.
