# Leaderboard

| Split | Questions | Reference answers | Scored by |
|---|---|---|---|
| public60 | 646 | released | you (`welllogbench run`) and the leaderboard |
| private40 | 429 | held out | the WellLogBench team, for the [leaderboard](https://welllogbench.com/leaderboard) |

The private40 questions and contexts are released; only their reference answers are held out, so the private score
measures the same task on unseen references. The split holds about 40% of every basin, reasoning level and category:

| | GeoLink | COSTA | Danish | Single-formation | Multi-well | Cross-formation |
|---|---|---|---|---|---|---|
| public60 | 400 | 167 | 79 | 205 | 257 | 184 |
| private40 | 267 | 104 | 58 | 142 | 167 | 120 |

| | Porosity | Permeability | Saturation | Lithology | Hydrocarbon | Numerical |
|---|---|---|---|---|---|---|
| public60 | 107 | 121 | 111 | 112 | 107 | 88 |
| private40 | 71 | 77 | 77 | 77 | 71 | 56 |

## Submitting

1. Answer every question of both splits (any profile; no selection flags, or `--split private40` for the private part):

   ```bash
   welllogbench run --profile full-context --served-model-name my-model --endpoint http://localhost:8000/v1 \
       --tokenizer /path/to/my-model --mode infer --run-dir runs/my-model
   ```

2. Write the submission file:

   ```bash
   welllogbench submit-file --run-dir runs/my-model --model-name my-model
   ```

   `runs/my-model/submission.jsonl` holds one line per answered question,
   `{"qa_id", "question", "answer", "type", "basin", "category", "split"}`, with the cleaned answer that the judges would
   see; `submission_summary.json` counts answers per split and type and lists missing or flagged questions (they count as
   missing on the leaderboard).

3. Upload it on the [leaderboard page](https://welllogbench.com/leaderboard):

   - Sign up with your email (or sign in).
   - Give the model name, your organization, whether the model is open-source or closed-source, the split to score
     (**Private split** for the leaderboard's held-out score, **Public split** for the public one) and, optionally, notes
     on the model and settings.
   - Attach `submission.jsonl` (`.jsonl`, `.json` or `.zip`; up to 50 MB, a full file is about 20 MB). The page counts
     the answers per split before it uploads.

## After you submit

- **Limit.** 2 submissions in 30 days for each person, each organization and each model name.
- **Scoring.** The WellLogBench team scores the submission internally against the held-out reference answers, with the
  leaderboard's judges: the Qwen4-35B-A3B reference judge and the numerical judge, with the settings of this repository
  ([scoring.md](scoring.md)).
- **Results.** The scores (Overall, RA, Trust, Style, RQ) are sent to the email address you signed up with.
- **On the leaderboard.** A submission whose Overall beats the model's last score and enters the top 10 is shown on the
  [leaderboard](https://welllogbench.com/leaderboard) with its model name and organization. Your name, email and notes
  are not shown.

## Leaderboard

Overall (0–100) of the 14 models of the leaderboard, ranked by the Qwen4 judge on the whole benchmark. Context: **Full** =
the full structured context; **DFS** = Dynamic Feature Selection. Of the WellLogLLM
models, only **WellLogLLM-3.7B** is released. Qwen3.8-27B is scored on the 1,053 questions it
answered.

| Model | Context | Qwen4: public60 | private40 | all | GPT-5 (paper): public60 | private40 | all |
|---|---|---|---|---|---|---|---|
| GPT-5.6 Luna | Full | 70.9 | 70.3 | **70.7** | 71.8 | 70.9 | 71.4 |
| DeepSeek V4.1 Flash | Full | 67.7 | 67.7 | **67.7** | 67.4 | 67.6 | 67.4 |
| WellLogLLM-27B | DFS | 67.6 | 67.8 | **67.7** | 67.0 | 66.9 | 66.9 |
| Kimi-K2.6 | Full | 65.8 | 66.5 | **66.1** | 65.0 | 65.7 | 65.3 |
| WellLogLLM-7B | DFS | 65.6 | 65.0 | **65.3** | 66.6 | 66.6 | 66.6 |
| Qwen3.8-27B | Full | 64.5 | 63.9 | **64.2** | 65.7 | 64.8 | 65.4 |
| Gemini 2.5 Pro | Full | 63.7 | 64.5 | **64.0** | 65.8 | 66.1 | 65.9 |
| Gemini 3.8 Flash | Full | 62.8 | 62.9 | **62.9** | 62.9 | 62.9 | 62.9 |
| WellLogLLM-3.7B | DFS | 62.0 | 61.7 | **61.9** | 64.6 | 64.7 | 64.6 |
| Gemma 4 31B IT | Full | 60.0 | 60.0 | **60.0** | 60.2 | 60.1 | 60.1 |
| Qwen3.5-27B base | Full | 57.0 | 57.1 | **57.1** | 58.1 | 58.2 | 58.1 |
| K2-Horizon-7B base | DFS | 56.6 | 55.7 | **56.2** | 57.9 | 56.6 | 57.4 |
| Qwen3.5-27B base | DFS | 54.6 | 54.6 | **54.6** | 56.2 | 56.5 | 56.3 |
| K2-Horizon-3.7B base | DFS | 49.3 | 48.8 | **49.1** | 54.4 | 54.0 | 54.2 |

> **GPT-5 has been retired.** GPT-5, the reference judge of the paper, was retired by OpenAI on 11 December 2026 and can
> no longer be called, so its scores can neither be reproduced nor extended to new submissions. WellLogBench therefore
> moved to Qwen4-35B-A3B, an open-weight model, as its reference judge, so that the benchmark no longer relies on
> closed-source models. The GPT-5 columns are the scores reported in the paper, judged against the previous version of
> the reference answers (revised_4); scores from the two judges should not be compared with each other.

## Scores in the paper (GPT-5 judge)

Overall (0–100) as reported in the paper. Public: Table 2; private: Table 27; the private scores of the two K2-Horizon
base models are from Table 18. The WellLogLLM rows are the paper's WellLogLLM models, with DFS, and the two K2-Horizon
base models answered with DFS too; all other models use the full structured context.

| Model | Params | Context | RA | Trust | Style | RQ | Public | Private |
|---|---|---|---|---|---|---|---|---|
| GPT-5.6 Luna (high) | — | Full | 70.0 | 71.4 | 64.7 | 82.7 | 71.8 | 70.9 |
| Gemini 2.5 Pro | — | Full | 56.5 | 67.1 | 74.1 | 74.9 | 65.8 | 66.1 |
| GPT-5 | — | Full | 59.1 | 65.1 | 60.5 | 78.3 | 64.4 | 64.5 |
| Gemini 3.8 Flash (high) | — | Full | 58.1 | 63.3 | 59.3 | 75.6 | 62.9 | 62.9 |
| DeepSeek V4.1 Flash | 763B | Full | 64.4 | 66.6 | 63.7 | 77.8 | 67.4 | 67.6 |
| Qwen3.8-27B | 27B | Full | 62.6 | 65.7 | 60.4 | 77.4 | 65.7 | 64.8 |
| Kimi-K2.6 | 1T | Full | 59.6 | 65.1 | 65.4 | 75.1 | 65.0 | 65.7 |
| Gemma 4 31B IT | 31B | Full | 51.7 | 61.9 | 66.5 | 69.1 | 60.2 | 60.1 |
| Qwen3.5-27B | 27B | Full | 50.7 | 60.5 | 61.0 | 67.5 | 58.1 | 58.2 |
| K2-Horizon-7B | 7B | DFS | 53.2 | 60.3 | 55.8 | 66.8 | 57.9 | 56.6 |
| K2-Horizon-3.7B | 3.7B | DFS | 49.7 | 58.9 | 52.5 | 61.3 | 54.4 | 54.0 |
| Qwen3 235B A22B Inst. | 235B | Full | 43.0 | 55.6 | 57.7 | 63.0 | 52.4 | 53.0 |
| GPT-OSS-120B | 117B | Full | 43.5 | 55.6 | 57.4 | 61.2 | 52.2 | 52.8 |
| Qwen3 Next 80B A3B | 80B | Full | 40.0 | 53.1 | 58.5 | 58.1 | 49.9 | 49.9 |
| LLaMA-4 Scout | 109B | Full | 35.5 | 49.1 | 63.9 | 51.3 | 47.1 | 46.7 |
| Qwen3-8B | 8B | Full | 37.6 | 50.4 | 53.8 | 51.0 | 46.1 | 45.5 |
| LLaMA-3.3 70B Inst. | 70B | Full | 28.1 | 45.4 | 60.1 | 46.5 | 41.6 | 40.4 |
| Qwen2.5-7B Instruct | 7B | Full | 27.2 | 41.3 | 48.6 | 40.0 | 36.8 | 36.8 |
| LLaMA-3.1 8B Instruct | 8B | Full | 20.8 | 35.8 | 43.7 | 34.7 | 31.2 | 30.9 |
| WellLogLLM-27B (Qwen3.5-27B, ours) | 27B | DFS | 64.6 | 67.7 | 62.2 | 75.7 | 67.0 | 66.9 |
| WellLogLLM-7B (K2-Horizon-7B, ours) | 7B | DFS | 65.3 | 67.4 | 59.5 | 75.3 | 66.6 | 66.6 |
| WellLogLLM-3.7B (K2-Horizon-3.7B, ours) | 3.7B | DFS | 64.6 | 65.7 | 55.8 | 72.5 | 64.6 | 64.7 |

RA, Trust, Style and RQ are public-split rubric scores (Tables 2 and 17). The paper also reports the DPO stages and
full-context versus DFS comparisons for nine external models.

## GRPO checkpoints (GPT-5 judge)

The GRPO stage of the post-training, apart from the WellLogLLM rows above: Overall (0–100) as reported in the paper,
with DFS. The released 3.7B weights ([reproduce.md](reproduce.md)) are the K2-Horizon-3.7B checkpoint of this table,
and the `welllog-llm-grpo` profile runs it.

| Checkpoint | Public | Private | All |
|---|---|---|---|
| Qwen3.5-27B + GRPO | 66.0 | 66.0 | 66.0 |
| K2-Horizon-7B + GRPO | 65.8 | 65.6 | 65.7 |
| K2-Horizon-3.7B + GRPO | 63.9 | 64.3 | 64.1 |
