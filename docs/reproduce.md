# Reproduce WellLogLLM

The repository serves and evaluates WellLogLLM-3.7B, the only WellLogLLM checkpoint that is released (the
post-trained, GRPO, checkpoint):

| Model | Checkpoint | vLLM config (AMD; NVIDIA: `nvidia/<name>`) |
|---|---|---|
| WellLogLLM-3.7B (post-trained K2-Horizon-3.7B) | [EnergyAI-MBZUAI/WellLogLLM-3.7B](https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B) ([GGUF](https://huggingface.co/EnergyAI-MBZUAI/WellLogLLM-3.7B-GGUF)) | `configs/vllm/k2-horizon-3.7b-grpo.yaml` |

Paper scores of this GRPO checkpoint (Overall, 0–100, GPT-5 judge): 63.9 public / 64.3 private. GPT-5 was retired on 11 December 2026; new runs
are judged by Qwen4-35B-A3B ([scoring.md](scoring.md)), whose scores are not comparable with the paper's.

## Steps

On NVIDIA GPUs (vLLM >= 0.30):

```bash
hf download EnergyAI-MBZUAI/WellLogLLM-3.7B --local-dir models/WellLogLLM-3.7B
welllogbench serve --vllm-config nvidia/k2-horizon-3.7b-grpo --model models/WellLogLLM-3.7B --port 8000 \
    --gpus 0,1,2,3 -- --data-parallel-size 4
welllogbench serve --vllm-config nvidia/qwen3-next-numerical-judge --port 8001 --gpus 4,5,6,7
welllogbench serve --vllm-config nvidia/qwen4-reference-judge         # on a second 8-GPU node (judge-node), port 8002
welllogbench run --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/WellLogLLM-3.7B \
    --run-dir runs/wl37-grpo --judge-base-url http://judge-node:8002/v1 \
    --numerical-endpoint http://localhost:8001/v1 --cells-per-endpoint 8
```

On AMD GPUs (ROCm), the paper's recipe:

```bash
welllogbench serve --vllm-config k2-horizon-3.7b-grpo --model models/WellLogLLM-3.7B --port 8000 --gpus 0,1
welllogbench serve --vllm-config qwen3-next-numerical-judge --port 8001 --gpus 4,5,6,7
welllogbench run --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --tokenizer models/WellLogLLM-3.7B \
    --run-dir runs/wl37-grpo --judge-base-url http://judge-node:8002/v1 --numerical-endpoint http://localhost:8001/v1
welllogbench submit-file --run-dir runs/wl37-grpo             # for a private40 score
```

The full benchmark involves many long generations (two-stage questions make one call per well or formation plus the
synthesis); use several servers (`--endpoint A B ...`) or the queue workers in [cluster.md](cluster.md).

## What the profile does

- **Single-formation**: DFS, then the answer prompt in the GRPO training layout (per-category system prompt and log-unit
  block, frozen in `data/assets/`).
- **Multi-well / cross-formation**: stage-1 answers the question for each well / formation (DFS over the union feature
  menu with the single-formation selection prompt, training-contract prompt); each stage-1 answer must pass the unit
  gates (finished, no reasoning or control tokens, at least 500 characters). Stage-2 builds the locked synthesis prompt
  from the stage-1 answers and generates the final answer (finish=stop, at least 500 characters, markdown sections,
  3 attempts). Questions whose units fail the gates get their stage-1 regenerated once.
- The served name is pinned to `k2think-horizon7b-grpo`, the name of the published runs (both configs register it). Requests carry
  `chat_template_kwargs.reasoning_effort=high`; sampling uses the server defaults set by the config (temperature 1.0,
  top_p 0.95, up to 98,304 new tokens).

## Exact prompts

- **Tokenizer**: pass `--tokenizer <checkpoint dir>` (transformers >= 5.13). Prompts longer than the context budget are
  trimmed by token count; without the model's tokenizer the budget is counted with tiktoken o200k, and the longest
  multi/cross stage-1 prompts (about 0.4%) are trimmed at a different point. The harness refuses a `--tokenizer` it cannot
  load instead of silently falling back.
- **Notes union** (default on): each formation's derived-log computation notes are stated once, under one
  `FORMATION PROCESSING NOTES` header per formation / well, and every lithological interval points to them instead of
  repeating the list (about a quarter fewer prompt tokens than DFS alone). In a full-benchmark validation with
  K2-Horizon-7B GRPO (all 1,075 questions, paired against the leaderboard run without notes union, GPT-5 reference judge)
  it did not change scores: Overall +0.4 ± 0.5 (single-formation +0.2 ± 1.0, multi-well +0.9 ± 0.8, cross-formation
  −0.1 ± 1.0; Trust without Numerical Accuracy on both sides). `--no-notes-union` (on `run` and `queue build`) turns it
  off for every stage, as in the paper's runs.
- **Depth units**: COSTA and Danish prompts state depths in ft, the depth log's unit line included; GeoLink prompts in m.
- **Determinism**: prompt construction is fixed by `PYTHONHASHSEED` (`--hash-seed`, default 0).
  `tests/test_prompt_golden.py` re-creates the prompts of every profile and question type against a mock server and
  compares their hashes with recordings verified against the code that produced the paper's results.
- Answers are sampled (no seed), so reruns reproduce the prompts, not the exact answer text.

## Serving

See [vllm.md](vllm.md). On NVIDIA GPUs, the configs in `configs/vllm/nvidia/` (vLLM >= 0.30, the native K2-Horizon class).
On AMD GPUs, use the validated vLLM build (vLLM 0.1.dev19253+g5f76ae224 with transformers 5.14.1); vLLM 0.21.x
replaces K2-Horizon's grouped RMSNorm with a plain RMSNorm and serves a numerically different model, so `welllogbench serve`
and `welllogbench worker --vllm-config` refuse it (override: `ALLOW_VLLM_021=1`).
