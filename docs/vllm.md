# Serving with vLLM

`welllogbench serve` turns a small YAML config into a `vllm serve` command and runs it; `welllogbench worker --vllm-config`
starts one such server per replica on a cluster node. vLLM itself is installed separately.

```bash
welllogbench serve --vllm-config k2-horizon-7b-grpo --model /models/k2-horizon-7b-grpo --port 8000 --gpus 0,1
welllogbench serve --vllm-config my-model.yaml --dry-run          # print the command and its environment
welllogbench serve --vllm-config my-model.yaml -- --seed 0        # arguments after -- are appended
```

`--vllm-config` takes a path or the name of a file in `configs/vllm/`. `--gpus` sets `CUDA_VISIBLE_DEVICES`
(`--visible-devices-env HIP_VISIBLE_DEVICES` on ROCm).

## Shipped configs

| Config | Model | Served name | GPUs |
|---|---|---|---|
| `k2-horizon-7b-grpo.yaml` | sambal/k2-horizon-7b-grpo-checkpoint-200 | `k2think-horizon7b-grpo` | 2 (TP2) |
| `k2-horizon-3.7b-grpo.yaml` | sambal/k2-horizon-3.7b-grpo-checkpoint-320 | `k2think-horizon7b-grpo` | 2 (TP2) |
| `qwen3-next-numerical-judge.yaml` | Qwen/Qwen3-Next-80B-A3B-Instruct | `qwen3next-judge` | 4 (TP4, expert parallel) |
| `custom-model.example.yaml` | template for any HF model | your choice | your choice |

The K2-Horizon configs are the serving recipe of the paper: Transformers backend with the model's remote code, bf16,
TP2, 262,144-token context, TRITON_ATTN attention, PIECEWISE CUDA graphs (full graphs captured at this context length make
decoding very slow), server sampling defaults temperature 1.0 / top_p 0.95 / 98,304 new tokens, the `ifm_think`
reasoning-parser plugin (`configs/vllm/ifm_think_reasoning_parser.py`: reasoning between `<ifm|think>` tags goes to
`reasoning_content`), the standard Llama tensor-parallel plan as an `hf_overrides` (the remote code has none; needed for
TP > 1), prefix caching, `gpu_memory_utilization` 0.9, `max_num_batched_tokens` 8192, and `VLLM_ROCM_USE_AITER=0`.

Validated build: vLLM 0.1.dev19253+g5f76ae224 with transformers 5.14.1. The K2-Horizon configs carry a `vllm_guard` that
refuses vLLM 0.21.x (it replaces every `*RMSNorm` class with a plain RMSNorm, dropping K2-Horizon's grouped RMSNorm);
`ALLOW_VLLM_021=1` overrides it. Other versions only print a note.

## Config schema

| Key | `vllm serve` option |
|---|---|
| `model` | positional model (HF id or path); `--model` overrides it |
| `served_model_name` | `--served-model-name` (string or list) |
| `tensor_parallel_size` | `--tensor-parallel-size`; also the worker's default `--gpus-per-replica` |
| `max_model_len` | `--max-model-len` |
| `dtype` | `--dtype` |
| `trust_remote_code` | `--trust-remote-code` |
| `model_impl` | `--model-impl` |
| `reasoning_parser` | `--reasoning-parser` |
| `reasoning_parser_plugin` | `--reasoning-parser-plugin` (relative paths: from the YAML file's folder) |
| `generation_config` | `--override-generation-config '<json>'` |
| `attention_backend` | `--attention-backend` |
| `compilation_config` | `--compilation-config '<json>'` |
| `hf_overrides` | `--hf-overrides '<json>'` |
| `enable_prefix_caching` | `--enable-prefix-caching` |
| `gpu_memory_utilization` | `--gpu-memory-utilization` |
| `max_num_batched_tokens` | `--max-num-batched-tokens` |
| `port` | `--port` (default 8000; `--port` overrides it) |
| `extra_args` | list of further arguments, passed as they are |
| `env` | environment variables for the server process |
| `vllm_guard` | `{validated, refuse: [version prefixes], reason, override_env}` |
| `hint` | a note printed at start-up |

Unknown keys are rejected. JSON-valued options are passed as single arguments, so no shell quoting is involved.

## Other servers

Any OpenAI-compatible server works with `welllogbench run --endpoint`. For cluster workers, `--serve-cmd` takes any
command template with the placeholders `{port}`, `{gpus}`, `{tp}` and `{replica}`; only these four are substituted, so
JSON arguments in the template need no brace escaping.
