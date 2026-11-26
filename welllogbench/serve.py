"""Config-driven vLLM serving (configs/vllm/*.yaml).

A vLLM config is a small YAML file; every key maps to one `vllm serve` option:

  model                    HF id or local path (override with --model)
  served_model_name        name (or list of names) the server exposes; the harness sends requests to it
  tensor_parallel_size     GPUs per model copy (--tensor-parallel-size)
  data_parallel_size       model copies in one server (--data-parallel-size); the worker's --gpus-per-replica defaults to
                           tensor_parallel_size x data_parallel_size
  max_model_len            context length (--max-model-len)
  dtype                    --dtype (e.g. bfloat16)
  trust_remote_code        true -> --trust-remote-code
  model_impl               --model-impl (e.g. transformers for models without a native vLLM class)
  reasoning_parser         --reasoning-parser (e.g. qwen3, deepseek_r1, ifm_think)
  reasoning_parser_plugin  --reasoning-parser-plugin; a relative path is resolved against the YAML file's folder
  generation_config        mapping -> --override-generation-config '<json>' (sampling defaults of the server)
  attention_backend        --attention-backend
  compilation_config       mapping -> --compilation-config '<json>'
  hf_overrides             mapping -> --hf-overrides '<json>'
  enable_prefix_caching    true -> --enable-prefix-caching
  gpu_memory_utilization   --gpu-memory-utilization
  max_num_batched_tokens   --max-num-batched-tokens
  port                     default port (override with --port)
  extra_args               list of further `vllm serve` arguments, passed as they are
  env                      environment variables set for the server process
  vllm_guard               {validated: <version>, minimum: <version>, refuse: [<version prefix>, ...], reason: <text>,
                           override_env: <VAR>}: refuse vLLM builds older than `minimum` or matching a refused prefix,
                           i.e. builds that cannot serve the model or serve it differently (set <VAR>=1 to override)
  hint                     a note printed when the server starts
"""
import json
import os
import shlex
import subprocess
import sys

import yaml

from .benchmark import PKG_ROOT

VLLM_CONFIG_DIR = os.path.join(PKG_ROOT, "configs", "vllm")
KNOWN = {"model", "served_model_name", "tensor_parallel_size", "data_parallel_size", "max_model_len", "dtype", "trust_remote_code", "model_impl",
         "reasoning_parser", "reasoning_parser_plugin", "generation_config", "attention_backend", "compilation_config",
         "hf_overrides", "enable_prefix_caching", "gpu_memory_utilization", "max_num_batched_tokens", "port", "extra_args",
         "env", "vllm_guard", "hint"}


def load_config(path: str) -> dict:
    if not os.path.exists(path):
        alt = os.path.join(VLLM_CONFIG_DIR, path if path.endswith(".yaml") else f"{path}.yaml")
        if not os.path.exists(alt):
            have = sorted(f for f in os.listdir(VLLM_CONFIG_DIR) if f.endswith(".yaml"))
            raise SystemExit(f"vLLM config {path!r} not found (shipped configs: {', '.join(have)})")
        path = alt
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    unknown = sorted(set(cfg) - KNOWN)
    if unknown:
        raise SystemExit(f"{path}: unknown key(s) {unknown}; allowed: {sorted(KNOWN)}")
    for k in ("model", "served_model_name"):
        if not cfg.get(k):
            raise SystemExit(f"{path}: `{k}` is required")
    cfg["_path"] = os.path.abspath(path)
    plug = cfg.get("reasoning_parser_plugin")
    if plug and not os.path.isabs(plug):
        cfg["reasoning_parser_plugin"] = os.path.normpath(os.path.join(os.path.dirname(cfg["_path"]), plug))
    return cfg


def served_names(cfg) -> list:
    v = cfg["served_model_name"]
    return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]


def _json(v) -> str:
    return json.dumps(v)


def build_argv(cfg: dict, port=None, model=None, extra=()) -> list:
    """`vllm serve` argument vector for a config (no shell quoting needed: JSON values are single arguments)."""
    a = ["vllm", "serve", str(model or cfg["model"]), "--served-model-name", *served_names(cfg)]
    if cfg.get("trust_remote_code"):
        a.append("--trust-remote-code")
    if cfg.get("model_impl"):
        a += ["--model-impl", str(cfg["model_impl"])]
    if cfg.get("dtype"):
        a += ["--dtype", str(cfg["dtype"])]
    a += ["--tensor-parallel-size", str(int(cfg.get("tensor_parallel_size") or 1)), "--port", str(int(port or cfg.get("port") or 8000))]
    dp = int(cfg.get("data_parallel_size") or 1)
    if dp > 1:
        # one RPC port per server, so that several data-parallel servers can run on one node
        a += ["--data-parallel-size", str(dp), "--data-parallel-rpc-port", str(29500 + int(port or cfg.get("port") or 8000) % 500)]
    if cfg.get("max_model_len"):
        a += ["--max-model-len", str(int(cfg["max_model_len"]))]
    if cfg.get("reasoning_parser_plugin"):
        a += ["--reasoning-parser-plugin", cfg["reasoning_parser_plugin"]]
    if cfg.get("reasoning_parser"):
        a += ["--reasoning-parser", str(cfg["reasoning_parser"])]
    if cfg.get("enable_prefix_caching"):
        a.append("--enable-prefix-caching")
    if cfg.get("gpu_memory_utilization") is not None:
        a += ["--gpu-memory-utilization", str(cfg["gpu_memory_utilization"])]
    if cfg.get("max_num_batched_tokens"):
        a += ["--max-num-batched-tokens", str(int(cfg["max_num_batched_tokens"]))]
    if cfg.get("attention_backend"):
        a += ["--attention-backend", str(cfg["attention_backend"])]
    if cfg.get("compilation_config"):
        a += ["--compilation-config", _json(cfg["compilation_config"])]
    if cfg.get("generation_config"):
        a += ["--override-generation-config", _json(cfg["generation_config"])]
    if cfg.get("hf_overrides"):
        a += ["--hf-overrides", _json(cfg["hf_overrides"])]
    a += [str(x) for x in (cfg.get("extra_args") or [])]
    a += [str(x) for x in extra]
    return a


def server_env(cfg: dict, gpus: str = None, visible_devices_env: str = "CUDA_VISIBLE_DEVICES", base=None) -> dict:
    env = dict(os.environ if base is None else base)
    env.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
    if gpus is not None and visible_devices_env:
        for v in visible_devices_env.split(","):
            if v:
                env[v] = gpus
    return env


def vllm_version():
    """Version of the vLLM that `vllm serve` will run (this interpreter first, then the `vllm` on PATH); None if unknown."""
    try:
        from importlib.metadata import version
        return version("vllm")
    except Exception:
        pass
    import shutil
    exe = shutil.which("vllm")
    if not exe:
        return None
    try:                       # the interpreter behind the `vllm` command reads the version without importing vLLM
        with open(exe) as fh:
            first = fh.readline().strip()
        if first.startswith("#!") and "python" in first:
            out = subprocess.run([*first[2:].split(), "-c", "import importlib.metadata as m; print(m.version('vllm'))"],
                                 capture_output=True, text=True, timeout=60).stdout.strip()
            if out:
                return out.splitlines()[-1].strip()
    except Exception:
        pass
    try:
        out = subprocess.run(["vllm", "--version"], capture_output=True, text=True, timeout=300).stdout.strip().splitlines()
        return out[-1].strip() if out else None
    except Exception:
        return None


def _older(version: str, minimum: str) -> bool:
    """Whether `version` is older than `minimum` (unknown or unparsable versions are not)."""
    try:
        from packaging.version import Version
        return Version(version) < Version(str(minimum))
    except Exception:
        return False


def check_vllm(cfg: dict, version=None, env=None):
    """Refuse vLLM builds the config marks as unable to serve the model (older than `minimum`) or as serving a different
    model (e.g. 0.21.x for K2-Horizon); warn on others."""
    g = cfg.get("vllm_guard") or {}
    if not g:
        return
    env = os.environ if env is None else env
    v = version or "unknown"
    ok = str(env.get(g.get("override_env") or "", "")) == "1"
    if g.get("minimum") and _older(v, g["minimum"]):
        if ok:
            print(f"[welllogbench] vLLM {v}: older than {g['minimum']}, overridden by {g.get('override_env')}=1", file=sys.stderr)
            return
        raise SystemExit(f"vLLM {v} is too old for {os.path.basename(cfg['_path'])}: {g.get('reason') or 'unsupported'}. "
                         f"Install vLLM >= {g['minimum']} (or set {g.get('override_env')}=1 to override)")
    for p in g.get("refuse") or []:
        if v.startswith(str(p)):
            if ok:
                print(f"[welllogbench] vLLM {v}: refused by {os.path.basename(cfg['_path'])}, overridden by {g.get('override_env')}=1", file=sys.stderr)
                return
            why = g.get("reason") or "this build serves the model differently"
            raise SystemExit(f"vLLM {v} is refused for {os.path.basename(cfg['_path'])}: {why}. Use the validated build "
                             f"{g.get('validated')} (or set {g.get('override_env')}=1 to override)")
    if g.get("validated") and v != str(g["validated"]) and not g.get("minimum"):
        print(f"[welllogbench] note: vLLM {v}; the published runs used {g['validated']}", file=sys.stderr)


def shell_line(argv, env_overrides: dict) -> str:
    pre = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env_overrides.items())
    return (pre + " " if pre else "") + " ".join(shlex.quote(x) for x in argv)


def serve(a):
    cfg = load_config(a.vllm_config)
    argv = build_argv(cfg, port=a.port, model=a.model, extra=a.vllm_args or ())
    gpus = a.gpus
    overrides = {k: str(v) for k, v in (cfg.get("env") or {}).items()}
    if gpus is not None and a.visible_devices_env:
        overrides.update({v: gpus for v in a.visible_devices_env.split(",") if v})
    if a.dry_run:
        print(shell_line(argv, overrides))
        return
    check_vllm(cfg, vllm_version())
    if cfg.get("hint"):
        print(f"[welllogbench] {cfg['hint'].strip()}", file=sys.stderr)
    print(f"[welllogbench] {shell_line(argv, overrides)}", file=sys.stderr, flush=True)
    os.execvpe(argv[0], argv, server_env(cfg, gpus, a.visible_devices_env))
