"""Model profiles (configs/profiles/*.yaml): the prompt mode, driver flags, token budgets and stage-2 kind per model family.

  full-context      any model, the full structured context (the leaderboard setting for external models)
  dfs               any model, Dynamic Feature Selection (the model first selects the context keys it needs)
  welllog-llm-grpo  WellLog-LLM GRPO checkpoints (K2-Horizon-7B / K2-Horizon-3.7B): training-layout prompts, DFS,
                    two-stage multi/cross with the stage-2 synthesis run by the harness
"""
import copy
import os

import yaml

from .benchmark import DATA, PKG_ROOT

PROFILE_DIR = os.path.join(PKG_ROOT, "configs", "profiles")

# Substrings that the legacy prompt builders interpret when they appear in the served model name.
# A profile may only use them when it pins the exact served name that the original runs used.
NAME_GATES = ("k2-qwen35cot", "dpo250fr", "k2v2-mix10k", "k2think-grpo320-fp32", "ministral-3-8b")
# Routing switches of the legacy client (allowed): a name containing "gemini" is sent to Google's OpenAI-compatible
# endpoint and "openrouter-<model>" to OpenRouter, both with OPENAI_API_KEY, regardless of --endpoint.
NAME_ROUTES = ("gemini", "openrouter")


def _fill(obj, mapping):
    if isinstance(obj, str):
        for k, v in mapping.items():
            obj = obj.replace("{" + k + "}", v)
        return obj
    if isinstance(obj, dict):
        return {k: _fill(v, mapping) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_fill(v, mapping) for v in obj]
    return obj


def available() -> list:
    return sorted(f[:-5] for f in os.listdir(PROFILE_DIR) if f.endswith(".yaml"))


def load_profile(name_or_path: str, run_dir: str) -> dict:
    path = name_or_path if os.path.exists(name_or_path) else os.path.join(PROFILE_DIR, f"{name_or_path}.yaml")
    if not os.path.exists(path):
        raise SystemExit(f"unknown profile {name_or_path!r}; choose one of {', '.join(available())} or pass a profile .yaml path")
    with open(path) as f:
        prof = yaml.safe_load(f)
    prof = _fill(prof, {"data": DATA, "run": os.path.abspath(run_dir)})
    prof["_path"] = os.path.abspath(path)
    return prof


def stage_cfg(prof: dict, stage: str, served_override: str = None) -> dict:
    """Resolved config for 'single' or 'mc_stage1' (served name: profile pin > CLI)."""
    cfg = copy.deepcopy(prof[stage])
    pinned = cfg.get("served_model_name")
    name = pinned or served_override
    if not name:
        raise ValueError(f"profile {prof['name']}: --served-model-name is required (the name your server exposes)")
    if not pinned:
        bad = [g for g in NAME_GATES if g in name.lower()]
        if bad:
            raise ValueError(f"served model name {name!r} contains {bad}, which the legacy prompt builders treat as a "
                             f"model-specific switch; serve the model under a neutral name")
        routes = [r for r in NAME_ROUTES if r in name.lower()]
        if routes:
            print(f"[welllogbench] note: model name {name!r} contains {routes}: the prompt drivers route it to that provider's API "
                  f"(OPENAI_API_KEY is used as the provider key)")
    cfg["served_model_name"] = name
    return cfg
