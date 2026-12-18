"""Inference: run the benchmark prompt drivers (welllogbench/engines/<engine>) against OpenAI-compatible endpoints.

Each (basin, question type, category) is a *cell*. A cell is sharded across the endpoints you pass; every shard is
one driver process (the drivers parallelise requests internally). Drivers resume from their own output files, so
re-running a cell only fills in missing questions; `rounds` > 1 re-runs cells that still have gaps.

Output layout (run_dir):
  eval_subset/<basin layout>     the benchmark records being answered (filtered copy, same file names)
  raw/<basin>/<qa type dir>/     driver output files ({metadata, qa_pairs})
  logs/                          one log per driver process
  stage2/                        stage-2 synthesis answers of the welllog-llm-grpo profile (see stage2.py)
  answers.jsonl                  final answers, one per question (collect())
"""
import glob
import json
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

from . import benchmark as B
from .profiles import stage_cfg

ENGINES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "engines")
TIKTOKEN_DIR = os.path.join(ENGINES, "assets", "tiktoken")
ENGINE_NAMES = ("baseline", "posttrained_grpo")
TRACE_ENV = "WELLLOGBENCH_TRACE"       # an events file: the run's model calls are traced (welllogbench/trace.py)


def engine_dir(name: str) -> str:
    """One engine per driver tree that produced the published results (see engines/README.md)."""
    if name not in ENGINE_NAMES:
        raise ValueError(f"unknown engine {name!r}; expected one of {ENGINE_NAMES}")
    return os.path.join(ENGINES, name)
DRIVER = {"single": "eval_generate_single_form_answer.py", "multi": "eval_generate_multiwell_answer.py",
          "cross": "eval_generate_crossform_answer.py"}
_print_lock = threading.Lock()


def log(msg):
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_eval_subset(qas: List[B.QA], run_dir: str) -> Dict[str, str]:
    """Copy the selected benchmark records into run_dir/eval_subset with the original layout/file names.
    Returns basin -> eval dir."""
    keys = {q.key for q in qas}
    out = {}
    by_file = defaultdict(list)
    for q in qas:
        by_file[q.eval_file].append(q)
    for f in by_file:
        rel = os.path.relpath(f, B.BENCH)                    # aligned_<basin>/qa_pairs_eval_x/<type dir>/<file>.json
        dst = os.path.join(run_dir, "eval_subset", rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        recs = [r for r in json.load(open(f)) if isinstance(r, dict) and B.norm(r.get("question", "")) in keys]
        with open(dst, "w") as fh:
            json.dump(recs, fh, indent=1)
        basin = rel.split(os.sep)[0].replace("aligned_", "")
        out[basin] = os.path.join(run_dir, "eval_subset", *rel.split(os.sep)[:2])
    return out


def _driver_env(prof, cfg, basin, cat, endpoint, args, run_dir):
    env = dict(os.environ)
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY") if args.get("no_proxy_for_endpoints") else ():
        env.pop(k, None)
    name = cfg["served_model_name"]
    env.update({
        "OPENAI_API_KEY": args.get("api_key") or os.environ.get("OPENAI_API_KEY", "EMPTY"),
        "OPENAI_API_ENDPOINT": endpoint, "OPENAI_MODEL": name, "OPENAI_AUDIT_MODEL": name, "OPENAI_REVISION_MODEL": name,
        "BASIN": basin, "EVAL_CATEGORY": cat,
        "DEPTH_UNIT": B.depth_unit(basin),                          # ft on COSTA and Danish, m on GeoLink
        "MAX_MODEL_LEN": str(args.get("max_model_len") or prof["max_model_len"]),
        "RESERVED_GENERATION_TOKENS": str(cfg["reserved_generation_tokens"]),
        "PROMPT_TOKEN_SAFETY_MARGIN": str(prof.get("safety_margin", 2048)),
        "TIKTOKEN_CACHE_DIR": TIKTOKEN_DIR, "PYTHONUNBUFFERED": "1",
        "PYTHONHASHSEED": str(args.get("hash_seed", 0)),       # the feature-filter key order is set-based; fixed seed = reproducible prompts
        "MC_AUDIT_ROOT": os.path.join(run_dir, "audit", "mc_stage1"),
    })
    if args.get("tokenizer"):                                    # HF tokenizer for exact prompt budgeting (else tiktoken o200k)
        env["MODEL_PATH"] = env["TOKENIZER_MODEL_PATH"] = args["tokenizer"]
    if args.get("reasoning_effort"):
        env["REASONING_EFFORT_OVERRIDE"] = args["reasoning_effort"]
    if args.get("select_reasoning_effort"):                      # the feature-selection calls only (engines' _reasoning_effort.py)
        env["SELECT_REASONING_EFFORT"] = args["select_reasoning_effort"]
    if args.get("no_proxy_for_endpoints"):
        env["no_proxy"] = env["NO_PROXY"] = "*"
    if basin in B.BASINS and env["DEPTH_UNIT"] == "m":            # GeoLink: prompts as run
        env.pop("DEPTH_UNIT")
        env.pop("BASIN_UNITS_FIX", None)
    else:                                                         # the depth log's unit line follows the basin
        env["BASIN_UNITS_FIX"] = "1"
    td3 = B.td3_assets()                                         # frozen post-training templates (welllog-llm-grpo)
    if td3:
        env.setdefault("TD3_ASSETS_JSON", td3)
    elif (cfg.get("env") or {}).get("TD3_GS480_ALIGN"):
        raise SystemExit(f"the post-trained prompt templates ({B.TD3_ASSETS}) are not under {B.DATA}/assets or "
                         f"{B.BENCHMARK_DATA}/assets: run `welllogbench download` (or set WELLLOGBENCH_DATA to the benchmark)")
    env.update({k: str(v) for k, v in (cfg.get("env") or {}).items()})
    if args.get("no_notes_union"):                               # --no-notes-union: the leaderboard prompts
        env.pop("NOTES_UNION", None)
    if env.get("MC_AUDIT_ROOT"):
        os.makedirs(env["MC_AUDIT_ROOT"], exist_ok=True)
    return env


def _run_shard(task):
    prof, cfg, typ, basin, cat, eval_dir, n_shards, idx, endpoint, args, run_dir = task
    save = os.path.join(run_dir, "raw", basin, B.TYPE_DIR[typ])
    os.makedirs(save, exist_ok=True)
    mml = str(args.get("max_model_len") or prof["max_model_len"])
    env = _driver_env(prof, cfg, basin, cat, endpoint, args, run_dir)
    traced = []
    if env.get(TRACE_ENV):                                      # a traced run (welllogbench/trace.py): the same driver,
        traced = ["-m", "welllogbench.trace"]                   # its model calls written to the events file and streamed
        env["PYTHONPATH"] = os.pathsep.join(x for x in (B.PKG_ROOT, env.get("PYTHONPATH")) if x)
    cmd = [sys.executable, "-u", *traced, os.path.join(engine_dir(cfg["engine"]), DRIVER[typ]), "--save-dir", save, "--basin", basin,
           "--prompt-stats-dir", B.context_dir(basin), "--eval-dir", eval_dir, "--max-model-len", mml,
           "--reserved-generation-tokens", str(cfg["reserved_generation_tokens"]), *cfg.get("driver_flags", []),
           "--categories", cat, "--num-shards", str(n_shards), "--shard-index", str(idx)]
    work = os.path.join(run_dir, "work", f"{basin}_{typ}_{cat}_{idx}")    # drivers write debug context dumps into their cwd
    os.makedirs(work, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "logs"), exist_ok=True)
    lp = os.path.join(run_dir, "logs", f"{basin}_{typ}_{cat}_s{idx}of{n_shards}.log")
    t0 = time.time()
    with open(lp, "a") as lf:
        rc = subprocess.run(cmd, cwd=work, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
    log(f"driver {basin}/{typ}/{cat} shard {idx}/{n_shards} rc={rc} ({time.time() - t0:.0f}s) log={lp}")
    return rc


def driver_records(run_dir: str) -> Dict[str, dict]:
    """question key -> latest driver record (all shards / rounds)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(run_dir, "raw", "*", "qa_pairs_*", "*.json")), key=os.path.getmtime):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        for r in (d.get("qa_pairs", []) if isinstance(d, dict) else d):
            if isinstance(r, dict) and r.get("question"):
                out[B.norm(r["question"])] = r
    return out


def _has_output(qa: B.QA, rec: dict, two_stage_external: bool) -> bool:
    if rec is None:
        return False
    if qa.type != "single" and two_stage_external:
        field = "well_analyses" if qa.type == "multi" else "formation_analyses"
        an = rec.get(field) or {}
        return bool(an) and set(an) == set(qa.units) and all(len(str(v).strip()) > 0 for v in an.values())
    return len(str(rec.get("answer") or "").strip()) > 0


def check_tokenizer(path: str):
    """--tokenizer must load: the engines fall back to tiktoken o200k on any load error, which trims long prompts at a
    different point than the published runs (K2-Horizon checkpoints need transformers >= 5.13)."""
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    except Exception as exc:
        sys.exit(f"--tokenizer {path} could not be loaded ({type(exc).__name__}: {exc}); "
                 "install transformers>=5.13 or omit --tokenizer to budget prompts with tiktoken o200k")
    try:                       # the drivers count prompts through the chat template, which needs jinja2
        tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
    except Exception as exc:
        sys.exit(f"--tokenizer {path}: its chat template does not render ({type(exc).__name__}: {exc}); "
                 "pip install jinja2 (the drivers would otherwise count prompt tokens with tiktoken o200k)")


NO_TOKENIZER = ("prompts are counted with tiktoken o200k, not the model's tokenizer: the longest full-context prompts can pass "
                "the server's context length and stay unanswered. Pass --tokenizer <the model's checkpoint or tokenizer folder>")


def too_long_prompts(run_dir: str) -> bool:
    """Did the server refuse a prompt for its length in this run (driver logs)?"""
    for f in glob.glob(os.path.join(run_dir, "logs", "*.log")):
        with open(f, errors="replace") as fh:
            if any("maximum context length" in line for line in fh):
                return True
    return False


def run_drivers(prof: dict, qas: List[B.QA], endpoints: List[str], run_dir: str, args: dict, rounds: int = 2):
    """Run every cell until each question has a driver record (or `rounds` is exhausted)."""
    if args.get("tokenizer"):
        check_tokenizer(args["tokenizer"])
    else:
        log(f"note: {NO_TOKENIZER}")
    eval_dirs = write_eval_subset(qas, run_dir)
    external = prof.get("mc_stage2") not in (None, "inline")
    shards_per_ep = int(args.get("shards_per_endpoint", 1))
    for rnd in range(1, rounds + 1):
        recs = driver_records(run_dir)
        todo = [q for q in qas if not _has_output(q, recs.get(q.key), external)]
        if not todo:
            break
        cells = sorted({(q.type, q.basin, q.category) for q in todo})
        tasks = []
        for typ, basin, cat in cells:
            cfg = stage_cfg(prof, "single" if typ == "single" else "mc_stage1", args.get("served_model_name"))
            # shard count from the WHOLE cell so it is identical in every round: each shard resumes its own output file
            n = max(1, min(len(endpoints) * shards_per_ep, sum(1 for q in qas if (q.type, q.basin, q.category) == (typ, basin, cat))))
            for i in range(n):
                tasks.append((prof, cfg, typ, basin, cat, eval_dirs[basin], n, i, endpoints[i % len(endpoints)], args, run_dir))
        log(f"round {rnd}: {len(todo)} questions missing -> {len(cells)} cells / {len(tasks)} driver processes "
            f"on {len(endpoints)} endpoint(s)")
        with ThreadPoolExecutor(max_workers=max(1, len(endpoints) * int(args.get("cells_per_endpoint", 2)))) as ex:
            list(ex.map(_run_shard, tasks))
    recs = driver_records(run_dir)
    missing = [q for q in qas if not _has_output(q, recs.get(q.key), external)]
    log(f"drivers done: {len(qas) - len(missing)}/{len(qas)} questions have output" + (f"; {len(missing)} still missing" if missing else ""))
    if missing and too_long_prompts(run_dir):
        log("the server refused prompts longer than its context length (see logs/)"
            + (": check --max-model-len" if args.get("tokenizer") else f": {NO_TOKENIZER}") + ", then run the same command again")
    return missing
