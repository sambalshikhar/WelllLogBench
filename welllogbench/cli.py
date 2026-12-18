"""WellLogBench: benchmark data, evaluation harness and WellLog-LLM GRPO reproduction.

typical use:
  welllogbench download                                       # benchmark + contexts from Hugging Face into data/
  welllogbench serve --vllm-config configs/vllm/custom-model.example.yaml --port 8000
  welllogbench serve --vllm-config nvidia/qwen4-reference-judge                # reference judge, port 8002
  welllogbench serve --vllm-config nvidia/qwen3-next-numerical-judge --port 8001  # numerical judge
  welllogbench run --profile full-context --served-model-name my-model --endpoint http://localhost:8000/v1 \\
      --split public60 --run-dir runs/my-model --judge-base-url http://localhost:8002/v1 \\
      --numerical-endpoint http://localhost:8001/v1
  welllogbench submit-file --run-dir runs/my-model             # leaderboard submission (upload on welllogbench.com)
  welllogbench wells context my_logs/ --out my_wells --formations tops.csv     # your own wells (Petrophys contexts)
  welllogbench wells ask --data my_wells --category porosity --well W --formation F --question "..." \
      --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --run-dir runs/my-wells
  welllogbench ui --endpoint http://localhost:8000/v1 --open  # the WellLogLLM page: upload a LAS file, see what Petrophys did, ask

profiles: full-context (any model, full context) | dfs (any model, Dynamic Feature Selection) |
          welllog-llm-grpo (WellLogLLM-3.7B, the post-trained K2-Horizon-3.7B)
docs: README.md and docs/ (evaluate, reproduce, vllm, scoring, leaderboard, cluster, data, wells, ui)
"""
import argparse
import hashlib
import json
import os
import shutil
import tarfile
import time

from . import benchmark as B
from .infer import log

HF_REPO = "EnergyAI-MBZUAI/WellLogBench"
REFERENCE_JUDGE = "Qwen/Qwen4-35B-A3B"     # judges.REFERENCE_JUDGE (repeated here so that parsing arguments imports no judge code)


# ------------------------------------------------------------------ argument groups
def _selection(p):
    g = p.add_argument_group("question selection (default: the whole benchmark)")
    g.add_argument("--basins", nargs="+", metavar="BASIN",
                   help=f"{', '.join(B.BASINS)}, or the name of your own wells' basin in --data")
    g.add_argument("--types", nargs="+", choices=B.TYPES)
    g.add_argument("--categories", nargs="+", choices=B.CATEGORIES)
    g.add_argument("--split", choices=B.SPLITS, help="only questions of this split (public60 is scored locally; "
                                                     "private40 is scored by the leaderboard)")
    g.add_argument("--limit", type=int, help="first N questions per (basin, type, category) cell (smoke tests)")


def _model(p):
    i = p.add_argument_group("model")
    i.add_argument("--served-model-name", help="model name your server exposes (welllog-llm-grpo pins its own name)")
    i.add_argument("--max-model-len", type=int, help="context length of the served model (default: profile, 262144)")
    i.add_argument("--tokenizer", help="local HF tokenizer / checkpoint dir for exact prompt budgeting (default: tiktoken o200k, "
                                       "which can let the longest prompts pass the context length); welllog-llm-grpo: pass the checkpoint dir to reproduce the published prompts (transformers >= 5.13)")
    i.add_argument("--reasoning-effort", help="chat_template_kwargs.reasoning_effort sent with every request (default: high)")
    i.add_argument("--select-reasoning-effort", help="welllog-llm-grpo: the reasoning effort of the feature-selection calls only "
                                                     "(default: the same as the answer calls, as in the published runs)")
    i.add_argument("--no-notes-union", action="store_true",
                   help="welllog-llm-grpo: repeat the processing notes in every lithological interval instead of stating them "
                        "once (the layout of the paper's runs)")
    i.add_argument("--hash-seed", type=int, default=0, help="PYTHONHASHSEED for the drivers (fixes feature-key order; default 0)")


def _data(p):
    p.add_argument("--data", help="data root (default: $WELLLOGBENCH_DATA or the repository's data/); a root of your own "
                                  "wells is written by `welllogbench wells context`")


def _profile_help():
    from .profiles import available
    return f"{' | '.join(available())} | path/to/profile.yaml"


def _parse(argv=None):
    ap = argparse.ArgumentParser(prog="welllogbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="<command>")

    d = sub.add_parser("download", help="download the benchmark from Hugging Face and unpack the contexts")
    d.add_argument("--repo-id", default=HF_REPO, help=f"Hugging Face dataset repo (default {HF_REPO})")
    d.add_argument("--revision", default=None, help="branch, tag or commit of the dataset repo (default: main)")
    d.add_argument("--force", action="store_true", help="re-unpack the contexts even if data/contexts exists")

    s = sub.add_parser("setup-data", help="verify and unpack already-downloaded context archives into data/contexts")
    s.add_argument("--force", action="store_true", help="re-unpack basins that are already unpacked")

    v = sub.add_parser("serve", help="start a vLLM server from a config in configs/vllm/ (or print the command)",
                       description="Build `vllm serve` from a YAML config (configs/vllm/) and run it. Arguments after `--` "
                                   "are appended to the vllm command.")
    v.add_argument("--vllm-config", required=True, help="YAML file, or the name of a config in configs/vllm/ (e.g. nvidia/k2-horizon-3.7b-grpo)")
    v.add_argument("--model", help="override the config's model (e.g. a local checkpoint directory)")
    v.add_argument("--port", type=int, help="override the config's port (default 8000)")
    v.add_argument("--gpus", help="GPU ids for this server, e.g. 0,1 (sets --visible-devices-env)")
    v.add_argument("--visible-devices-env", default="CUDA_VISIBLE_DEVICES",
                   help="env var(s), comma-separated, set to --gpus (HIP_VISIBLE_DEVICES on ROCm)")
    v.add_argument("--dry-run", action="store_true", help="print the command (with its environment) and exit")
    v.add_argument("vllm_args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)

    r = sub.add_parser("run", help="inference and/or judging and scoring from one process")
    r.add_argument("--profile", help=f"{_profile_help()} (default: <run-dir>/profile.yaml of a queue-built run)")
    r.add_argument("--run-dir", required=True, help="output directory (resumable: re-run the same command to continue)")
    r.add_argument("--mode", choices=["infer", "eval", "both"], default="both", help="infer: answers only; eval: judge + score "
                   "existing answers; both (default)")
    _data(r)
    _selection(r)
    _model(r)
    i = r.add_argument_group("inference")
    i.add_argument("--endpoint", nargs="+", default=[], help="OpenAI-compatible base URL(s) serving the model; cells are sharded across them")
    i.add_argument("--api-key", help="key for the model endpoint (default: $OPENAI_API_KEY or 'EMPTY')")
    i.add_argument("--shards-per-endpoint", type=int, default=1)
    i.add_argument("--cells-per-endpoint", type=int, default=2, help="concurrent driver processes per endpoint")
    i.add_argument("--rounds", type=int, default=3, help="driver rounds (later rounds fill in missing questions)")
    i.add_argument("--no-proxy-for-endpoints", action="store_true", help="bypass HTTP(S) proxies for the model endpoint(s)")
    e = r.add_argument_group("evaluation (public60 only; private40 is scored by the leaderboard)")
    e.add_argument("--judge-mode", choices=["sync", "batch", "batch-collect", "skip"], default="sync",
                   help="reference judge: sync calls, OpenAI Batch API for OpenAI models (submit; re-run with "
                        "batch-collect), or skip")
    e.add_argument("--judge-model", default=REFERENCE_JUDGE,
                   help=f"reference judge model (default {REFERENCE_JUDGE}, the leaderboard's judge, served with "
                        "configs/vllm/nvidia/qwen4-reference-judge.yaml)")
    e.add_argument("--judge-base-url", help="OpenAI-compatible base URL of the reference judge's server, e.g. "
                                            "http://localhost:8002/v1 (required for the default judge; leave out for an "
                                            "OpenAI model)")
    e.add_argument("--judge-concurrency", type=int, default=16)
    e.add_argument("--numerical-endpoint", help="base URL of the numerical judge (Qwen3-Next-80B-A3B-Instruct); omit to skip")
    e.add_argument("--numerical-model", default="qwen3next-judge")
    e.add_argument("--numerical-concurrency", type=int, default=8)
    e.add_argument("--numerical-single-temperature", type=float, help="fixed temperature for the single-formation numerical "
                   "judge (default: server default, as in the paper)")

    q = sub.add_parser("queue", help="multi-node work queue on a shared filesystem (build | status | requeue)")
    qs = q.add_subparsers(dest="qcmd", required=True, metavar="<queue command>")
    qb = qs.add_parser("build", help="write the cells of a run")
    qb.add_argument("--profile", required=True, help=_profile_help())
    qb.add_argument("--run-dir", required=True)
    qb.add_argument("--questions-per-cell", type=int, default=1, help="questions per driver invocation (1 = best load balancing)")
    _data(qb)
    _selection(qb)
    _model(qb)
    for name, hlp in (("status", "cells done / running / pending / failed"), ("requeue", "re-run failed cells")):
        x = qs.add_parser(name, help=hlp)
        x.add_argument("--run-dir", required=True)
        if name == "requeue":
            x.add_argument("--failed", action="store_true", help="re-run cells that finished with a non-zero exit code")
            x.add_argument("--stage1-rejects", action="store_true",
                           help="welllog-llm-grpo: regenerate stage-1 of questions whose units failed the stage-2 gates (once)")

    w = sub.add_parser("worker", help="start model server(s) on this node and drain the queue")
    srv = w.add_mutually_exclusive_group(required=True)
    srv.add_argument("--vllm-config", help="serve each replica from this vLLM config (configs/vllm/*.yaml)")
    srv.add_argument("--serve-cmd", help="any server command template; placeholders {port} {gpus} {tp} {replica} (other braces "
                                         "are passed through unchanged)")
    srv.add_argument("--endpoint", nargs="+", help="use already-running servers instead")
    w.add_argument("--run-dir", required=True)
    _data(w)
    w.add_argument("--model", help="with --vllm-config: override the config's model (e.g. a local checkpoint directory)")
    w.add_argument("--replicas", type=int, default=1, help="servers per node")
    w.add_argument("--gpus-per-replica", type=int, help="GPUs per server (default: the config's tensor_parallel_size, else 8)")
    w.add_argument("--visible-devices-env", default="CUDA_VISIBLE_DEVICES",
                   help="env var(s) (comma-separated) set to each server's GPU list, e.g. CUDA_VISIBLE_DEVICES or HIP_VISIBLE_DEVICES; '' = none")
    w.add_argument("--base-port", type=int, default=8100)
    w.add_argument("--slots-per-server", type=int, default=4, help="cells run concurrently against each server")
    w.add_argument("--server-timeout", type=int, default=1800, help="seconds to wait for a server to become ready")
    w.add_argument("--stale-minutes", type=float, default=30, help="a claim without a heartbeat for this long is reclaimed")
    w.add_argument("--max-attempts", type=int, default=3)
    w.add_argument("--api-key", help="key for the model servers (default: $OPENAI_API_KEY or 'EMPTY')")

    f = sub.add_parser("submit-file", help="write the leaderboard submission file of a run (upload on welllogbench.com)")
    f.add_argument("--run-dir", required=True)
    f.add_argument("--out", help="output path (default: <run-dir>/submission.jsonl)")
    f.add_argument("--model-name", help="model name recorded in the summary")
    _data(f)

    wl = sub.add_parser("wells", help="your own wells: Petrophys contexts from your logs, your questions, the same answering "
                                      "pipeline (context | add | ask | list)")
    ws = wl.add_subparsers(dest="wcmd", required=True, metavar="<wells command>")
    wc = ws.add_parser("context", help="interpret your logs with Petrophys into a data root (the benchmark's context layout)")
    wc.add_argument("logs", help="a well file (LAS, DLIS, CSV, TSV) or a folder of them")
    wc.add_argument("--out", required=True, help="data root to write (pass it as --data afterwards)")
    wc.add_argument("--name", default="mywells", help="basin name of these wells (default mywells)")
    wc.add_argument("--formations", help="formation tops (CSV/Excel; a `well` column for several wells), as for petrophys.read")
    wc.add_argument("--lithology", help="lithology intervals (CSV/Excel), as for petrophys.read")
    wc.add_argument("--lithology-codes", help="lithology codebook for a lithology-code curve (CSV/Excel)")
    wc.add_argument("--zones", help="your own intervals instead of formations (CSV/Excel: zone, top, bottom[, well])")
    wc.add_argument("--setting", action="append", default=[], metavar="NAME=VALUE",
                    help="an interpretation setting of petrophys.interpret, e.g. rw=0.07 or rw_meas_temp='230 degF' (repeatable)")
    wc.add_argument("--pattern", help="files to read in a folder (default *.las)")
    wc.add_argument("--recursive", action="store_true", help="search nested folders")
    wc.add_argument("--well", action="append", dest="well_names", metavar="WELL", help="only these wells (repeatable)")
    wc.add_argument("--tops-rank", help="formation level of the tops: group, formation or member")
    wc.add_argument("--lithology-domain", help="clastic, carbonate, evaporite or auto")
    wc.add_argument("--min-thickness", type=float, help="smallest lithology group, in the well's depth unit")
    wc.add_argument("--depth-unit", help="depth unit of CSV/TSV logs (m or ft); also the basin's unit if the wells record none")
    for name, hlp in (("add", "add questions to a data root"),
                      ("ask", "add questions and answer them with a served model (same prompts as the benchmark)")):
        x = ws.add_parser(name, help=hlp)
        x.add_argument("--data", required=True, help="data root from `welllogbench wells context`")
        x.add_argument("--name", help="basin name in the data root (default: the only one)")
        x.add_argument("--questions", help="JSONL/JSON file: one object per question (question, category, type, well or wells, "
                                           "formation or formations, optional sub_category, reference_answer)")
        x.add_argument("--question", help="one question")
        x.add_argument("--category", choices=B.CATEGORIES)
        x.add_argument("--type", choices=B.TYPES, default="single", help="single (default), multi (wells) or cross (formations)")
        x.add_argument("--well", help="single / cross: the well")
        x.add_argument("--wells", nargs="+", help="multi: the wells")
        x.add_argument("--formation", help="single / multi: the formation")
        x.add_argument("--formations", nargs="+", help="cross: the formations")
        x.add_argument("--sub-category", help="sub-category of the category map (default: the best match to the question; "
                                              "`welllogbench wells list --categories` shows them)")
        x.add_argument("--reference-answer", help="your reference answer: the question is then judged by `run --mode eval`")
        if name == "ask":
            x.add_argument("--profile", required=True, help=_profile_help())
            x.add_argument("--run-dir", required=True, help="output directory (answers accumulate: one run dir per data root)")
            x.add_argument("--endpoint", nargs="+", required=True, help="OpenAI-compatible base URL(s) serving the model")
            x.add_argument("--api-key", help="key for the model endpoint (default: $OPENAI_API_KEY or 'EMPTY')")
            _model(x)
    wls = ws.add_parser("list", help="wells, formations and questions of a data root, or the sub-categories of a category")
    wls.add_argument("--data", help="data root")
    wls.add_argument("--name", help="basin name in the data root (default: all)")
    wls.add_argument("--categories", nargs=2, metavar=("TYPE", "CATEGORY"), help="sub-categories, e.g. single porosity")

    u = sub.add_parser("ui", help="the WellLogLLM page on this computer: upload a LAS file, see what Petrophys computed "
                                  "from it, ask a question and watch the answer being built")
    u.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1: this computer only)")
    u.add_argument("--port", type=int, default=7870)
    u.add_argument("--runs", default="./welllogbench-ui", help="folder for uploads, contexts and the questions asked "
                                                               "(default ./welllogbench-ui)")
    u.add_argument("--endpoint", help="OpenAI-compatible base URL serving the model (or connect it in the page: Model)")
    u.add_argument("--profile", default="welllog-llm-grpo", help=f"{_profile_help()} (default welllog-llm-grpo)")
    u.add_argument("--api-key", help="key for the model endpoint (default: $OPENAI_API_KEY or 'EMPTY')")
    u.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                   help="another host name this server answers to (a tunnel or a proxy in front of it); repeatable")
    u.add_argument("--open", action="store_true", help="open the page in the browser")
    _model(u)

    c = sub.add_parser("scores", help="recompute RESULTS.md / results.json from the judge files of a run (no judge calls)")
    c.add_argument("--run-dir", required=True)
    c.add_argument("--no-numerical", action="store_true", help="ignore numerical-judge scores (Trust from three criteria)")
    _data(c)
    return ap.parse_args(argv)


# ------------------------------------------------------------------ data
def download(repo_id=HF_REPO, revision=None, force=False):
    """Fetch data/{benchmark, benchmark.jsonl, contexts_archives, assets} from the dataset repo into WELLLOGBENCH_DATA."""
    from huggingface_hub import snapshot_download
    os.makedirs(B.DATA, exist_ok=True)
    tmp = os.path.join(B.DATA, ".hf_download")
    snapshot_download(repo_id, repo_type="dataset", revision=revision, local_dir=tmp, allow_patterns=["data/**"])
    src = os.path.join(tmp, "data")
    for name in os.listdir(src):
        dst = os.path.join(B.DATA, name)
        if os.path.isdir(dst) and name != "contexts":
            shutil.rmtree(dst)
        os.replace(os.path.join(src, name), dst)
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"downloaded {repo_id} ({revision or 'main'}) into {B.DATA}")
    setup_data(force)


def setup_data(force=False):
    arch = B.CONTEXT_ARCHIVES
    sums_file = os.path.join(arch, "SHA256SUMS")
    if not os.path.exists(sums_file):
        raise SystemExit(f"{sums_file} not found; run `welllogbench download` first")
    sums = {}
    for line in open(sums_file):
        if line.strip():
            h, name = line.split()
            sums[name] = h
    os.makedirs(B.CONTEXTS, exist_ok=True)
    for name, h in sorted(sums.items()):
        basin = name.split(".")[0]
        dst = os.path.join(B.CONTEXTS, basin)
        if os.path.isdir(dst) and not force:
            log(f"{basin}: already unpacked ({dst})")
            continue
        p = os.path.join(arch, name)
        got = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if got != h:
            raise SystemExit(f"{name}: checksum mismatch ({got} != {h}); re-download the archive")
        with tarfile.open(p) as tf:
            try:
                tf.extractall(B.CONTEXTS, filter="data")
            except TypeError:                                  # Python without tarfile extraction filters
                tf.extractall(B.CONTEXTS)
        log(f"{basin}: unpacked to {dst}")


# ------------------------------------------------------------------ run
def _questions(a, run_dir):
    meta = os.path.join(run_dir, "queue", "meta.json")
    if os.path.exists(meta) and not any(getattr(a, k, None) for k in ("basins", "types", "categories", "split", "limit")):
        keys = set(json.load(open(meta))["questions"])
        return [q for q in B.load().values() if q.key in keys]
    from .fleet import select
    return select(vars(a))


def run(a):
    from .answers import collect, read
    from .infer import run_drivers
    from .profiles import load_profile
    B.check_data(contexts=a.mode != "eval")
    meta = os.path.join(a.run_dir, "queue", "meta.json")
    if not a.profile and not os.path.exists(os.path.join(a.run_dir, "profile.yaml")):
        raise SystemExit(f"--profile is required ({_profile_help()})")
    os.makedirs(a.run_dir, exist_ok=True)
    prof = load_profile(a.profile or os.path.join(a.run_dir, "profile.yaml"), a.run_dir)
    if os.path.exists(meta):
        margs = json.load(open(meta))["args"]
        a.served_model_name = a.served_model_name or margs.get("served_model_name")
        a.no_notes_union = a.no_notes_union or bool(margs.get("no_notes_union"))
    qas = _questions(a, a.run_dir)
    json.dump({"profile": prof["_path"], "argv": {k: v for k, v in vars(a).items() if k != "api_key"}, "questions": len(qas),
               "started": time.strftime("%F %T")}, open(os.path.join(a.run_dir, "run_config.json"), "w"), indent=1)
    log(f"profile {prof['name']} | {len(qas)} questions | mode {a.mode}" + (" | notes union off" if a.no_notes_union else ""))
    args = vars(a)
    if a.mode in ("infer", "both"):
        if not a.endpoint:
            raise SystemExit("--endpoint is required for inference (or use `queue build` + `worker` on a cluster)")
        from .stage2 import purge_driver_records, run_stage2
        run_drivers(prof, qas, a.endpoint, a.run_dir, args, rounds=a.rounds)
        if prof.get("mc_stage2") not in (None, "inline"):
            for rnd in range(2):
                rejects = run_stage2(prof, qas, a.endpoint, a.run_dir, args)
                if not rejects:
                    break
                log(f"regenerating stage-1 for {len(rejects)} question(s) whose units failed the gates")
                purge_driver_records(a.run_dir, [q.key for q in rejects])
                run_drivers(prof, qas, a.endpoint, a.run_dir, args, rounds=a.rounds)
        collect(prof, qas, a.run_dir)
    if a.mode in ("eval", "both"):
        ap = os.path.join(a.run_dir, "answers.jsonl")
        if a.mode == "eval" or not os.path.exists(ap):
            collect(prof, qas, a.run_dir)
        rows = read(ap)
        from . import judges, score
        if a.judge_mode == "sync":
            judges.primary_sync(rows, a.run_dir, a.judge_model, a.judge_concurrency, base_url=a.judge_base_url)
        elif a.judge_mode == "batch":
            judges.primary_batch_submit(rows, a.run_dir, a.judge_model)
        elif a.judge_mode == "batch-collect":
            judges.primary_batch_collect(a.run_dir)
        if a.numerical_endpoint:
            judges.numerical(rows, a.run_dir, a.numerical_endpoint, a.numerical_model, concurrency=a.numerical_concurrency,
                             single_temperature=a.numerical_single_temperature)
        score.report(a.run_dir, numerical=bool(a.numerical_endpoint) or os.path.exists(os.path.join(a.run_dir, "judge_numerical.jsonl")),
                     model_label=a.served_model_name or prof["name"])


def _wells(a):
    from . import wells as W
    if a.wcmd == "context":
        settings = dict(W.parse_setting(s) for s in a.setting)
        W.build(a.logs, a.out, a.name, formations=a.formations, lithology=a.lithology, lithology_codes=a.lithology_codes,
                zones=a.zones, settings=settings, pattern=a.pattern, recursive=a.recursive, well_names=a.well_names,
                reader_options={"depth_unit": a.depth_unit} if a.depth_unit else None, tops_rank=a.tops_rank,
                lithology_domain=a.lithology_domain, min_thickness=a.min_thickness, depth_unit=a.depth_unit)
        return
    if a.wcmd == "list":
        if a.categories:
            for main, sub, examples in W.categories(*a.categories):
                print(f"{main} / {sub}" + (f"  e.g. {examples[0]}" if examples else ""))
            return
        if not a.data:
            raise SystemExit("--data is required (or --categories TYPE CATEGORY)")
        for name in ([a.name] if a.name else W.names(a.data)):
            print(json.dumps(W.summary(a.data, name), indent=1))
        return
    names = W.names(a.data)
    name = a.name or (names[0] if len(names) == 1 else None)
    if not name:
        raise SystemExit(f"--name is required: {a.data} holds {', '.join(names) or 'no basin of your own wells'}")
    rows = W.read_rows(a.questions) if a.questions else []
    if a.question:
        if not a.category:
            raise SystemExit("--category is required with --question")
        rows.append({k: v for k, v in dict(question=a.question, category=a.category, type=a.type, well=a.well, wells=a.wells,
                                         formation=a.formation, formations=a.formations, sub_category=a.sub_category,
                                         reference_answer=a.reference_answer).items() if v})
    if not rows:
        raise SystemExit("give --question (with --category, --well / --wells, --formation / --formations) or --questions FILE")
    B.set_data(a.data)
    added = W.add(a.data, name, rows)
    if a.wcmd == "add":
        return
    argv = ["run", "--data", a.data, "--profile", a.profile, "--run-dir", a.run_dir, "--mode", "infer", "--basins", name,
            "--endpoint", *a.endpoint]
    for flag in ("served_model_name", "max_model_len", "tokenizer", "reasoning_effort", "select_reasoning_effort", "api_key"):
        if getattr(a, flag, None):
            argv += [f"--{flag.replace('_', '-')}", str(getattr(a, flag))]
    if a.no_notes_union:
        argv.append("--no-notes-union")
    run(_parse(argv))
    from .answers import read
    got = {B.norm(r["question"]): r for r in read(os.path.join(a.run_dir, "answers.jsonl"))}
    for rec in added:
        r = got.get(B.norm(rec["question"])) or {}
        print(f"\n## {rec['question']}\n[{r.get('status', 'missing')}] {r.get('well_name') or ''} {r.get('formation_name') or ''}\n")
        print(r.get("answer") or r.get("answer_raw") or "(no answer: see the logs in the run dir)")


def main(argv=None):
    a = _parse(argv)
    if a.cmd in ("submit-file", "scores") and not a.data:      # the data root the run used (run_config.json)
        cfg = os.path.join(a.run_dir, "run_config.json")
        if os.path.exists(cfg):
            a.data = (json.load(open(cfg)).get("argv") or {}).get("data")
    if getattr(a, "data", None) and a.cmd != "wells":
        B.set_data(a.data)
    if getattr(a, "basins", None):
        unknown = sorted(set(a.basins) - set(B.basins()))
        if unknown:
            raise SystemExit(f"--basins {' '.join(unknown)}: not in {B.DATA} (basins: {', '.join(B.basins())})")
    if a.cmd == "wells":
        _wells(a)
        return
    if a.cmd == "ui":
        from .ui.server import serve
        serve(a.host, a.port, a.runs, {"endpoint": a.endpoint, "profile": a.profile, "served": a.served_model_name,
                                       "tokenizer": a.tokenizer, "max_model_len": a.max_model_len,
                                       "api_key": a.api_key or os.environ.get("OPENAI_API_KEY", "")},
              allow_hosts=a.allow_host, open_browser=a.open)
        return
    if a.cmd == "run":
        run(a)
    elif a.cmd == "setup-data":
        setup_data(a.force)
    elif a.cmd == "download":
        download(a.repo_id, a.revision, a.force)
    elif a.cmd == "serve":
        from .serve import serve
        if a.vllm_args and a.vllm_args[0] == "--":
            a.vllm_args = a.vllm_args[1:]
        serve(a)
    elif a.cmd == "worker":
        from .fleet import worker
        if a.gpus_per_replica is None:
            if a.vllm_config:
                from .serve import load_config
                cfg = load_config(a.vllm_config)
                a.gpus_per_replica = int(cfg.get("tensor_parallel_size") or 1) * int(cfg.get("data_parallel_size") or 1)
            else:
                a.gpus_per_replica = 8
        B.check_data()
        worker(a)
    elif a.cmd == "queue":
        from . import fleet
        if a.qcmd == "build":
            B.check_data()
            fleet.build(vars(a))
        elif a.qcmd == "status":
            print(json.dumps(fleet.Queue(a.run_dir).status()))
        elif a.qcmd == "requeue":
            fleet.requeue(a)
    elif a.cmd == "submit-file":
        from .submit import write
        write(a.run_dir, a.out, a.model_name)
    elif a.cmd == "scores":
        from . import score
        if not os.path.exists(os.path.join(a.run_dir, "answers.jsonl")):
            raise SystemExit(f"{a.run_dir}/answers.jsonl not found")
        score.report(a.run_dir, numerical=not a.no_numerical)


if __name__ == "__main__":
    main()
