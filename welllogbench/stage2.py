"""Stage-2 synthesis of the welllog-llm-grpo profile (multi-well / cross-formation questions).

Stage-1 (one analysis per well / formation) comes from the prompt drivers (infer.py, SKIP_INLINE_S2=1). Stage-2 builds the
locked synthesis prompt (engines/posttrained_grpo/_synth_inference_prompt.py) from the stage-1 analyses and generates the
final answer, as in the runs behind the paper:

  stage-1 gate : every unit must already be clean (finish=stop upstream, no reasoning/control tokens, >= 500 chars);
                 a question whose units fail is reported back so its stage-1 can be regenerated;
  answer gates : finish=stop, parse_synth_answer, >= min_chars, contains '##', no reasoning tags; 3 attempts.
"""
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List

from . import benchmark as B
from .infer import driver_records, engine_dir, log

MC_ENGINE = engine_dir("posttrained_grpo")
if MC_ENGINE not in sys.path:
    sys.path.insert(0, MC_ENGINE)
import _answer_sanitize as SAN                       # noqa: E402  (posttrained_grpo engine module)
import _synth_inference_prompt as SYN                 # noqa: E402

TAGS = re.compile(r'</?think(?:_fast)?>|<\|[^>]+\|>|</?ifm\|think>', re.I)


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_DEFS = {}


def log_definitions(typ):
    if typ not in _DEFS:
        folder = "multi_well" if typ == "multi" else "cross_formation"
        _DEFS[typ] = _module(f"logdefs_{typ}", os.path.join(MC_ENGINE, folder, "log_definitions.py")).log_metadata_definitions
    return _DEFS[typ]


# ---------------------------------------------------------------- stage-1 gates
def gate_unit_strict(text: str):
    """The stored unit must already be clean (stage-1 contract)."""
    a = str(text or "")
    clean = SAN.gate_stage1([a], min_len=500, label="unit")[0]
    if clean != a or SYN.parse_synth_answer(a) != a or TAGS.search(a):
        raise ValueError("stage-1 unit still requires sanitation")
    return a


# ---------------------------------------------------------------- prompts
def synthesis_prompt(qa: B.QA, analyses: List[str]):
    kw = {"depth_unit": B.depth_unit(qa.basin)}
    if qa.type == "multi":
        return SYN.build_multiwell_synthesis_inference(qa.question, analyses, log_definitions("multi"), well_names=qa.units, **kw)
    return SYN.build_crossform_synthesis_inference(qa.question, analyses, log_definitions("cross"), formation_names=qa.units, **kw)


# ---------------------------------------------------------------- generation
def _clean_answer_v2(raw, finish, min_chars):
    if finish != "stop":
        raise ValueError(f"non-stop completion: {finish}")
    a = SYN.parse_synth_answer(raw or "")
    if not a or len(a) < min_chars or "##" not in a:
        raise ValueError("empty, thin or unstructured final answer")
    if SAN.looks_like_unclosed_cot(a) or TAGS.search(a):
        raise ValueError("reasoning/control-token contamination")
    return a


def _client(endpoint, api_key):
    from . import trace
    trace.install()                                              # a traced run: the synthesis calls are recorded too
    from openai import OpenAI
    return OpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"), base_url=endpoint, timeout=14400, max_retries=0)


def _one(task):
    qa, rec, cfg, endpoint, args, out_path = task
    if os.path.exists(out_path):
        return "exists"
    kind, model = cfg["kind"], cfg["served_model_name"]
    if kind != "grpo":
        raise ValueError(f"unknown mc_stage2 kind {kind!r} (expected 'grpo' or 'inline')")
    field = "well_analyses" if qa.type == "multi" else "formation_analyses"
    an = rec.get(field) or {}
    try:
        analyses = [gate_unit_strict(an[u]) for u in qa.units]
    except Exception as e:                                           # GateError / ValueError / missing unit
        return f"stage1_reject: {e}"
    system, user = synthesis_prompt(qa, analyses)
    cli = _client(endpoint, args.get("api_key"))
    extra = {"chat_template_kwargs": {"reasoning_effort": args.get("reasoning_effort") or "high"}}
    last = None
    for attempt in range(3):
        try:
            r = cli.chat.completions.create(model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                                            extra_body=dict(extra))
            ch = r.choices[0]
            fin = getattr(ch, "finish_reason", None) or "unknown"
            ans = _clean_answer_v2(ch.message.content, fin, int(cfg.get("min_chars", 500)))
            res = {"basin": qa.basin, "type": qa.type, "category": qa.category, "qa_id": qa.qa_id, "question": qa.question,
                   "units": qa.units, "answer": ans, "model": model, "stage2": kind, "attempts": attempt + 1,
                   "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
            tmp = out_path + f".{os.getpid()}.tmp"
            json.dump(res, open(tmp, "w"), indent=1)
            os.replace(tmp, out_path)
            return "ok"
        except Exception as e:
            last = repr(e)[:200]
            time.sleep(5)
    return f"fail: {last}"


def out_file(run_dir, qa: B.QA):
    h = hashlib.sha1(qa.key.encode()).hexdigest()[:16]
    return os.path.join(run_dir, "stage2", f"{qa.basin}_{qa.type}_{qa.category}_{h}.json")


def run_stage2(prof: dict, qas: List[B.QA], endpoints: List[str], run_dir: str, args: dict):
    """Returns the list of questions whose stage-1 units failed the gates (caller may regenerate them)."""
    cfg = dict(prof["mc_stage2"])
    cfg["served_model_name"] = cfg.get("served_model_name") or args.get("served_model_name")
    os.makedirs(os.path.join(run_dir, "stage2"), exist_ok=True)
    recs = driver_records(run_dir)
    mc = [q for q in qas if q.type in ("multi", "cross") and q.key in recs]
    tasks = [(q, recs[q.key], cfg, endpoints[i % len(endpoints)], args, out_file(run_dir, q)) for i, q in enumerate(mc)]
    conc = max(1, len(endpoints) * int(args.get("stage2_concurrency_per_endpoint", 8)))
    with ThreadPoolExecutor(conc) as ex:
        res = list(ex.map(_one, tasks))
    rejects = [t[0] for t, r in zip(tasks, res) if r.startswith("stage1_reject")]
    fails = [(t[0].qa_id, r) for t, r in zip(tasks, res) if r.startswith("fail")]
    log(f"stage-2 {cfg['kind']}: ok {sum(r in ('ok', 'exists') for r in res)}/{len(tasks)} | stage-1 rejected {len(rejects)} | failed {len(fails)}")
    return rejects


def purge_driver_records(run_dir: str, keys):
    """Remove questions from the driver output files so the next driver round regenerates them."""
    keys = set(keys)
    import glob as _g
    for f in _g.glob(os.path.join(run_dir, "raw", "*", "qa_pairs_*", "*.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        before = len(d.get("qa_pairs", []))
        d["qa_pairs"] = [r for r in d.get("qa_pairs", []) if B.norm(r.get("question", "")) not in keys]
        if len(d["qa_pairs"]) != before:
            tmp = f + ".tmp"
            json.dump(d, open(tmp, "w"), indent=1)
            os.replace(tmp, f)
