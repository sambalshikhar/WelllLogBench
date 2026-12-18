"""LLM judges.

Prompts are the text files in judge/prompts/ (system prompt + user-message template per judge; see judge/prompts/README.md).

1. Reference judge (Qwen4-35B-A3B, open weights, served on your own OpenAI-compatible server): the benchmark's
   17-criterion rubric (reference_system.txt), user message reference_user.txt (question / ground truth / answer).
   REFERENCE_JUDGES holds the request settings of the leaderboard's judging (December 2026): the model card's
   thinking-mode sampling, reasoning effort "high" and a 114,688-token reply budget. A reply that is not a complete
   judgment is asked again (five asks, then up to three more passes over what is left); the first complete judgment is kept. Any other --judge-model is
   sent with the provider's defaults. GPT-5, the reference judge of the paper, was retired by OpenAI on 11 December 2026.
   Modes: `sync` (concurrent chat-completions calls) or `batch` (OpenAI Batch API, OpenAI models only: submit, then
   collect).
2. Numerical judge (Qwen3-Next-80B-A3B-Instruct on any OpenAI-compatible server, default served name `qwen3next-judge`):
   - single-formation: GT + reference context (the answer's selected feature keys, else the full context), prompt
     numerical_single_{system,user}.txt, max_tokens 3072, thinking off, server-default temperature, context budget 120k;
   - multi/cross: context-only, scored per unit (well / formation) with numerical_crossmulti_{system,user}.txt,
     temperature 0, max_tokens 1600, context capped at 9000 chars and answer at 12000; per-question score = mean over units.
Both judges read the cleaned answer (answers.clean), whatever the rows hold: see `judgeable`.
Only questions with a reference answer are judged: private40 questions (references held out) are never sent to either
judge; they are scored by the leaderboard on welllogbench.com (`welllogbench submit-file`).
All results are appended to JSONL files in the run directory, so every step is resumable.
"""
import glob
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from . import benchmark as B
from .answers import clean
from .infer import log

from .judge import core as J

_lock = threading.Lock()

# The leaderboard's reference judge since December 2026, served by configs/vllm/nvidia/qwen4-reference-judge.yaml.
REFERENCE_JUDGE = "Qwen/Qwen4-35B-A3B"
# Request settings per reference-judge model; a model not listed here is sent with the provider's defaults.
REFERENCE_JUDGES = {
    REFERENCE_JUDGE: {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0, "max_tokens": 114688,
                      "extra_body": {"top_k": 20, "min_p": 0.0, "chat_template_kwargs": {"reasoning_effort": "high"}}},
}
SERVE_HINT = ("start it with `welllogbench serve --vllm-config nvidia/qwen4-reference-judge` and pass "
              "--judge-base-url http://<host>:8002/v1")


def _append(path, row):
    with _lock, open(path, "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _done(path, key="question"):
    if not os.path.exists(path):
        return {}
    out = {}
    for l in open(path):
        if l.strip():
            r = json.loads(l)
            out[B.norm(r[key])] = r
    return out


def judgeable(rows):
    """Answered rows of questions that are scored locally (reference present, not private40), with the cleaned answer.
    Every judge takes its rows from here, so no answer reaches a judge uncleaned, also when the rows were not written by
    `answers.collect` (a submission file, a sheet). Cleaning a clean answer changes nothing."""
    bench = B.load()
    out, held, changed, flagged = [], 0, 0, 0
    for r in rows:
        if r["status"] != "ok":
            continue
        qa = bench.get(B.norm(r["question"]))
        if qa is None or not qa.scorable:
            held += 1
            continue
        answer = clean(r["answer"])
        if answer is None:
            flagged += 1
            continue
        changed += answer != r["answer"].strip()
        out.append({**r, "answer": answer})
    if changed:
        log(f"{changed} answer(s) held reasoning or prompt-layout text (A: / REASONING: / DIFFICULTY:), removed before judging")
    if flagged:
        log(f"{flagged} answer(s) empty, too short or unfinished reasoning after cleaning: not judged, they count as missing")
    if held:
        log(f"{held} answered question(s) without a reference (private40) not judged: the leaderboard scores them "
            "(welllogbench submit-file)")
    return out


def user_message(question, gt, answer):
    return J.render(J.REFERENCE_USER_TEMPLATE, question=question, ground_truth=gt, llm_response=answer)


def parse_primary(content):
    p = J.extract_json_from_text(content or "", J.PRIMARY_SCORE_KEYS + J.PRIMARY_REASONING_KEYS)
    if not p:
        try:
            j = json.loads(content[content.index("{"):content.rindex("}") + 1])
            p = {k: float(j[k]) for k in J.PRIMARY_SCORE_KEYS}
            p.update({k: str(j.get(k, "")) for k in J.PRIMARY_REASONING_KEYS})
        except Exception:
            return None
    try:
        if not J.validate_scores({k: p.get(k) for k in J.PRIMARY_SCORE_KEYS}, J.PRIMARY_SCORE_KEYS):
            return None
    except Exception:
        return None
    return p


# ------------------------------------------------------------------ reference judge
def _openai(api_key=None, base_url=None):
    from openai import OpenAI
    key = api_key or os.environ.get("OPENAI_API_KEY") or ("EMPTY" if base_url else None)
    if not key:
        raise SystemExit("the reference judge needs OPENAI_API_KEY (or --judge-base-url for another OpenAI-compatible endpoint; "
                         "--judge-mode skip to skip it)")
    kw = {"api_key": key, "timeout": 3600}                 # a judgment can take up to 114,688 reply tokens
    if base_url:
        kw["base_url"] = base_url
    return OpenAI(**kw)


def primary_sync(rows, run_dir, model=REFERENCE_JUDGE, concurrency=16, api_key=None, base_url=None, attempts=5, passes=4):
    """`attempts` asks per answer, then further passes over the answers still without a complete judgment, as in the
    leaderboard's judging. A pass in which every call failed ends the run: the server is gone."""
    out = os.path.join(run_dir, "judge_primary.jsonl")
    done = {k: v for k, v in _done(out).items() if v.get("scores")}      # a failed judgement is retried on the next run
    todo = [r for r in judgeable(rows) if B.norm(r["question"]) not in done]
    if not todo:
        log(f"reference judge: nothing to judge ({len(done)} already judged)")
        return
    if model in REFERENCE_JUDGES and not base_url:
        raise SystemExit(f"the reference judge {model} runs on your own server: {SERVE_HINT} (or --judge-mode skip)")
    settings = REFERENCE_JUDGES.get(model, {})
    bench = B.load()
    cli = _openai(api_key, base_url)

    def one(r):
        gt, error, replied = bench[B.norm(r["question"])].ground_truth, "", False
        for a in range(attempts):
            try:
                resp = cli.chat.completions.create(model=model, messages=[{"role": "system", "content": J.REFERENCE_SYSTEM_PROMPT},
                                                                          {"role": "user", "content": user_message(r["question"], gt, r["answer"])}],
                                                   **settings)
                replied = True
                p = parse_primary(resp.choices[0].message.content)
                if p:
                    _append(out, {"question": r["question"], "scores": p, "judge_model": model})
                    return None
                error = f"reply is not a complete judgment (finish_reason {resp.choices[0].finish_reason})"
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:300]
                time.sleep(5 * (a + 1))
        return r, error, replied

    log(f"reference judge (sync, {model}): {len(todo)} to judge, {len(done)} already judged")
    left, failed = todo, []
    for n in range(1, passes + 1):
        with ThreadPoolExecutor(concurrency) as ex:
            failed = [f for f in ex.map(one, left) if f]
        log(f"reference judge: pass {n}: {len(left) - len(failed)}/{len(left)} judged")
        if not failed or (len(failed) == len(left) and not any(replied for _, _, replied in failed)):
            break
        left = [r for r, _, _ in failed]
    for r, error, _ in failed:
        _append(out, {"question": r["question"], "scores": None, "error": error, "judge_model": model})
    if failed:
        log(f"reference judge: {len(failed)} answer(s) without a judgment (last error: {failed[0][1]}); run the same command "
            "again to retry them")
    log(f"reference judge: {len(todo) - len(failed)}/{len(todo)} judged")


def primary_batch_submit(rows, run_dir, model=REFERENCE_JUDGE, api_key=None, chunk=100):
    if model in REFERENCE_JUDGES:
        raise SystemExit(f"--judge-mode batch sends the requests to the OpenAI Batch API; {model} runs on your own server: "
                         f"use --judge-mode sync ({SERVE_HINT})")
    state = os.path.join(run_dir, "judge_primary_batch.json")
    if os.path.exists(state):
        log(f"batch already submitted ({state}); use --judge-mode batch-collect")
        return
    bench = B.load()
    todo = [r for r in judgeable(rows) if B.norm(r["question"]) not in _done(os.path.join(run_dir, "judge_primary.jsonl"))]
    reqs, ids = [], {}
    for i, r in enumerate(todo):
        cid = f"wlb-{i:05d}"
        ids[cid] = r["question"]
        reqs.append(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions", "body": {
            "model": model, "messages": [{"role": "system", "content": J.REFERENCE_SYSTEM_PROMPT},
                                         {"role": "user", "content": user_message(r["question"], bench[B.norm(r["question"])].ground_truth, r["answer"])}]}}))
    if not reqs:
        log("reference judge (batch): nothing to judge")
        return
    cli = _openai(api_key)
    bdir = os.path.join(run_dir, "batch")
    os.makedirs(bdir, exist_ok=True)
    batches = []
    for c in range(0, len(reqs), chunk):
        f = os.path.join(bdir, f"chunk_{c // chunk:03d}.jsonl")
        open(f, "w").write("\n".join(reqs[c:c + chunk]) + "\n")
        up = cli.files.create(file=open(f, "rb"), purpose="batch")
        batches.append(cli.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions", completion_window="24h").id)
    json.dump({"model": model, "batches": batches, "ids": ids, "submitted": time.strftime("%F %T")}, open(state, "w"), indent=1)
    log(f"reference judge (batch): submitted {len(reqs)} requests in {len(batches)} batches")


def primary_batch_collect(run_dir, api_key=None):
    state = json.load(open(os.path.join(run_dir, "judge_primary_batch.json")))
    cli = _openai(api_key)
    st = [cli.batches.retrieve(b) for b in state["batches"]]
    pending = [b for b in st if b.status not in ("completed", "failed", "expired", "cancelled")]
    if pending:
        log(f"batch: {len(pending)}/{len(st)} batches still running "
            f"({sum(b.request_counts.completed or 0 for b in st)}/{sum(b.request_counts.total or 0 for b in st)} requests done)")
        return False
    out = os.path.join(run_dir, "judge_primary.jsonl")
    got = set()
    for b in st:
        if not b.output_file_id:
            continue
        for line in cli.files.content(b.output_file_id).text.splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            try:
                content = o["response"]["body"]["choices"][0]["message"]["content"]
            except Exception:
                content = ""
            q = state["ids"][o["custom_id"]]
            p = parse_primary(content)
            _append(out, {"question": q, "scores": p, "judge_model": state["model"], **({} if p else {"error": "unparseable"})})
            got.add(o["custom_id"])
    for cid, q in state["ids"].items():
        if cid not in got:
            _append(out, {"question": q, "scores": None, "error": "no batch result", "judge_model": state["model"]})
    log(f"batch collected: {len(got)}/{len(state['ids'])} results")
    return True


# ------------------------------------------------------------------ numerical judge
def _num_client(base_url, api_key):
    from openai import OpenAI
    return OpenAI(api_key=api_key or "EMPTY", base_url=base_url, timeout=3600)


def _cm_context(basin, cat, well, formation):
    """Per-unit context statistics (port of crossmulti_numerical.load_ctx; same fields and 9000-char cap)."""
    bd = B.context_dir(basin)
    groups = []
    p = os.path.join(bd, "cross_formation", cat, well, f"{formation}.json")
    if os.path.exists(p):
        try:
            raw = json.load(open(p))
            groups = raw if isinstance(raw, list) else [raw]
        except Exception:
            groups = []
    if not groups:
        for gf in sorted(glob.glob(os.path.join(bd, "single_formation", cat, well, formation, "*.json"))):
            try:
                raw = json.load(open(gf))
                groups += (raw if isinstance(raw, list) else [raw])
            except Exception:
                pass
    if not groups:
        return None
    out = []
    for g in groups:
        ar = g.get("analysis_results", g) if isinstance(g, dict) else {}
        fi = g.get("formation_info", {})
        lgi = ar.get("lithology_group_info", {})
        keep = {k: {m: s[m] for m in ("minimum", "maximum", "arithmetic_mean", "median") if m in s}
                for k, s in (ar.get("statistics", {}) or {}).items() if isinstance(s, dict)}
        out.append({"formation": fi.get("name", formation), "lithology_group": ar.get("lithology group") or ar.get("lithology_group"),
                    "depth_top": lgi.get("start_depth", fi.get("min_depth")), "depth_base": lgi.get("end_depth", fi.get("max_depth")),
                    "thickness": lgi.get("thickness", fi.get("thickness")), "lithology_distribution": ar.get("lithology_distribution"),
                    "statistics": keep})
    return json.dumps(out, separators=(",", ":"))[:9000]


def _cm_parse(t):
    m = re.search(r"\{.*\}", str(t), re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    ms = re.search(r'"?Numerical Accuracy"?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)', str(t))
    if ms:
        mr = re.search(r'Reasoning"?\s*[:=]\s*"?(.+)', str(t), re.S)
        return {"Numerical Accuracy": float(ms.group(1)), "Numerical Accuracy Reasoning": (mr.group(1)[:300] if mr else "")}
    return None


def numerical(rows, run_dir, base_url, model="qwen3next-judge", api_key=None, concurrency=8, single_temperature=None):
    out = os.path.join(run_dir, "judge_numerical.jsonl")
    done = {k: v for k, v in _done(out).items()                            # a failed judgement is retried on the next run
            if isinstance(v.get("Numerical Accuracy"), (int, float))}
    bench = B.load()
    cli = _num_client(base_url, api_key)
    todo = [r for r in judgeable(rows) if B.norm(r["question"]) not in done]

    def single(r):
        qa = bench[B.norm(r["question"])]
        try:
            _, ctx = J.build_truncated_context(prompt_stats_dir=B.context_dir(qa.basin), qa_type_dir="single_formation", category=qa.category,
                                               well_name=r["well_name"], formation_name=r["formation_name"], selected_keys=r.get("selected_keys") or {})
        except Exception:
            ctx = ""
        # 120,000 tokens is the context budget of the published runs, counted with tiktoken; the judge's own tokenizer can
        # count more, so a prompt near the budget may overflow its 131,072-token window. Only then is the context trimmed
        # further: a prompt that fits is sent as it always was.
        for budget in (120000, 100000, 80000):
            for _ in range(3 if budget == 120000 else 1):
                try:
                    if single_temperature is not None:
                        os.environ["WELLLOGBENCH_NUMERICAL_TEMPERATURE"] = str(single_temperature)
                    scores, reasoning, raw, is_err, _ref = J.evaluate_numerical_accuracy(
                        cli, model, qa.question, qa.ground_truth, ctx, r["answer"], budget)
                    if scores and scores.get("Numerical Accuracy") is not None:
                        return float(scores["Numerical Accuracy"]), str(reasoning.get("Numerical Accuracy Reasoning", ""))[:500]
                    if "maximum context length" not in str(raw) + str(reasoning):
                        continue
                except Exception as e:
                    if "maximum context length" not in str(e):
                        continue
                break                                   # too long for the judge: trim the context further
        return None, "numerical judge failed"

    def unit(task):
        qa, ans, label, cat, well, form = task
        ctx = _cm_context(qa.basin, cat, well, form)
        if ctx is None:
            return label, None, "no context"
        user = J.render(J.NUMERICAL_CROSSMULTI_USER_TEMPLATE, label=label, question=qa.question, context=ctx, answer=str(ans)[:12000])
        for _ in range(2):
            try:
                rr = cli.chat.completions.create(model=model, max_tokens=1600, temperature=0,
                                                 messages=[{"role": "system", "content": J.NUMERICAL_CROSSMULTI_SYSTEM_PROMPT}, {"role": "user", "content": user}])
                o = _cm_parse(rr.choices[0].message.content) or {}
                if o.get("Numerical Accuracy") is not None:
                    return label, float(o["Numerical Accuracy"]), str(o.get("Numerical Accuracy Reasoning", ""))[:200]
            except Exception:
                pass
        return label, None, "parsefail"

    def mc(r):
        qa = bench[B.norm(r["question"])]
        if qa.type == "cross":
            tasks = [(qa, r["answer"], f"{f} (well {qa.wells[0]})", qa.category, qa.wells[0], f) for f in qa.formations]
        else:
            tasks = [(qa, r["answer"], f"{qa.formations[0]} (well {w})", qa.category, w, qa.formations[0]) for w in qa.wells]
        res = [unit(t) for t in tasks]
        sc = [s for _, s, _ in res if s is not None]
        if not sc:
            return None, "no unit scored"
        detail = "; ".join(f"{u.split(' (')[0]}={s}" for u, s, _ in res if s is not None)[:250]
        return round(sum(sc) / len(sc), 3), f"per-unit numerical (mean of {len(sc)} unit(s)): {detail}"

    def one(r):
        s, why = (single if r["type"] == "single" else mc)(r)
        _append(out, {"question": r["question"], "Numerical Accuracy": s, "Numerical Accuracy Reasoning": why, "judge_model": model})

    log(f"numerical judge ({model} @ {base_url}): {len(todo)} to score, {len(done)} already scored")
    with ThreadPoolExecutor(concurrency) as ex:
        list(ex.map(one, todo))
