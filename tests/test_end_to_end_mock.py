#!/usr/bin/env python3
"""End-to-end test with a mock OpenAI-compatible server (no GPUs, no API keys): every profile runs inference ->
(stage-2) -> reference judge -> numerical judge -> scoring -> submission file on questions from both splits.

Checks per profile: every public60 question is answered and scored; no private40 question (no reference answer) is sent
to either judge or scored; the reference judge's requests carry the leaderboard's judge (Qwen4-35B-A3B) and its settings;
the submission file holds every answered question of both splits; `welllogbench scores` reproduces results.json.

    python tests/test_end_to_end_mock.py [profile ...]     # profiles: full-context dfs welllog-llm-grpo welllog-llm-grpo:no-notes-union
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from welllogbench import benchmark as B  # noqa: E402

PROFILES = ["full-context", "dfs", "welllog-llm-grpo", "welllog-llm-grpo:no-notes-union"]
REFERENCE_SYSTEM = open(os.path.join(ROOT, "welllogbench", "judge", "prompts", "reference_system.txt")).read()
JUDGE_REQUEST = {"temperature": 1.0, "top_p": 0.95, "presence_penalty": 0.0, "max_tokens": 114688, "top_k": 20, "min_p": 0.0,
                 "chat_template_kwargs": {"reasoning_effort": "high"}}
NU_POINTER = json.dumps({"derived_log_computation_notes": "see FORMATION PROCESSING NOTES above"})[1:-1]
SEL = ["--basins", "costa", "danish", "--categories", "porosity", "--limit", "2"]


def read(p):
    return [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []


def check(rd, served):
    """Returns a list of problems (empty = pass)."""
    bad = []
    ans = read(os.path.join(rd, "answers.jsonl"))
    split = {B.norm(a["question"]): B.splits().get(B.norm(a["question"])) for a in ans}
    pub = [a for a in ans if split[B.norm(a["question"])] == "public60"]
    prv = [a for a in ans if split[B.norm(a["question"])] == "private40"]
    if not pub or not prv:
        bad.append(f"selection must contain both splits (public {len(pub)}, private {len(prv)})")
    if any(a["status"] != "ok" for a in ans):
        bad.append(f"not all answered: {[a['status'] for a in ans]}")
    for jf in ("judge_primary.jsonl", "judge_numerical.jsonl"):
        judged = {B.norm(r["question"]) for r in read(os.path.join(rd, jf))}
        if any(split.get(k) == "private40" for k in judged):
            bad.append(f"{jf}: private40 question judged")
        if judged != {B.norm(a["question"]) for a in pub}:
            bad.append(f"{jf}: judged {len(judged)} != public {len(pub)}")
    res = json.load(open(os.path.join(rd, "results.json"))) if os.path.exists(os.path.join(rd, "results.json")) else {}
    p = res.get("public60", {})
    if not (p.get("n") == p.get("total") == len(pub) > 0 and 0 < p.get("Overall", -1) <= 100):
        bad.append(f"results.json public60 {p}")
    if res.get("private40", {}).get("answered") != len(prv) or "n" in res.get("private40", {}):
        bad.append(f"results.json private40 {res.get('private40')}")
    r = subprocess.run([sys.executable, "-m", "welllogbench", "submit-file", "--run-dir", rd, "--model-name", served], cwd=ROOT,
                       capture_output=True, text=True)
    sub = read(os.path.join(rd, "submission.jsonl"))
    if r.returncode or len(sub) != len(ans) or {s["split"] for s in sub} != {"public60", "private40"}:
        bad.append(f"submission: rc={r.returncode} {len(sub)} rows for {len(ans)} answers {r.stderr[-500:]}")
    elif any(set(s) != {"qa_id", "question", "answer", "type", "basin", "category", "split"} for s in sub):
        bad.append("submission: unexpected fields")
    before = json.dumps(res, sort_keys=True)
    r = subprocess.run([sys.executable, "-m", "welllogbench", "scores", "--run-dir", rd], cwd=ROOT, capture_output=True, text=True)
    if r.returncode or json.dumps(json.load(open(os.path.join(rd, "results.json"))), sort_keys=True) != before:
        bad.append("`welllogbench scores` does not reproduce results.json")
    return bad, p, len(pub), len(prv)


def main(profiles):
    tmp = tempfile.mkdtemp(prefix="wlb_e2e_")
    log = os.path.join(tmp, "requests.jsonl")
    srv = subprocess.Popen([sys.executable, os.path.join(ROOT, "tests", "mock_openai_server.py"), "--port", "8097", "--log", log])
    time.sleep(1.5)
    env = dict(os.environ, OPENAI_API_KEY="mock", no_proxy="*", NO_PROXY="*")
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        env.pop(k, None)
    failures = []
    try:
        for spec in profiles:
            p, _, opt = spec.partition(":")
            rd = os.path.join(tmp, spec.replace(":", "_"))
            cmd = [sys.executable, "-m", "welllogbench", "run", "--profile", p, "--run-dir", rd, "--mode", "both",
                   "--endpoint", "http://127.0.0.1:8097/v1", *SEL, "--judge-mode", "sync", "--judge-base-url", "http://127.0.0.1:8097/v1",
                   "--numerical-endpoint", "http://127.0.0.1:8097/v1", "--rounds", "2"]
            served = "k2think-horizon7b-grpo" if p == "welllog-llm-grpo" else "mock-model"
            if p != "welllog-llm-grpo":
                cmd += ["--served-model-name", served]
            if opt == "no-notes-union":
                cmd.append("--no-notes-union")
            n0 = len(read(log))
            r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
            bad, pm, npub, nprv = check(rd, served) if r.returncode == 0 else (["rc != 0"], {}, 0, 0)
            judge_calls = [q for q in read(log)[n0:] if q["messages"][0].get("content") == REFERENCE_SYSTEM]
            if not judge_calls or any(q["model"] != "Qwen/Qwen4-35B-A3B" or
                                      {k: q["extra"].get(k) for k in JUDGE_REQUEST} != JUDGE_REQUEST for q in judge_calls):
                bad.append(f"reference judge requests: {[(q['model'], q['extra']) for q in judge_calls[:1]]}")
            if p == "welllog-llm-grpo":                  # notes union on by default, off with --no-notes-union
                nu = sum(NU_POINTER in "\n".join(str(m.get("content")) for m in q["messages"]) for q in read(log)[n0:])
                if (nu == 0) != (opt == "no-notes-union"):
                    bad.append(f"{nu} prompts in notes-union layout")
            print(f"{'PASS' if not bad else 'FAIL'} {spec}: rc={r.returncode} public60 scored {pm.get('n')} / {npub} "
                  f"Overall={pm.get('Overall')} | private40 answered {nprv}, not judged" + ("" if not bad else f" | {bad}"), flush=True)
            if bad:
                failures.append(spec)
                print(r.stdout[-3000:], r.stderr[-3000:])
    finally:
        srv.terminate()
    print(f"{len(profiles) - len(failures)}/{len(profiles)} profiles passed")
    if not failures:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print("artifacts kept in", tmp)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main(sys.argv[1:] or PROFILES)
