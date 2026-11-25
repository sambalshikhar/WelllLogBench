#!/usr/bin/env python3
"""Golden-prompt regression test for the prompt engines.

Runs the prompt drivers for a fixed set of (profile x question type) scenarios against the deterministic mock server and
compares the SHA-256 of every request (messages + request options) with tests/golden_prompts.json. The hashes of the
full-context, dfs and welllog-llm-grpo (*_no-notes-union for multi/cross) scenarios were recorded from the engines after
they were verified byte-identical to the code that produced the paper's results; any prompt change fails the test.
The two welllog-llm-grpo multi/cross scenarios with NOTES_UNION=1 (the profile default) were recorded from this code; for
them the test also checks the notes-union layout (one notes header per unit, pointers instead of repeated note lists).

    python tests/test_prompt_golden.py                    # check every scenario
    python tests/test_prompt_golden.py NAME ...           # check some scenarios
    python tests/test_prompt_golden.py --record-missing   # record scenarios absent from the golden file (never overwrites)
"""
import collections
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from welllogbench import benchmark as B  # noqa: E402
from welllogbench.infer import DRIVER, TIKTOKEN_DIR, engine_dir  # noqa: E402

GOLDEN = os.path.join(ROOT, "tests", "golden_prompts.json")
TD3 = {"TD3_GS480_ALIGN": "1"}
MC = {"PARQUET_ALIGNED_STAGE1": "1", "TD3_GS480_ALIGN": "1", "MC_MENU_UNION": "1", "MC_SELPROMPT": "singles",
      "REQUIRE_FINISH_STOP": "1", "SKIP_INLINE_S2": "1", "EMPTY_RESPONSE_RETRIES": "2"}
GRPO = "k2think-horizon7b-grpo"
MC_FLAGS = ["--truncate_features", "--finetuned-model"]
# name, engine, basin, type, category, n questions, served name, driver flags, env, reserved, max_model_len
SCENARIOS = [
    ("full-context_single", "baseline", "costa", "single", "hydrocarbon", 2, "model-x", [], {}, 8192, 262144),
    ("full-context_multi", "baseline", "costa", "multi", "porosity", 1, "model-x", [], {}, 8192, 262144),
    ("full-context_cross", "baseline", "danish", "cross", "lithology", 1, "model-x", [], {}, 8192, 262144),
    ("dfs_single", "baseline", "geolink", "single", "saturation", 1, "model-x", ["--truncate_features"], {}, 8192, 262144),
    ("dfs_multi", "baseline", "costa", "multi", "hydrocarbon", 1, "model-x", ["--truncate_features", "--no-finetuned-model"], {}, 8192, 262144),
    ("welllog-llm-grpo_single", "posttrained_grpo", "costa", "single", "permeability", 2, GRPO, ["--truncate_features"],
     dict(TD3, NOTES_UNION="1"), 32768, 262144),
    ("welllog-llm-grpo_multi_stage1_no-notes-union", "posttrained_grpo", "costa", "multi", "saturation", 1, GRPO, MC_FLAGS,
     dict(MC, MC_AUDIT_ROOT="AUDIT"), 32768, 262144),
    ("welllog-llm-grpo_cross_stage1_no-notes-union", "posttrained_grpo", "danish", "cross", "permeability", 1, GRPO, MC_FLAGS,
     dict(MC, MC_AUDIT_ROOT="AUDIT"), 32768, 262144),
    ("welllog-llm-grpo_multi_stage1", "posttrained_grpo", "costa", "multi", "saturation", 1, GRPO, MC_FLAGS,
     dict(MC, NOTES_UNION="1", MC_AUDIT_ROOT="AUDIT"), 32768, 262144),
    ("welllog-llm-grpo_cross_stage1", "posttrained_grpo", "danish", "cross", "permeability", 1, GRPO, MC_FLAGS,
     dict(MC, NOTES_UNION="1", MC_AUDIT_ROOT="AUDIT"), 32768, 262144),
]
NU_HEADER = "FORMATION PROCESSING NOTES ("
NU_POINTER = '"derived_log_computation_notes": "see FORMATION PROCESSING NOTES above"'


def mini_eval(tmp, name, basin, typ, cat, n):
    src = os.path.join(B.eval_dir(basin), B.TYPE_DIR[typ])
    f = next(x for x in sorted(os.listdir(src)) if cat in x)
    out = os.path.join(tmp, f"eval_{name}")
    os.makedirs(os.path.join(out, B.TYPE_DIR[typ]), exist_ok=True)
    json.dump(json.load(open(os.path.join(src, f)))[:n], open(os.path.join(out, B.TYPE_DIR[typ], f), "w"), indent=1)
    return out


def run(tmp, port, sc):
    """Run one scenario; returns (sorted request hashes, logged requests)."""
    name, eng, basin, typ, cat, n, model, flags, env, reserved, mml = sc
    log = os.path.join(tmp, f"{name}.jsonl")
    srv = subprocess.Popen([sys.executable, os.path.join(ROOT, "tests", "mock_openai_server.py"), "--port", str(port), "--log", log])
    time.sleep(1.5)
    e = dict(os.environ, OPENAI_API_KEY="mock", OPENAI_API_ENDPOINT=f"http://127.0.0.1:{port}/v1", OPENAI_MODEL=model, OPENAI_AUDIT_MODEL=model,
             OPENAI_REVISION_MODEL=model, BASIN=basin, EVAL_CATEGORY=cat, MAX_MODEL_LEN=str(mml), RESERVED_GENERATION_TOKENS=str(reserved),
             PROMPT_TOKEN_SAFETY_MARGIN="2048", TIKTOKEN_CACHE_DIR=TIKTOKEN_DIR, PYTHONHASHSEED="0", PYTHONUNBUFFERED="1",
             OPENAI_API_DELAY_SECONDS_SHORT="0", OPENAI_API_DELAY_SECONDS_MAIN="0", OPENAI_API_DELAY_SECONDS_RETRY="0", no_proxy="*", NO_PROXY="*",
             TD3_ASSETS_JSON=os.path.join(B.ASSETS, "td3_gs480_prompt_assets.json"))
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NOTES_UNION"):
        e.pop(k, None)
    e.update({k: (os.path.join(tmp, f"audit_{name}") if v == "AUDIT" else v) for k, v in env.items()})
    cwd = os.path.join(tmp, f"cwd_{name}")
    os.makedirs(cwd, exist_ok=True)
    cmd = [sys.executable, "-u", os.path.join(engine_dir(eng), DRIVER[typ]), "--save-dir", os.path.join(tmp, f"save_{name}"), "--basin", basin,
           "--prompt-stats-dir", B.context_dir(basin), "--eval-dir", mini_eval(tmp, name, basin, typ, cat, n), "--max-model-len", str(mml),
           "--reserved-generation-tokens", str(reserved), *flags, "--categories", cat, "--num-shards", "1", "--shard-index", "0"]
    r = subprocess.run(cmd, cwd=cwd, env=e, capture_output=True, text=True, timeout=1800)
    open(os.path.join(tmp, f"{name}.driver.log"), "w").write(r.stdout + r.stderr)
    srv.terminate()
    srv.wait()
    reqs = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
    return sorted(hashlib.sha256(json.dumps([q["messages"], q["extra"]], sort_keys=True).encode()).hexdigest() for q in reqs), reqs


def check_notes_union(reqs):
    """Every stage-1 data prompt states the unit's notes once under one header; intervals carry the pointer, not the list."""
    problems, n = [], 0
    for i, q in enumerate(reqs):
        text = "\n".join(str(m.get("content", "")) for m in q["messages"])
        if "derived_log_computation_notes" not in text:
            continue                                     # feature-selection (schema) prompts carry no interval data
        n += 1
        if text.count(NU_HEADER) != 1:
            problems.append(f"request {i}: {text.count(NU_HEADER)} notes headers (want 1)")
        if NU_POINTER not in text:
            problems.append(f"request {i}: no interval pointer")
        if '"derived_log_computation_notes": [' in text:
            problems.append(f"request {i}: an interval still carries its own note list")
    if not n:
        problems.append("no stage-1 data prompt found")
    return n, problems


def main():
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    record = "--record-missing" in sys.argv
    want = json.load(open(GOLDEN)) if os.path.exists(GOLDEN) else {}
    scen = [s for s in SCENARIOS if not argv or s[0] in argv]
    if record:
        scen = [s for s in scen if s[0] not in want]
    tmp = tempfile.mkdtemp(prefix="wlb_golden_")
    with ThreadPoolExecutor(4) as ex:
        res = dict(zip([s[0] for s in scen], ex.map(lambda x: run(tmp, 8150 + x[0], x[1]), enumerate(scen))))
    bad = []
    for sc in scen:
        name = sc[0]
        hashes, reqs = res[name]
        extra = ""
        if sc[8].get("NOTES_UNION") and sc[3] != "single":
            n, probs = check_notes_union(reqs)
            extra = f"; notes-union layout checked on {n} stage-1 prompt(s)" + (": " + "; ".join(probs) if probs else "")
            if probs:
                bad.append(name)
        if record:
            want[name] = hashes
            print("RECORDED", name, f"{len(hashes)} requests{extra}")
            continue
        ok = name in want and collections.Counter(want[name]) == collections.Counter(hashes) and name not in bad
        if not ok and name not in bad:
            bad.append(name)
        print(("PASS" if ok else "FAIL"), name, f"{len(hashes)} requests" + ("" if name in want else " (no golden record)") + extra)
    if record and not bad:
        json.dump(want, open(GOLDEN, "w"), indent=1)
    print(f"{len(scen) - len(bad)}/{len(scen)} scenarios passed")
    if not bad:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print("artifacts kept in", tmp)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
