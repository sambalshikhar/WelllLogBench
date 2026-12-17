#!/usr/bin/env python3
"""Multi-worker queue test with mock servers (no GPUs): `queue build` -> two `worker` processes that each start their own
"model servers" and drain the queue together -> `run --mode eval` (mock judges) -> every question answered once, every
public60 question scored, no private40 question judged.

Servers are started through a fake `vllm` executable put first on PATH (it checks that every JSON option parses, then starts
the mock server on --port):
  full-context     : worker --serve-cmd "<template with {port} and a JSON argument>"   (brace-safe template rendering)
  welllog-llm-grpo : worker --vllm-config configs/vllm/k2-horizon-3.7b-grpo.yaml --model mock   (config-built serve command,
                     vLLM version guard, gpus-per-replica from tensor_parallel_size)

    python tests/test_fleet_mock.py [profile ...]
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from welllogbench import benchmark as B  # noqa: E402

PY = sys.executable
FAKE_VLLM = '''#!{py}
import json, os, sys
a = sys.argv[1:]
if "--version" in a:
    print("0.1.dev19253+g5f76ae224")
    sys.exit(0)
for flag in ("--hf-overrides", "--override-generation-config", "--compilation-config"):
    if flag in a:
        json.loads(a[a.index(flag) + 1])
port = a[a.index("--port") + 1]
with open(os.path.join({tmp!r}, "vllm_argv_" + port + ".json"), "w") as f:
    json.dump(a, f)
os.execv({py!r}, [{py!r}, {mock!r}, "--port", port, "--log", os.path.join({tmp!r}, "serve_" + port + ".jsonl")])
'''


def main(profiles):
    tmp = tempfile.mkdtemp(prefix="wlb_fleet_")
    bindir = os.path.join(tmp, "bin")
    os.makedirs(bindir)
    fake = os.path.join(bindir, "vllm")
    open(fake, "w").write(FAKE_VLLM.format(py=PY, tmp=tmp, mock=os.path.join(ROOT, "tests", "mock_openai_server.py")))
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
    env = dict(os.environ, OPENAI_API_KEY="mock", no_proxy="*", NO_PROXY="*", PATH=bindir + os.pathsep + os.environ.get("PATH", ""))
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        env.pop(k, None)
    judge = subprocess.Popen([PY, "tests/mock_openai_server.py", "--port", "8096", "--log", os.path.join(tmp, "judge.jsonl")], cwd=ROOT, env=env)
    time.sleep(1.5)
    bad = []
    try:
        for i, p in enumerate(profiles):
            rd = os.path.join(tmp, p)
            build = [PY, "-m", "welllogbench", "queue", "build", "--profile", p, "--run-dir", rd, "--basins", "costa", "danish",
                     "--categories", "porosity", "hydrocarbon", "--limit", "1"]
            if p != "welllog-llm-grpo":
                build += ["--served-model-name", "mock-model"]
            subprocess.run(build, cwd=ROOT, env=env, check=True, capture_output=True)
            if p == "welllog-llm-grpo":
                server = ["--vllm-config", "configs/vllm/k2-horizon-3.7b-grpo.yaml", "--model", "mock"]
            else:
                server = ["--serve-cmd", "vllm serve mock --served-model-name mock-model --port {port} --tensor-parallel-size {tp} "
                                         "--hf-overrides '{\"base_model_tp_plan\": {\"layers.*.mlp.up_proj\": \"colwise\"}}'"]
            ws = [subprocess.Popen([PY, "-m", "welllogbench", "worker", "--run-dir", rd, *server, "--replicas", "2",
                                    "--visible-devices-env", "", "--base-port", str(8200 + 20 * i + 4 * w),
                                    "--slots-per-server", "2", "--server-timeout", "60"], cwd=ROOT, env=env,
                                   stdout=open(os.path.join(tmp, f"worker_{p}_{w}.log"), "w"), stderr=subprocess.STDOUT) for w in range(2)]
            rcs = [w.wait(timeout=3600) for w in ws]
            st = json.loads(subprocess.run([PY, "-m", "welllogbench", "queue", "status", "--run-dir", rd], cwd=ROOT, env=env,
                                           capture_output=True, text=True).stdout.strip().splitlines()[-1])
            subprocess.run([PY, "-m", "welllogbench", "run", "--run-dir", rd, "--mode", "eval", "--judge-mode", "sync", "--judge-base-url",
                            "http://127.0.0.1:8096/v1", "--numerical-endpoint", "http://127.0.0.1:8096/v1"], cwd=ROOT, env=env,
                           capture_output=True, text=True)
            res = json.load(open(os.path.join(rd, "results.json"))) if os.path.exists(os.path.join(rd, "results.json")) else {}
            ans = [json.loads(l) for l in open(os.path.join(rd, "answers.jsonl"))] if os.path.exists(os.path.join(rd, "answers.jsonl")) else []
            sp = B.splits()
            npub = sum(sp.get(B.norm(a["question"])) == "public60" for a in ans)
            nprv = sum(sp.get(B.norm(a["question"])) == "private40" for a in ans)
            judged = [json.loads(l) for l in open(os.path.join(rd, "judge_primary.jsonl"))] if os.path.exists(os.path.join(rd, "judge_primary.jsonl")) else []
            pub = res.get("public60", {})
            argv_files = [f for f in os.listdir(tmp) if f.startswith("vllm_argv_") and 8200 + 20 * i <= int(f[10:-5]) < 8220 + 20 * i]
            ok = (rcs == [0, 0] and st["done"] == st["cells"] and st["failed"] == 0 and all(a["status"] == "ok" for a in ans)
                  and pub.get("n") == pub.get("total") == npub > 0 and nprv > 0 and res.get("private40", {}).get("answered") == nprv
                  and not any(sp.get(B.norm(j["question"])) == "private40" for j in judged) and len(argv_files) == 4)
            print(f"{'PASS' if ok else 'FAIL'} {p}: workers rc {rcs} | queue {st} | public60 scored {pub.get('n')} / {npub} | "
                  f"private40 answered {nprv}, not judged | {len(argv_files)} servers started", flush=True)
            if not ok:
                bad.append(p)
    finally:
        judge.terminate()
    print(f"{len(profiles) - len(bad)}/{len(profiles)} profiles passed")
    if not bad:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        print("artifacts kept in", tmp)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main(sys.argv[1:] or ["full-context", "welllog-llm-grpo"])
