"""Multi-node inference: a work queue on a shared filesystem + workers that drain it.

    welllogbench queue build  --profile P --run-dir R [--served-model-name N] [selection flags] [--questions-per-cell 1]
    welllogbench worker       --run-dir R --vllm-config configs/vllm/<model>.yaml [--model PATH] [--replicas 4]
    welllogbench worker       --run-dir R --serve-cmd "<any server command with {port} {gpus} {tp} {replica}>"
    welllogbench queue status --run-dir R
    welllogbench queue requeue --run-dir R [--failed] [--stage1-rejects]

Scheduler-agnostic: start one `worker` per node however your cluster allocates nodes (Slurm array, PBS, Kubernetes, ssh); the
only requirement is that every node sees the run directory. Each worker starts its own model servers, waits until they answer,
then its slots claim cells (one driver invocation = one basin/type/category shard) until none are left, and exits ("drain").
Claims are atomic directory creations with a heartbeat; a claim whose heartbeat is older than --stale-minutes is reclaimed, so a
killed node's work is picked up by the others. Each cell runs at most --max-attempts times. Profiles with an external stage-2
(welllog-llm-grpo): once a question's stage-1 units exist, any worker runs its stage-2 under a per-question lock.
Exit codes: 0 drained, 41 no model server became ready on this node (safe to resubmit elsewhere).
"""
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from typing import List, Optional

from . import benchmark as B
from .infer import _has_output, _run_shard, check_tokenizer, driver_records, log, write_eval_subset
from .profiles import load_profile, stage_cfg


# ------------------------------------------------------------------ queue on a shared filesystem
class Queue:
    def __init__(self, run_dir):
        self.run = os.path.abspath(run_dir)
        self.q = os.path.join(self.run, "queue")
        for d in ("cells", "claims", "done", "s2locks", "s2done"):
            os.makedirs(os.path.join(self.q, d), exist_ok=True)

    def _p(self, *a):
        return os.path.join(self.q, *a)

    def meta(self):
        return json.load(open(self._p("meta.json")))

    def cells(self):
        return sorted(f[:-5] for f in os.listdir(self._p("cells")) if f.endswith(".json"))

    def cell(self, cid):
        return json.load(open(self._p("cells", f"{cid}.json")))

    def done(self):
        out = {}
        for f in os.listdir(self._p("done")):
            if f.endswith(".json"):
                try:
                    out[f[:-5]] = json.load(open(self._p("done", f)))
                except Exception:
                    pass
        return out

    def _attempts(self, cid):
        p = self._p("claims", cid, "attempts")
        return int(open(p).read()) if os.path.exists(p) else 0

    def claim(self, owner, stale_s, max_attempts) -> Optional[str]:
        done = self.done()
        for cid in self.cells():
            if cid in done:
                continue
            cdir = self._p("claims", cid)
            try:
                os.mkdir(cdir)                                   # atomic on POSIX filesystems (NFS included)
            except FileExistsError:
                hb = os.path.join(cdir, "heartbeat")
                try:
                    age = time.time() - os.path.getmtime(hb)
                except OSError:
                    continue
                if age < stale_s or self._attempts(cid) >= max_attempts:
                    continue
                # stale claim (worker died): take it over
                try:
                    os.rename(cdir, cdir + f".stale.{int(time.time())}.{os.getpid()}")
                    os.mkdir(cdir)
                except OSError:
                    continue
            n = self._attempts(cid) + 1
            if n > max_attempts:
                continue
            open(os.path.join(cdir, "attempts"), "w").write(str(n))
            json.dump({"owner": owner, "t": time.time()}, open(os.path.join(cdir, "owner.json"), "w"))
            open(os.path.join(cdir, "heartbeat"), "w").write("")
            return cid
        return None

    def heartbeat(self, cid):
        try:
            os.utime(self._p("claims", cid, "heartbeat"))
        except OSError:
            pass

    def finish(self, cid, rc, owner):
        tmp = self._p("done", f"{cid}.json.tmp{os.getpid()}")
        json.dump({"rc": rc, "owner": owner, "t": time.time()}, open(tmp, "w"))
        os.replace(tmp, self._p("done", f"{cid}.json"))

    def _fresh(self, cid, stale_s):
        try:
            return time.time() - os.path.getmtime(self._p("claims", cid, "heartbeat")) < stale_s
        except OSError:
            return False

    def in_flight(self, stale_s=1800):
        """Cells claimed by a live worker (fresh heartbeat). Dead claims of exhausted cells do not count."""
        done = self.done()
        return [c for c in self.cells() if c not in done and os.path.isdir(self._p("claims", c)) and self._fresh(c, stale_s)]

    def pending(self, stale_s=1800, max_attempts=3):
        """Cells a worker could still claim: unclaimed, or claimed by a dead worker with attempts left."""
        done = self.done()
        return [c for c in self.cells() if c not in done and (not os.path.isdir(self._p("claims", c))
                or (not self._fresh(c, stale_s) and self._attempts(c) < max_attempts))]

    def exhausted(self, stale_s=1800, max_attempts=3):
        done = self.done()
        return [c for c in self.cells() if c not in done and os.path.isdir(self._p("claims", c))
                and not self._fresh(c, stale_s) and self._attempts(c) >= max_attempts]

    def status(self):
        done = self.done()
        cells = self.cells()
        failed = [c for c, d in done.items() if d.get("rc") != 0]
        s2 = len(os.listdir(self._p("s2done")))
        return {"cells": len(cells), "done": len(done), "failed": len(failed), "running": len(self.in_flight()),
                "pending": len(self.pending()), "exhausted": len(self.exhausted()), "stage2_finished": s2}

    def requeue(self, cids):
        for cid in cids:
            for p in (self._p("done", f"{cid}.json"),):
                if os.path.exists(p):
                    os.remove(p)
            shutil.rmtree(self._p("claims", cid), ignore_errors=True)


def build(args):
    """Write the cells for the selected questions (one driver invocation each) and the run metadata."""
    run = os.path.abspath(args["run_dir"])
    os.makedirs(run, exist_ok=True)
    prof_src = load_profile(args["profile"], run)["_path"]
    shutil.copy2(prof_src, os.path.join(run, "profile.yaml"))
    prof = load_profile(os.path.join(run, "profile.yaml"), run)
    qas = select(args)
    write_eval_subset(qas, run)
    Q = Queue(run)
    if Q.cells():
        raise SystemExit(f"queue in {Q.q} already has cells; use a fresh --run-dir")
    per = max(1, int(args.get("questions_per_cell") or 1))
    groups = {}
    for q in qas:
        groups.setdefault((q.type, q.basin, q.category), []).append(q)
    n = 0
    for (typ, basin, cat), qs in sorted(groups.items()):
        shards = max(1, (len(qs) + per - 1) // per)
        for i in range(shards):
            cid = f"{typ}-{basin}-{cat}-{i:03d}of{shards:03d}"
            json.dump({"id": cid, "type": typ, "basin": basin, "category": cat, "num_shards": shards, "shard_index": i},
                      open(os.path.join(Q.q, "cells", f"{cid}.json"), "w"))
            n += 1
    keep = {k: args.get(k) for k in ("served_model_name", "max_model_len", "tokenizer", "reasoning_effort", "select_reasoning_effort", "hash_seed",
                                     "no_notes_union", "basins", "types", "categories", "split", "limit")}
    json.dump({"profile": os.path.join(run, "profile.yaml"), "args": keep, "questions": [q.key for q in qas], "created": time.strftime("%F %T")},
              open(os.path.join(Q.q, "meta.json"), "w"), indent=1)
    log(f"queue built: {n} cells for {len(qas)} questions in {Q.q}")


def select(args) -> List[B.QA]:
    qas = B.select(args.get("basins"), args.get("types"), args.get("categories"))
    if args.get("split"):
        sp = B.splits()
        qas = [q for q in qas if sp.get(q.key) == args["split"]]
    if args.get("limit"):
        seen, keep = {}, []
        for q in sorted(qas, key=lambda q: (q.basin, q.type, q.category, q.qa_id)):
            c = (q.basin, q.type, q.category)
            if seen.get(c, 0) < args["limit"]:
                keep.append(q)
                seen[c] = seen.get(c, 0) + 1
        qas = keep
    return qas


# ------------------------------------------------------------------ model servers on this node
def _ready(url, timeout=5):
    try:
        with urllib.request.urlopen(urllib.request.Request(url.rstrip("/") + "/models"), timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


_PLACEHOLDER = re.compile(r"\{(port|gpus|tp|replica)\}")


def render_serve_cmd(template: str, **values) -> str:
    """Fill {port} {gpus} {tp} {replica} in a --serve-cmd template. Only these four placeholders are replaced; every other
    brace is passed through unchanged, so JSON arguments (--hf-overrides '{"a": {"b": 1}}') need no escaping."""
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)


def server_command(a, replica: int, port: int, gpus: str):
    """(command, use_shell, env) for one server: from --vllm-config (argument vector) or the --serve-cmd template."""
    env = dict(os.environ)
    if getattr(a, "vllm_config", None):
        from .serve import build_argv, load_config, server_env
        cfg = load_config(a.vllm_config)
        env = server_env(cfg, None, None)
        return build_argv(cfg, port=port, model=getattr(a, "model", None)), False, env
    return render_serve_cmd(a.serve_cmd, port=port, gpus=gpus, tp=a.gpus_per_replica, replica=replica), True, env


def start_servers(a, logdir):
    """Start --replicas servers (from --vllm-config or the --serve-cmd template); returns [(proc, endpoint)] for the ones
    that became ready."""
    procs = []
    for r in range(a.replicas):
        port = a.base_port + r
        gpus = ",".join(str(g) for g in range(r * a.gpus_per_replica, (r + 1) * a.gpus_per_replica))
        cmd, shell, env = server_command(a, r, port, gpus)
        if a.visible_devices_env and a.gpus_per_replica > 0:
            for v in a.visible_devices_env.split(","):
                if v:
                    env[v] = gpus
        lf = open(os.path.join(logdir, f"server_{socket.gethostname()}_{r}.log"), "a")
        p = subprocess.Popen(cmd, shell=shell, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append((p, f"http://127.0.0.1:{port}/v1"))
        log(f"server {r}: GPUs [{gpus}] port {port} pid {p.pid}")
    ready = []
    deadline = time.time() + a.server_timeout
    pending = list(procs)
    while pending and time.time() < deadline:
        for item in list(pending):
            p, url = item
            if p.poll() is not None:
                log(f"server {url} exited (rc {p.returncode})")
                pending.remove(item)
            elif _ready(url):
                log(f"server {url} ready")
                ready.append(item)
                pending.remove(item)
        time.sleep(10)
    for p, url in pending:
        log(f"server {url} not ready after {a.server_timeout}s; stopping it")
        stop([(p, url)])
    return ready


def stop(servers):
    for p, _ in servers:
        try:
            os.killpg(p.pid, 15)
        except Exception:
            pass


# ------------------------------------------------------------------ worker
def worker(a):
    Q = Queue(a.run_dir)
    meta = Q.meta()
    prof = load_profile(meta["profile"], Q.run)
    args = dict(meta["args"])
    args["api_key"] = a.api_key or os.environ.get("OPENAI_API_KEY")
    args["no_proxy_for_endpoints"] = True
    if args.get("tokenizer"):
        check_tokenizer(args["tokenizer"])
    owner = f"{socket.gethostname()}:{os.getpid()}"
    logdir = os.path.join(Q.run, "logs")
    os.makedirs(logdir, exist_ok=True)
    if a.endpoint:                        # servers started elsewhere: wait for them as for our own (still loading?)
        servers, endpoints, t0 = [], [], time.time()
        pending = list(a.endpoint)
        while pending and time.time() - t0 < a.server_timeout:
            for url in list(pending):
                if _ready(url):
                    endpoints.append(url)
                    pending.remove(url)
                    log(f"endpoint {url} ready")
            if pending:
                if not endpoints:
                    log(f"waiting for {', '.join(pending)} ({time.time() - t0:.0f}s of {a.server_timeout}s)")
                    time.sleep(15)
                else:
                    break                 # start with the ready ones; the others never block the work
        for url in pending:
            log(f"endpoint {url} not ready after {time.time() - t0:.0f}s; not used")
    else:
        if getattr(a, "vllm_config", None):
            from .serve import check_vllm, load_config, vllm_version
            check_vllm(load_config(a.vllm_config), vllm_version())
        servers = start_servers(a, logdir)
        endpoints = [u for _, u in servers]
    if not endpoints:
        log("no model server became ready on this node -> exit 41")
        raise SystemExit(41)
    stale = a.stale_minutes * 60
    external = prof.get("mc_stage2") not in (None, "inline")
    eval_root = {}
    for basin in B.basins():
        hits = [os.path.join(Q.run, "eval_subset", d, x) for d in os.listdir(os.path.join(Q.run, "eval_subset"))
                if d == f"aligned_{basin}" for x in os.listdir(os.path.join(Q.run, "eval_subset", d))]
        if hits:
            eval_root[basin] = hits[0]
    keys = set(meta["questions"])
    bench = {k: v for k, v in B.load().items() if k in keys}

    def beat(cid, stop_ev):
        while not stop_ev.wait(60):
            Q.heartbeat(cid)

    def run_cell(cid, endpoint):
        c = Q.cell(cid)
        cfg = stage_cfg(prof, "single" if c["type"] == "single" else "mc_stage1", args.get("served_model_name"))
        ev = threading.Event()
        threading.Thread(target=beat, args=(cid, ev), daemon=True).start()
        try:
            rc = _run_shard((prof, cfg, c["type"], c["basin"], c["category"], eval_root[c["basin"]], c["num_shards"], c["shard_index"],
                             endpoint, args, Q.run))
        except Exception as e:
            log(f"cell {cid}: {e!r}")
            rc = 99
        ev.set()
        Q.finish(cid, rc, owner)

    def stage2_one(endpoint):
        """Run stage-2 for one ready question (per-question lock). Returns True if work was done."""
        from .stage2 import _one, out_file
        cfg = dict(prof["mc_stage2"])
        cfg["served_model_name"] = cfg.get("served_model_name") or args.get("served_model_name")
        recs = driver_records(Q.run)
        for qa in bench.values():
            if qa.type == "single" or not _has_output(qa, recs.get(qa.key), True):
                continue
            h = hashlib.sha1(qa.key.encode()).hexdigest()[:16]
            out = out_file(Q.run, qa)
            if os.path.exists(out) or os.path.exists(Q._p("s2done", h)):
                continue
            lock = Q._p("s2locks", h)
            try:
                os.mkdir(lock)
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(lock) < stale:
                        continue
                    os.rename(lock, lock + f".stale.{int(time.time())}")
                    os.mkdir(lock)
                except OSError:
                    continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            ev = threading.Event()
            threading.Thread(target=lambda: [os.utime(lock) for _ in iter(lambda: ev.wait(60), True)], daemon=True).start()   # lock heartbeat
            try:
                res = _one((qa, recs[qa.key], cfg, endpoint, args, out))
            finally:
                ev.set()
            json.dump({"result": res, "owner": owner, "t": time.time()}, open(Q._p("s2done", h), "w"))
            return True
        return False

    def slot(i):
        endpoint = endpoints[i % len(endpoints)]
        time.sleep(i * 2)
        while True:
            if not _ready(endpoint):
                log(f"slot {i}: server {endpoint} unhealthy -> slot stops")
                return
            cid = Q.claim(owner, stale, a.max_attempts)
            if cid:
                log(f"slot {i}: cell {cid}")
                run_cell(cid, endpoint)
                continue
            if external and stage2_one(endpoint):
                continue
            if Q.in_flight(stale) or Q.pending(stale, a.max_attempts):   # other nodes still running stage-1 -> their stage-2 work may follow
                time.sleep(30)
                continue
            return

    threads = [threading.Thread(target=slot, args=(i,)) for i in range(len(endpoints) * a.slots_per_server)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stop(servers)
    log(f"worker {owner} drained: {Q.status()}")


def requeue(a):
    Q = Queue(a.run_dir)
    ids = []
    if a.failed:
        ids += [c for c, d in Q.done().items() if d.get("rc") != 0]
    if a.stage1_rejects:
        # questions whose stage-1 units failed the stage-2 gates: drop their records and re-run their cells once
        from .stage2 import purge_driver_records
        bad = []
        for f in os.listdir(Q._p("s2done")):
            d = json.load(open(Q._p("s2done", f)))
            if str(d.get("result", "")).startswith("stage1_reject"):
                bad.append(f)
                os.remove(Q._p("s2done", f))
                shutil.rmtree(Q._p("s2locks", f), ignore_errors=True)
        keys = {k for k in Q.meta()["questions"] if hashlib.sha1(k.encode()).hexdigest()[:16] in set(bad)}
        purge_driver_records(Q.run, keys)
        qa = B.load()
        cells = {(qa[k].type, qa[k].basin, qa[k].category) for k in keys}
        ids += [c for c in Q.cells() if tuple(Q.cell(c)[x] for x in ("type", "basin", "category")) in cells]
    Q.requeue(sorted(set(ids)))
    log(f"requeued {len(set(ids))} cells")
