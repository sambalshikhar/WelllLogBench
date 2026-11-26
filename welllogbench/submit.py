"""Leaderboard submission file.

`welllogbench submit-file --run-dir R` reads R/answers.jsonl and writes

  R/submission.jsonl          one line per answered question, public60 and private40:
                              {"qa_id", "question", "answer", "type", "basin", "category", "split"}
  R/submission_summary.json   counts per split / type and the questions still missing

Upload submission.jsonl on https://welllogbench.com: the leaderboard scores the private40 answers (their reference answers
are held out) together with public60. Only answers that passed the answer cleaning are included; empty, too short or
unfinished answers count as missing, exactly as in local scoring.
"""
import json
import os
import time
from collections import Counter

from . import benchmark as B
from .answers import read
from .infer import log

FIELDS = ("qa_id", "question", "answer", "type", "basin", "category", "split")


def write(run_dir: str, out: str = None, model_name: str = None) -> dict:
    ap = os.path.join(run_dir, "answers.jsonl")
    if not os.path.exists(ap):
        raise SystemExit(f"{ap} not found: run inference first (`welllogbench run --mode infer ...`)")
    rows = read(ap)
    bench = B.load()
    if not bench:
        raise SystemExit(f"the benchmark's questions were not found under {B.DATA}: pass --data (the data root the run "
                         "used) or run `welllogbench download`")
    out = out or os.path.join(run_dir, "submission.jsonl")
    n_total = Counter(q.split or "unknown" for q in bench.values())
    got, missing = Counter(), []
    with open(out, "w") as fh:
        for r in rows:
            qa = bench.get(B.norm(r["question"]))
            split = (qa.split if qa else None) or r.get("split") or "unknown"
            if r.get("status") != "ok" or not r.get("answer"):
                missing.append({"qa_id": r["qa_id"], "split": split, "status": r.get("status")})
                continue
            rec = {"qa_id": r["qa_id"], "question": r["question"], "answer": r["answer"], "type": r["type"], "basin": r["basin"],
                   "category": r["category"], "split": split}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            got[(split, r["type"])] += 1
    in_run = {B.norm(r["question"]) for r in rows}
    not_run = sum(1 for k in bench if k not in in_run)
    summary = {
        "model": model_name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "file": os.path.abspath(out),
        "answered": {s: sum(v for (sp, _), v in got.items() if sp == s) for s in B.SPLITS},
        "benchmark_total": {s: n_total.get(s, 0) for s in B.SPLITS},
        "answered_by_type": {f"{s}/{t}": got.get((s, t), 0) for s in B.SPLITS for t in B.TYPES},
        "missing_or_flagged": len(missing), "not_in_run": not_run,
        "missing": missing,
    }
    json.dump(summary, open(os.path.join(os.path.dirname(os.path.abspath(out)), "submission_summary.json"), "w"), indent=1)
    a, t = summary["answered"], summary["benchmark_total"]
    log(f"submission: {out}\n  public60 {a['public60']} / {t['public60']} answered, private40 {a['private40']} / {t['private40']} answered; "
        f"{len(missing)} missing or flagged, {not_run} benchmark question(s) not in this run")
    if a["private40"] < t["private40"]:
        log("  note: the leaderboard needs answers to all private40 questions; unanswered ones count as missing")
    log("  upload the file on https://welllogbench.com")
    return summary
