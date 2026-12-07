"""Collect final answers into run_dir/answers.jsonl and apply the pre-judge answer cleaning.

Final answer per question:
  single                         -> driver record 'answer'
  multi/cross, mc_stage2=inline  -> driver record 'answer' (the driver's own stage-2 synthesis)
  multi/cross, welllog-llm-grpo  -> run_dir/stage2/*.json 'answer'
Cleaning (identical to the judge preparation used for the paper): keep text after the last think-end tag (</think>,
</think_fast>, and K2-Horizon's </ifm|think>), drop a leading 'A:', cut at REASONING:/MINIMUM_/IDEAL_/ADDITIONAL_ blocks,
strip the requirement-echo tail and a trailing DIFFICULTY line.
Answers that are empty, < 200 chars or unclosed reasoning are FLAGGED and not judged (they count as missing).
"""
import glob
import json
import os
import re
import sys
from typing import List

from . import benchmark as B
from .infer import driver_records, engine_dir, log
from .reasoning import K2_END

_E = engine_dir("baseline")
if _E not in sys.path:
    sys.path.insert(0, _E)
import _answer_sanitize as SAN  # noqa: E402

# Think-end tags. The engines' sanitizer (SAN.THINK_ENDS) knows </think> and </think_fast>; K2-Horizon closes its
# reasoning with </ifm|think>, which reaches `content` when a server runs without the ifm_think reasoning parser.
THINK_ENDS = SAN.THINK_ENDS + (K2_END,)
_REQ = re.compile(r"\n\s*(?:#{1,4}\s*|\*{0,2})(?:MINIMUM_DATA_REQUIREMENTS|IDEAL_DATA_REQUIREMENTS|ADDITIONAL_EXTRA_EXTERNAL_INFORMATION)[A-Z_]*\*{0,2}")


def strip_think(text: str) -> str:
    """Drop K2-Horizon reasoning: keep what follows the last </ifm|think> (no-op without the tag). The other tags are
    handled by the engines' parse_answer exactly as in the published runs."""
    t = str(text)
    return t.rsplit(K2_END, 1)[1] if K2_END in t else t


def clean(raw):
    a = SAN.parse_answer(strip_think(raw))
    if a is None or len(a.strip()) < 200 or SAN.looks_like_unclosed_cot(a):
        return None
    a = _REQ.split(a)[0]
    a = re.sub(r"\n\s*\*{0,2}DIFFICULTY:?\*{0,2}\s*\w+\s*$", "", a).rstrip()
    return a if len(a.strip()) >= 200 else None


def _selected_keys(rec):
    sk = rec.get("selected_keys") if isinstance(rec, dict) else None
    if not isinstance(sk, dict):
        return {}
    return {k: sk[k] for k in ("statistics", "analysis_summary") if sk.get(k)}


def collect(prof: dict, qas: List[B.QA], run_dir: str) -> str:
    recs = driver_records(run_dir)
    s2 = {}
    for f in glob.glob(os.path.join(run_dir, "stage2", "*.json")):
        try:
            r = json.load(open(f))
            s2[B.norm(r["question"])] = r
        except Exception:
            pass
    external = prof.get("mc_stage2") not in (None, "inline")
    out = os.path.join(run_dir, "answers.jsonl")
    n = {"answered": 0, "flagged": 0, "missing": 0}
    with open(out, "w") as fh:
        for q in qas:
            rec = recs.get(q.key)
            if q.type != "single" and external:
                raw = (s2.get(q.key) or {}).get("answer")
            else:
                raw = (rec or {}).get("answer")
            ans = clean(raw) if raw else None
            status = "missing" if not raw else ("ok" if ans else "flagged")
            n["answered" if status == "ok" else status] += 1
            row = {"basin": q.basin, "type": q.type, "category": q.category, "qa_id": q.qa_id, "question": q.question,
                   "split": q.split, "status": status, "answer": ans, "answer_raw": raw,
                   "selected_keys": _selected_keys(rec) if q.type == "single" else {},
                   "well_name": (rec or {}).get("well_name") or (q.wells[0] if q.wells else None),
                   "formation_name": (rec or {}).get("formation_name_analyzed") or (q.formations[0] if q.formations else None)}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    log(f"answers: {n['answered']} ok, {n['flagged']} flagged (not judged), {n['missing']} missing -> {out}")
    return out


def read(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
