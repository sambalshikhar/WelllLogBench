"""Scoring (the benchmark's aggregation, as in the paper).

Per answer: RA    = mean(Accuracy, Petrophysical Claims by Reference, Conclusion by Reference, Coverage)
            Trust = mean(Faithfulness, Numerical Accuracy, Data Limitations Score by Reference, Log Utilization by Reference)
            Style = mean(Clarity, Conciseness, Repetition)
            RQ    = mean(Petrophysics Claims (Free Thinking), Petrophysics Chain of Thought (Free Thinking))
            Overall (W) = 0.4 RA + 0.2 Trust + 0.2 Style + 0.2 RQ
Means skip missing values (a missing numerical score makes Trust the mean of the other three). Reported numbers are means
over the answers the reference judge scored, on the paper's 0-100 scale (judge criteria are 0-10, multiplied by 10);
flagged / missing / judge-error answers are excluded and the coverage is reported next to every score.

Only public60 questions are scored locally. private40 references are held out: those answers are counted, not scored;
the leaderboard scores them (`welllogbench submit-file`, upload on welllogbench.com).
"""
import json
import os

import pandas as pd

from . import benchmark as B
from .answers import read
from .infer import log

RA = ["Accuracy", "Petrophysical Claims by Reference", "Conclusion by Reference", "Coverage"]
TRUST = ["Faithfulness", "Numerical Accuracy", "Data Limitations Score by Reference", "Log Utilization by Reference"]
STYLE = ["Clarity", "Conciseness", "Repetition"]
RQ = ["Petrophysics Claims (Free Thinking)", "Petrophysics Chain of Thought (Free Thinking)"]
GROUPS = {"RA": RA, "Trust": TRUST, "Style": STYLE, "RQ": RQ}
SCALE = 10.0          # 0-10 judge criteria -> 0-100 report


def table(run_dir, numerical=True):
    """One row per answer in answers.jsonl, with its split, whether it is scored locally, and the judge criteria (0-10)."""
    ans = read(os.path.join(run_dir, "answers.jsonl"))
    prim = {}
    pth = os.path.join(run_dir, "judge_primary.jsonl")
    if os.path.exists(pth):
        for r in read(pth):
            if r.get("scores"):
                prim[B.norm(r["question"])] = r["scores"]
    num = {}
    nth = os.path.join(run_dir, "judge_numerical.jsonl")
    if numerical and os.path.exists(nth):
        for r in read(nth):
            num[B.norm(r["question"])] = r.get("Numerical Accuracy")
    bench = B.load()
    rows = []
    for a in ans:
        k = B.norm(a["question"])
        qa = bench.get(k)
        scorable = bool(qa and qa.scorable)
        s = prim.get(k) if scorable else None
        row = {"basin": a["basin"], "type": a["type"], "category": a["category"], "qa_id": a["qa_id"], "question": a["question"],
               "status": a["status"], "split": qa.split if qa else None, "scorable": scorable, "judged": s is not None}
        if s:
            row.update({c: float(s[c]) for c in RA + STYLE + RQ + ["Faithfulness", "Data Limitations Score by Reference", "Log Utilization by Reference"]})
            row["Numerical Accuracy"] = num.get(k) if numerical else None
        rows.append(row)
    return pd.DataFrame(rows, columns=None if rows else ["basin", "type", "category", "qa_id", "question", "status", "split",
                                                          "scorable", "judged"])


def metrics(d):
    """Rubric means and Overall (0-100) over the judged answers of a slice."""
    d = d[d["judged"]]
    out = {"n": int(len(d))}
    if not len(d):
        return out
    per = {g: d[[c for c in cols if c in d.columns]].astype(float).mean(axis=1) * SCALE for g, cols in GROUPS.items()}
    for g in GROUPS:
        out[g] = float(per[g].mean())
    out["Overall"] = float((0.4 * per["RA"] + 0.2 * per["Trust"] + 0.2 * per["Style"] + 0.2 * per["RQ"]).mean())
    return out


def report(run_dir, numerical=True, model_label=None):
    d = table(run_dir, numerical)
    d.to_csv(os.path.join(run_dir, "scores_per_answer.csv"), index=False)
    pub = d[d["scorable"]] if len(d) else d
    priv = d[~d["scorable"]] if len(d) else d
    slices = [("public60", pub)] + [(t, pub[pub.type == t]) for t in B.TYPES if (pub.type == t).any()] \
        + [(b, pub[pub.basin == b]) for b in B.basins() if (pub.basin == b).any()] \
        + [(c, pub[pub.category == c]) for c in B.CATEGORIES if (pub.category == c).any()]
    res = {"scale": "0-100"}
    lines = [f"# WellLogBench scores{(' - ' + model_label) if model_label else ''}\n",
             "public60 questions, 0-100 scale; Overall = 0.4 RA + 0.2 Trust + 0.2 Style + 0.2 RQ. "
             "n = answers scored by the reference judge / questions in the slice.\n",
             "| Slice | n / total | RA | Trust | Style | RQ | **Overall** |", "|---|---|---|---|---|---|---|"]
    for name, x in slices:
        m = metrics(x)
        res[name] = dict(m, total=int(len(x)))
        if m["n"]:
            lines.append(f"| {name} | {m['n']} / {len(x)} | {m['RA']:.1f} | {m['Trust']:.1f} | {m['Style']:.1f} | {m['RQ']:.1f} | **{m['Overall']:.1f}** |")
        else:
            lines.append(f"| {name} | 0 / {len(x)} | - | - | - | - | - |")
    if len(priv):
        answered = int((priv.status == "ok").sum())
        res["private40"] = {"answered": answered, "total": int(len(priv)), "scored_by": "leaderboard (welllogbench.com)"}
        lines.append(f"\nprivate40: {answered} / {len(priv)} answered, not scored locally (reference answers are held out). "
                     "Create a submission with `welllogbench submit-file --run-dir <run>` and upload it on https://welllogbench.com.")
    st = d.status.value_counts().to_dict() if len(d) else {}
    lines.append(f"\nAnswers (all splits): {st}. Numerical scores present: "
                 f"{int(d['Numerical Accuracy'].notna().sum()) if 'Numerical Accuracy' in d else 0}.")
    open(os.path.join(run_dir, "RESULTS.md"), "w").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(run_dir, "results.json"), "w"), indent=1)
    log("\n" + "\n".join(lines))
    return res
