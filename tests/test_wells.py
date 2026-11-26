#!/usr/bin/env python3
"""Your own wells end to end with a mock OpenAI-compatible server (no GPUs, no API keys; needs the `wells` extra).

Builds two data roots from wells bundled with Petrophys: 30/6-5 (depth in metres, its formation tops and lithology) and
two COSTA wells (depth in feet, the Kharaib-2), then checks
  - the layout: single-formation contexts per formation and lithology group, and each formation's multi-well and
    cross-formation context = its lithology-group documents in depth order; basin.json's depth unit;
  - questions: records in the benchmark's format, the sub-category chosen from the drivers' category map, wells and
    formations checked against the data root;
  - answers: `wells ask` answers single, cross and multi-well questions with the welllog-llm-grpo and full-context
    profiles, every prompt names the well's own depth unit and none the other unit;
  - the benchmark's metre basin (GeoLink) never receives DEPTH_UNIT.

    python tests/test_wells.py
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import petrophys as pp
except ImportError:
    print("SKIP: petrophys is not installed (pip install -e '.[wells]')")
    sys.exit(0)

from welllogbench import benchmark as B  # noqa: E402
from welllogbench import wells as W  # noqa: E402

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def cli(*args, env=None, timeout=1800):
    return subprocess.run([sys.executable, "-m", "welllogbench", *args], cwd=ROOT, capture_output=True, text=True,
                          env=env, timeout=timeout)


def depth_sorted(docs):
    return sorted(docs, key=W._start_depth)


def layout(root, name):
    base = os.path.join(root, "contexts", name)
    groups = glob.glob(os.path.join(base, "single_formation", "*", "*", "*", "*.json"))
    check(f"{name}: single-formation group files", len(groups) > 0, base)
    cats = sorted(os.listdir(os.path.join(base, "single_formation")))
    check(f"{name}: six categories", cats == sorted(B.CATEGORIES), str(cats))
    bad = 0
    for fdir in glob.glob(os.path.join(base, "single_formation", "*", "*", "*")):
        cat, well, fm = fdir.split(os.sep)[-3:]
        singles = depth_sorted([json.load(open(f)) for f in glob.glob(os.path.join(fdir, "*.json"))])
        for kind in ("multi_well", "cross_formation"):
            p = os.path.join(base, kind, cat, well, f"{fm}.json")
            if not os.path.exists(p) or json.load(open(p)) != singles:
                bad += 1
    check(f"{name}: multi-well / cross-formation = depth-ordered lithology groups", bad == 0, f"{bad} formations differ")


def prompts(log, since):
    out = []
    for line in open(log).read().splitlines()[since:]:
        r = json.loads(line)
        out.append("\n".join(str(m.get("content", "")) for m in r.get("messages", [])))
    return out


def main():
    tmp = tempfile.mkdtemp(prefix="wlb_wells_")
    port, log = 8096, os.path.join(tmp, "requests.jsonl")
    srv = subprocess.Popen([sys.executable, os.path.join(ROOT, "tests", "mock_openai_server.py"), "--port", str(port),
                            "--log", log, "--model", "k2think-horizon7b-grpo"])
    try:
        time.sleep(2)
        ds = os.path.join(os.path.dirname(pp.__file__), "datasets")
        m_root, f_root = os.path.join(tmp, "north_sea"), os.path.join(tmp, "costa_wells")
        r = cli("wells", "context", os.path.join(ds, "geolink", "30_6-5.las"), "--out", m_root, "--name", "northsea",
                "--formations", os.path.join(ds, "formations_30_6-5.csv"), "--lithology", os.path.join(ds, "lithology_30_6-5.csv"),
                "--setting", "rw=0.07", "--setting", "rw_meas_temp=230 degF")
        check("context: 30/6-5", r.returncode == 0, r.stderr[-800:])
        costa = os.path.join(tmp, "costa_logs")
        os.makedirs(costa)
        for w in ("HW-3", "HW-4"):
            shutil.copy(pp.sample(w), costa)
        r = cli("wells", "context", costa, "--out", f_root, "--name", "costa-wells", "--formations", pp.sample("formations_costa"),
                "--lithology-domain", "carbonate", "--setting", "carbonate_calibration=costa")
        check("context: COSTA HW-3, HW-4", r.returncode == 0, r.stderr[-800:])
        if FAILS:
            return
        check("basin.json depth units", (W._meta(m_root, "northsea")["depth_unit"], W._meta(f_root, "costa-wells")["depth_unit"])
              == ("m", "ft"), "")
        layout(m_root, "northsea")
        layout(f_root, "costa-wells")
        fm_m = "BRENT GP" if "BRENT GP" in W._meta(m_root, "northsea")["wells"]["30_6-5"] else sorted(W._meta(m_root, "northsea")["wells"]["30_6-5"])[0]
        fm_f = sorted(W._meta(f_root, "costa-wells")["wells"]["HW-3"])[0]

        # questions: format, category map, validation
        B.set_data(m_root)
        rec = W.add(m_root, "northsea", [{"question": "How does effective porosity vary through this interval, and which "
                                                      "zones have the best porosity?", "category": "porosity", "well": "30_6-5",
                                          "formation": fm_m}])[0]
        opts = {(mn, s) for mn, s, _ in W.categories("single", "porosity")}
        check("record: benchmark fields", set(rec) == {"qa_id", "question", "well_name", "formation_info", "main_category",
                                                        "sub_category", "source_category"}, str(sorted(rec)))
        check("record: sub-category from the category map", (rec["main_category"], rec["sub_category"]) in opts, str(rec))
        check("record: formation block", rec["formation_info"].startswith(f"name: {fm_m},  min_depth: "), rec["formation_info"])
        for bad, msg in [({"question": "q", "category": "porosity", "well": "30_6-6", "formation": fm_m}, "did you mean"),
                         ({"question": "q", "category": "porosity", "well": "30_6-5", "formation": "NO SUCH FM"}, "formations:"),
                         ({"question": "q", "category": "porosity", "type": "multi", "wells": ["30_6-5"], "formation": fm_m},
                          "two or more wells"),
                         ({"question": "q", "category": "porosity", "well": "30_6-5", "formation": fm_m,
                           "sub_category": "NOT_A_SUB"}, "choose one of")]:
            try:
                W.add(m_root, "northsea", [bad])
                check(f"refused: {msg}", False, "accepted")
            except SystemExit as e:
                check(f"refused: {msg}", msg in str(e), str(e))
        try:
            W.build(os.path.join(ds, "geolink", "30_6-5.las"), os.path.join(tmp, "x"), "geolink")
            check("refused: a benchmark basin name", False, "accepted")
        except SystemExit as e:
            check("refused: a benchmark basin name", "benchmark's basins" in str(e), str(e))

        # answers through the same pipeline; every prompt carries the well's own depth unit
        ep = f"http://localhost:{port}/v1"
        cases = [
            ("single m, welllog-llm-grpo", m_root, ["--category", "porosity", "--well", "30_6-5", "--formation", fm_m,
                                                    "--question", "How does effective porosity vary through this interval?"],
             "welllog-llm-grpo", "m", "ft", fm_m),
            ("single m, full-context", m_root, ["--category", "porosity", "--well", "30_6-5", "--formation", fm_m,
                                                "--question", "How does effective porosity vary through this interval?"],
             "full-context", "m", "ft", fm_m),
        ]
        fms = sorted(W._meta(m_root, "northsea")["wells"]["30_6-5"])[:2]
        cases.append(("cross m, welllog-llm-grpo", m_root, ["--category", "saturation", "--type", "cross", "--well", "30_6-5",
                                                            "--formations", *fms, "--question", "Compare water saturation "
                                                            "between these formations."],
                      "welllog-llm-grpo", "m", "ft", fms[0]))
        cases.append(("multi ft, welllog-llm-grpo", f_root, ["--category", "porosity", "--type", "multi", "--wells", "HW-3", "HW-4",
                                                             "--formation", fm_f, "--question", "Compare porosity in this "
                                                             "formation across the two wells."],
                      "welllog-llm-grpo", "ft", "m", fm_f))
        cases.append(("single ft, full-context", f_root, ["--category", "porosity", "--well", "HW-3", "--formation", fm_f,
                                                          "--question", "What is the porosity of this formation?"],
                      "full-context", "ft", "m", fm_f))
        for i, (label, root, qargs, prof, unit, other, fm) in enumerate(cases):
            before = len(open(log).read().splitlines()) if os.path.exists(log) else 0
            extra = ["--served-model-name", "my-model"] if prof == "full-context" else []
            r = cli("wells", "ask", "--data", root, *qargs, "--profile", prof, "--endpoint", ep, "--run-dir",
                    os.path.join(tmp, f"run_{i}"), *extra)
            ans = [json.loads(l) for l in open(os.path.join(tmp, f"run_{i}", "answers.jsonl"))] \
                if os.path.exists(os.path.join(tmp, f"run_{i}", "answers.jsonl")) else []
            check(f"ask {label}: answered", r.returncode == 0 and ans and all(a["status"] == "ok" for a in ans),
                  (r.stderr or r.stdout)[-800:])
            ps = prompts(log, before)
            logs = "".join(open(f).read() for f in glob.glob(os.path.join(tmp, f"run_{i}", "logs", "*.log")))
            check(f"ask {label}: the context reached the prompts (lithology groups, statistics)",
                  "available keys (0)" not in logs and any("_GROUP_" in p and "_overall" in p for p in ps),
                  f"'available keys (0)' in logs: {'available keys (0)' in logs}; prompts with groups and statistics: "
                  f"{sum('_GROUP_' in p and '_overall' in p for p in ps)} of {len(ps)}")
            dept = [re.findall(r"^- DEPT: (\S+) \(", p, re.M) for p in ps]       # the unit block of every prompt
            wrong = [d for d in dept if d != [unit]]
            check(f"ask {label}: every prompt's depth log in {unit}, the formation named",
                  bool(ps) and not wrong and any(fm in p for p in ps),
                  f"{len(ps)} prompts; DEPT units {dept}; naming {fm}: {sum(fm in p for p in ps)}")

        # the benchmark's metre basin never receives DEPTH_UNIT, even when the shell sets it
        from welllogbench.infer import _driver_env
        from welllogbench.profiles import load_profile
        os.environ["DEPTH_UNIT"] = "ft"
        B.set_data(os.path.join(ROOT, "data"))
        prof = load_profile("welllog-llm-grpo", tmp)
        env = _driver_env(prof, prof["single"], "geolink", "porosity", ep, {}, tmp)
        check("benchmark metre basin: no DEPTH_UNIT", "DEPTH_UNIT" not in env, env.get("DEPTH_UNIT", ""))
        os.environ.pop("DEPTH_UNIT")
    finally:
        srv.terminate()
        if os.environ.get("WLB_KEEP"):
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
    print(f"{'all passed' if not FAILS else f'{len(FAILS)} failed: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
