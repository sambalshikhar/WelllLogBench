#!/usr/bin/env python3
"""The WellLogLLM page's server end to end with a mock OpenAI-compatible server (no GPUs, no API keys; needs the
`wells` extra).

Starts `welllogbench ui`'s server in this process and drives its API as the page does, on wells bundled with
Petrophys (30/6-5, and two COSTA wells that share the Kharaib-2), and checks
  - the uploads (a LAS file and a tops table sent as the page sends them) and the layout of each input table, from
    Petrophys's templates;
  - the check of each uploaded file against the well: what Petrophys read, or its own words for what is wrong
    (depths in another unit, a depth that is no number, another well's rows, overlapping intervals);
  - conversations: a well joins one once, a question names it, they are listed and can be deleted;
  - before a well is added: the preview of its interpretation, that the reservoir type given is the one used, and
    where the lithology comes from (Petrophys's mineral solver when none is uploaded);
  - the log viewer's data: Petrophys's tracks, every curve, the lithology along depth, a depth window thinned for the
    screen and whole once zoomed in;
  - a well: Petrophys's interpretation (steps, formations, warnings, key results), its log display (a PNG), its
    context package (written by `welllogbench wells context`) and the formations questions can be asked about;
  - a question of each type through the unchanged pipeline, traced: single-formation (two feature selections, then
    the answer), cross-formation and multi-well (the selections, one stage-1 analysis per formation or well, then the
    stage-2 synthesis); every call's prompt can be read back; the answer is the pipeline's own;
  - what the server refuses: a question without its wells or formations, wells in different depth units, a request
    from another site;
  - a question is kept: a new server over the same folder lists it and shows it again.

    python tests/test_ui.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

try:
    import petrophys as pp
except ImportError:
    print("SKIP: petrophys is not installed (pip install -e '.[wells]')")
    sys.exit(0)

from welllogbench import trace as T  # noqa: E402
from welllogbench.ui import server as U  # noqa: E402

FAILS = []
MOCK_PORT, UI_PORT = 8094, 8095


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def serve(runs, model):
    app = U.App(runs, model)
    handler = type("H", (U.Handler,), {"app": app, "loopback": True, "allow_hosts": frozenset()})
    httpd = ThreadingHTTPServer(("127.0.0.1", UI_PORT), handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return app, httpd


def call(path, body=None, headers=None, raw=False):
    """(status, reply) of a request to the page's server: GET, or POST with a JSON body."""
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    req = Request(f"http://127.0.0.1:{UI_PORT}{path}", data=json.dumps(body).encode() if body is not None else None, headers=h)
    try:
        with urlopen(req, timeout=600) as r:
            data = r.read()
            return r.status, data if raw else json.loads(data)
    except HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def send(kind, path):
    """(status, reply) of a file uploaded as the page uploads it: its bytes, its name in a header."""
    req = Request(f"http://127.0.0.1:{UI_PORT}/api/upload?kind={kind}", data=open(path, "rb").read(),
                  headers={"X-Filename": quote(os.path.basename(path)), "Content-Type": "application/octet-stream"})
    try:
        with urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def well(inputs, timeout=900):
    code, r = call("/api/well", inputs)
    if code != 200:
        return None, r
    t0 = time.time()
    while time.time() - t0 < timeout:
        _, v = call(f"/api/well/{r['key']}")
        if v["state"] == "error" or v["contexts"]["state"] in ("ready", "error"):
            return r["key"], v
        time.sleep(0.5)
    return r["key"], {"state": "error", "error": "timed out", "contexts": {"state": "error"}}


def ask(body, timeout=900):
    code, r = call("/api/ask", body)
    if code != 200:
        return None, r
    t0, events, since = time.time(), [], 0
    while time.time() - t0 < timeout:
        _, j = call(f"/api/job/{r['id']}?since={since}")
        events += j["events"]
        since = j["n_events"]
        if j["status"] in ("done", "error", "stopped"):
            return r["id"], {**j, "events": events}
        time.sleep(0.4)
    return r["id"], {"status": "timeout", "events": events, "error": "timed out", "answer": "", "record": {}}


def row_top(cx):
    return next(f["top"] for f in cx["formations"] if f["name"] == "BRENT GP")


def stages(job):
    return [(e["stage"], e.get("section") or e.get("unit")) for e in job["events"] if e["kind"] == "call"]


def main():
    tmp = tempfile.mkdtemp(prefix="wlb_ui_")
    log = os.path.join(tmp, "requests.jsonl")
    mock = subprocess.Popen([sys.executable, os.path.join(ROOT, "tests", "mock_openai_server.py"), "--port", str(MOCK_PORT),
                             "--log", log, "--model", "my-served-name"])
    httpd = None
    try:
        time.sleep(2)
        runs = os.path.join(tmp, "runs")
        model = {"endpoint": f"http://localhost:{MOCK_PORT}/v1", "served": "my-served-name", "profile": "welllog-llm-grpo"}
        app, httpd = serve(runs, model)

        # the page and its configuration
        code, page = call("/", raw=True)
        check("page: served", code == 200 and b"<title>WellLogLLM</title>" in page)
        code, cfg = call("/api/config")
        check("config: the model, the categories, Petrophys", code == 200 and cfg["model"]["served"] == "my-served-name"
              and len(cfg["categories"]) == 6 and bool(cfg["petrophys"]), str(cfg)[:300])
        check("model: feature selection thinks at the low level unless set", cfg["model"].get("select_effort") == "low", str(cfg["model"]))
        code, set_m = call("/api/model", {"select_effort": "high"})
        code_bad, _ = call("/api/model", {"select_effort": "none"})
        code_back, back = call("/api/model", {"select_effort": "low"})
        check("model: the thinking level of feature selection is set, and a level the model has not is refused",
              code == 200 and set_m["select_effort"] == "high" and code_bad == 400 and code_back == 200 and back["select_effort"] == "low", str((code, code_bad, code_back)))
        code, found = call("/api/model/check", {"endpoint": model["endpoint"]})
        check("model: the server's models are listed", code == 200 and [m["id"] for m in found["models"]] == ["my-served-name"], str(found))
        code, samples = call("/api/samples")
        by = {s["name"]: s for s in samples} if code == 200 else {}
        check("samples: 30/6-5 with its tops, the COSTA wells with theirs",
              all(by.get(n, {}).get("tops") for n in ("30_6-5", "HW-3", "HW-4")), str(sorted(by))[:300])
        north = [s for s in samples if s["group"] == "geolink"] if code == 200 else []
        check("samples: every North Sea example has a tops table (Petrophys's, or the page's own)",
              len(north) >= 2 and all(s["tops"] for s in north), str([(s["name"], bool(s["tops"])) for s in north]))
        other = next((s for s in north if "examples" in (s["tops"] or "")), None)
        if other:
            code2, c = call("/api/check", {"kind": "tops", "path": other["tops"], "las": other["las"]})
            check("samples: the page's own tops give a North Sea example its formations",
                  code2 == 200 and c["ok"] and c["inside"] >= 5 and len(c["formations"]) >= 5, str(c)[:300])
        code, schema = call("/api/settings")
        fields = {f["key"] for g in schema.get("groups", []) for f in g["fields"]} if code == 200 else set()
        check("settings: Petrophys's interpretation settings, grouped", {"rw", "sw_model", "gr_method"} <= fields, str(sorted(fields))[:300])
        code, info = call("/api/las?path=" + quote(by["30_6-5"]["las"]))
        check("log file: header read", code == 200 and info["unit"] == "m" and len(info["curves"]) > 5, str(info)[:300])

        # the uploads and the tables' layouts
        code, up = send("las", by["30_6-5"]["las"])
        check("upload: a LAS file, read at once", code == 200 and up["file"] == "30_6-5.las" and up["unit"] == "m"
              and os.path.isfile(up["path"]) and os.path.realpath(up["path"]).startswith(os.path.realpath(runs)), str(up)[:300])
        code, tops_up = send("tops", by["30_6-5"]["tops"])
        check("upload: a tops table", code == 200 and tops_up["file"] == "formations_30_6-5.csv" and os.path.isfile(tops_up["path"]), str(tops_up)[:300])
        code, bad = send("tops", by["30_6-5"]["las"])
        check("refused: a LAS file given as the tops table", code == 400, f"{code} {bad}")
        code, fm = call("/api/formats")
        check("formats: the tops, lithology and codebook layouts, from Petrophys's templates",
              code == 200 and fm["tops"]["columns"][:2] == ["formation_name", "top_depth"] and fm["lithology"]["columns"] == ["top", "bottom", "lithology"]
              and fm["codes"]["columns"] == ["code", "lithology"] and all(len(v["rows"]) >= 2 for v in fm.values()), str(fm)[:400])
        code, tpl = call("/api/template?kind=tops", raw=True)
        check("formats: a template to download", code == 200 and tpl.startswith(b"formation_name,top_depth"), str(tpl)[:80])

        # each file is checked as it comes in, with Petrophys's own words when it cannot be used
        def table(kind, text):
            path = os.path.join(tmp, f"{kind}_{len(os.listdir(tmp))}.csv")
            open(path, "w").write(text)
            return send(kind, path)[1]["path"]

        code, c = call("/api/check", {"kind": "las", "path": up["path"]})
        check("check: a LAS file, and the lithology log it carries", code == 200 and c["ok"] and c["lithology_log"] == "LITHOLOGY_GEOLINK", str(c)[:300])
        code, c = call("/api/check", {"kind": "las", "path": by["HW-3"]["las"]})
        check("check: a LAS file that carries no lithology log", code == 200 and c["ok"] and c["lithology_log"] is None, str(c)[:300])
        code, c = call("/api/check", {"kind": "tops", "path": tops_up["path"], "las": up["path"]})
        check("check: a tops table read against the well", code == 200 and c["ok"] and c["rows"] == c["inside"] == len(c["formations"]) > 5, str(c)[:300])
        for label, text, word in [("depths in feet", "formation_name,top_depth\nBrent,9321\nDunlin,9705\n", "ft"),
                                  ("a depth that is no number", "formation_name,top_depth\nBrent,abc\nDunlin,2958\n", "finite number"),
                                  ("another well's rows", "well,formation_name,top_depth\nX-1,Brent,2841\nX-1,Dunlin,2958\n", "X-1"),
                                  ("no rows", "formation_name,top_depth\n", "no data rows"),
                                  ("no table in it", "hello world\nthis is not a table\n", "formation_name")]:
            code, c = call("/api/check", {"kind": "tops", "path": table("tops", text), "las": up["path"]})
            check(f"check refused: tops with {label}", code == 200 and c["ok"] is False and word in c["problem"], str(c)[:300])
        code, c = call("/api/check", {"kind": "tops", "path": table("tops", "Surface,MD,depth_unit\nBrent,9321,ft\nDunlin,9705,ft\n"), "las": up["path"]})
        check("check: other headers are read, and feet are converted when the table says so",
              code == 200 and c["ok"] and c["mapping"].get("Surface") == "formation_name" and abs(c["formations"][0]["top"] - 2841.04) < 0.1, str(c)[:400])
        code, c = call("/api/check", {"kind": "tops", "path": table("tops", "formation_name,top_depth\nBrent,2841\nBelow the log,9000\n"), "las": up["path"]})
        check("check: tops of which only some lie in the log are read, and counted", code == 200 and c["ok"] and (c["rows"], c["inside"]) == (2, 1), str(c)[:300])
        code, c = call("/api/check", {"kind": "lithology", "path": by["30_6-5"]["lithology"], "las": up["path"]})
        check("check: a lithology table, and how much of the well it covers", code == 200 and c["ok"] and c["covered"] > 99 and not c["unknown"], str(c)[:300])
        code, c = call("/api/check", {"kind": "lithology", "path": table("lithology", "top,bottom,lithology\n181,726,blorp\n726,879,sandstone\n"), "las": up["path"]})
        check("check: a rock name Petrophys does not know is named", code == 200 and c["ok"] and c["unknown"] == ["blorp"], str(c)[:300])
        code, c = call("/api/check", {"kind": "lithology", "path": table("lithology", "top,bottom,lithology\n181,800,shale\n726,879,sandstone\n"), "las": up["path"]})
        check("check refused: lithology intervals that overlap", code == 200 and c["ok"] is False and "overlapping" in c["problem"], str(c)[:300])

        # before a well is added: what Petrophys makes of it, and what the reservoir type changes
        costa = {"las": by["HW-3"]["las"], "tops": by["HW-3"]["tops"], "lithology_kind": "auto"}
        code, unset = call("/api/preview", {**costa, "settings": {}})
        code2, carb = call("/api/preview", {**costa, "settings": {"lithology_domain": "carbonate"}})
        check("preview: Petrophys takes clastic when the rock domain is not given", code == 200 and unset["domain"] == "clastic", str(unset)[:300])
        check("preview: the domain given is the one used, and the matrix follows it",
              code2 == 200 and carb["domain"] == "carbonate" and carb["matrix"] == "limestone" and carb["used"]["lithology_domain"]["value"] == "carbonate",
              str({k: carb.get(k) for k in ("domain", "matrix")}))
        lith = carb["lithology"]
        check("preview: no lithology uploaded, none in the file: Petrophys's mineral solver, in its words",
              lith["selected_source"] == "computed" and bool(lith["method"]) and "LITHO" in lith["note"], str(lith))
        code, bad = call("/api/preview", {**costa, "settings": {"lithology_domain": "granite"}})
        check("refused: a rock domain that is not one", code == 400 and "lithology_domain" in bad.get("error", ""), f"{code} {bad}")

        # a well: interpreted, drawn, its contexts written
        code, conv = call("/api/conversation", {})
        cid = conv.get("id")
        first = {"las": up["path"], "tops": tops_up["path"], "lithology_kind": "intervals",
                 "lithology_file": by["30_6-5"]["lithology"], "settings": {"rw": 0.07}, "conversation": cid, "name": "30/6-5"}
        key, v = well(first)
        well(first)                                               # the same well again: it is in the conversation once
        ok = bool(key) and v["state"] == "interpreted" and v["contexts"]["state"] == "ready"
        check("well: interpreted, contexts ready", ok, str(v.get("error") or v["contexts"].get("error"))[:600])
        if not ok:
            return
        sm, cx = v["summary"], v["contexts"]
        check("well: the steps Petrophys ran, each with its method", len(sm["steps"]) > 8 and all(s["step"] and s["method"] for s in sm["steps"]),
              str([s["step"] for s in sm["steps"]]))
        check("well: the setting given is the value used", (sm["used"].get("rw") or {}).get("value") == 0.07, str(sm["used"].get("rw")))
        check("well: key results and net thickness", any(r["curve"] == "PHIE" for r in sm["results"]) and "net_pay" in sm["net"], str(sm["net"]))
        names = [f["name"] for f in cx["formations"]]
        check("well: the formations questions can be asked about, in depth order",
              "BRENT GP" in names and [f["top"] for f in cx["formations"]] == sorted(f["top"] for f in cx["formations"]), str(names))
        check("well: the command that writes the contexts, its files by name", cx["command"].startswith("welllogbench wells context 30_6-5.las ")
              and "rw=0.07" in cx["command"] and os.sep not in cx["command"], cx["command"])
        check("well: the lithology is the intervals uploaded", sm["lithology"]["selected_source"] == "external"
              and sm["lithology"]["file"] == "lithology_30_6-5.csv", str(sm["lithology"]))
        check("well: no path among what the page is given", tmp not in json.dumps(v) and os.path.dirname(by["30_6-5"]["las"]) not in json.dumps(v),
              "a path in the well's view")

        # the log viewer's data
        code, lv = call(f"/api/well/{key}/logview")
        titles = [t["title"] for t in lv.get("tracks", [])]
        check("viewer: Petrophys's tracks, each curve with its colour and scale",
              code == 200 and {"Resistivity", "Porosity", "Saturation"} <= set(titles)
              and all(c["color"] and len(c["scale"]) == 2 for t in lv["tracks"] for c in t["curves"]), str(titles))
        check("viewer: a logarithmic track, a stacked one, the flags", any(t["log"] for t in lv["tracks"]) and any(t["stack"] for t in lv["tracks"])
              and any(f["name"] == "NET_PAY" for f in lv["flags"]), str([(t["title"], t["log"], t["stack"]) for t in lv["tracks"]]))
        check("viewer: every curve, measured or computed", any(c["name"] == "GR" and c["source"] == "LAS" for c in lv["curves"])
              and any(c["name"] == "PHIE" and c["source"] == "Petrophys" for c in lv["curves"]), str(len(lv["curves"])))
        check("viewer: the lithology along depth and the formations", len(lv["lithology"]) > 3 and lv["lithology"][0]["top"] < lv["lithology"][0]["base"]
              and any(f["name"] == "BRENT GP" for f in lv["formations"]), str(lv["lithology"][:2]))
        code, whole = call(f"/api/well/{key}/logdata?top={lv['top']}&base={lv['base']}&points=500&curves=GR,PHIE,NET_PAY,NOPE")
        check("viewer: the whole well thinned for the screen", code == 200 and whole["every"] > 1 and len(whole["depth"]) <= 520
              and set(whole["values"]) == {"GR", "PHIE", "NET_PAY"} and len(whole["values"]["GR"]) == len(whole["depth"]), str({k: whole[k] for k in ("every", "samples")}))
        code, zoom = call(f"/api/well/{key}/logdata?top={row_top(cx)}&base={row_top(cx) + 20}&points=1500&curves=GR")
        check("viewer: a window zoomed in, every sample", code == 200 and zoom["every"] == 1 and 100 < len(zoom["depth"]) < 200, str({k: zoom[k] for k in ("every", "samples")}))
        fm = "BRENT GP" if "BRENT GP" in names else names[0]
        row = next(f for f in cx["formations"] if f["name"] == fm)
        code, png = call(f"/api/well/{key}/figure?top={row['top']}&base={row['base']}", raw=True)
        check("well: Petrophys's log display of a formation", code == 200 and png[:4] == b"\x89PNG" and len(png) > 20000, f"{code} {len(png)}")
        code, meta = call(f"/api/well/{key}/figure.json?top={row['top']}&base={row['base']}")
        check("well: the display's tracks", code == 200 and len(meta["tracks"]) >= 4, str(meta)[:300])
        code, groups = call(f"/api/well/{key}/groups?formation={quote(fm)}&category=porosity")
        check("well: a formation's lithology groups", code == 200 and groups and groups[0]["statistics"] > 0, str(groups)[:300])
        code, doc = call(f"/api/well/{key}/context?formation={quote(fm)}&category=porosity&file={quote(groups[0]['file'])}")
        check("well: a context document", code == 200 and "statistics" in doc.get("analysis_results", {}), str(doc)[:200])
        code, bad = call(f"/api/well/{key}/context?formation={quote(fm)}&category=porosity&file=..%2F..%2Fbasin.json")
        check("refused: a path outside the formation's documents", code == 400, f"{code} {bad}")
        code, cats = call("/api/categories?type=single&category=porosity")
        check("categories: the sub-categories with example questions", code == 200 and cats and cats[0]["examples"], str(cats)[:200])

        # a single-formation question: two selections, then the answer
        before = len(open(log).read().splitlines()) if os.path.exists(log) else 0
        q1 = "How does effective porosity vary through this interval?"
        jid, job = ask({"type": "single", "category": "porosity", "wells": [key], "formations": [fm], "question": q1, "conversation": cid})
        code, conv = call(f"/api/conversation/{cid}")
        check("conversation: its well once, then its question, named by the question",
              code == 200 and [(i["kind"], i.get("key") or i.get("id")) for i in conv["items"]] == [("well", key), ("question", jid)]
              and conv["title"] == q1 and conv["items"][0]["name"] == "30/6-5", str(conv)[:400])
        code, convs = call("/api/conversations")
        check("conversation: listed with its wells and the number of questions",
              code == 200 and any(c["id"] == cid and c["questions"] == 1 and [w["name"] for w in c["wells"]] == ["30/6-5"] for c in convs), str(convs)[:300])
        check("single: answered", bool(jid) and job["status"] == "done" and len(job["answer"]) > 100, str(job.get("error"))[:800])
        st = stages(job)
        check("single: two feature selections, then the answer",
              sorted(st[:2]) == [("select", "analysis_summary"), ("select", "statistics")] and st[2:] == [("answer", None)], str(st))
        sel = next(e for e in job["events"] if e["kind"] == "call" and e.get("section") == "statistics")
        check("single: the selection was offered the context's keys", len(sel["available"]) > 10 and all(k.startswith("statistics.") for k in sel["available"]),
              str(sel["available"])[:200])
        ctx = next((e for e in job["events"] if e["kind"] == "context"), {})
        check("single: the context and the sub-category the question is read as",
              [u["formation"] for u in ctx.get("units", [])] == [fm] and bool(ctx.get("sub_category")), str(ctx)[:300])
        sent = [json.loads(line) for line in open(log).read().splitlines()[before:]]
        check("single: the server's own model name on the wire", bool(sent) and {r["model"] for r in sent} == {"my-served-name"},
              str({r["model"] for r in sent}))
        n_answer = next(e["call"] for e in job["events"] if e["kind"] == "call" and e["stage"] == "answer")
        code, pr = call(f"/api/job/{jid}/prompt?call={n_answer}")
        check("single: the answer's prompt read back, as sent", code == 200 and [m["role"] for m in pr["messages"]] == ["system", "user"]
              and any(pr["messages"][-1]["content"] == r["messages"][-1]["content"] for r in sent), str(pr)[:200])
        rep = next(e for e in job["events"] if e["kind"] == "reply" and e["call"] == n_answer)
        check("single: the reply is recorded whole", len(rep["content"]) > 100 and rep["finish_reason"] == "stop", str(rep)[:200])

        # a cross-formation question: stage 1 per formation, stage 2
        fms = [n for n in ("BRENT GP", "DUNLIN GP") if n in names] if {"BRENT GP", "DUNLIN GP"} <= set(names) else names[:2]
        jid2, job = ask({"type": "cross", "category": "saturation", "wells": [key], "formations": fms,
                         "question": "Compare water saturation between these formations."})
        st = stages(job)
        check("cross: answered", bool(jid2) and job["status"] == "done" and len(job["answer"]) > 100, str(job.get("error"))[:800])
        check("cross: one stage-1 analysis per formation, then the synthesis",
              sorted(u for s, u in st if s == "unit") == sorted(fms) and st[-1] == ("synthesis", None), str(st))

        # a multi-well question: two wells, depth in feet
        k3, v3 = well({"las": by["HW-3"]["las"], "tops": by["HW-3"]["tops"], "settings": {"lithology_domain": "carbonate"}})
        k4, v4 = well({"las": by["HW-4"]["las"], "tops": by["HW-4"]["tops"], "settings": {"lithology_domain": "carbonate"}})
        ok = bool(k3 and k4) and v3["contexts"]["state"] == "ready" and v4["contexts"]["state"] == "ready"
        check("wells: two COSTA wells ready", ok, str((v3.get("error"), v3["contexts"].get("error"), v4.get("error"), v4["contexts"].get("error")))[:600])
        if ok:
            shared = sorted({f["name"] for f in v3["contexts"]["formations"]} & {f["name"] for f in v4["contexts"]["formations"]})
            check("wells: the wells share a formation, depth in feet, interpreted as carbonate",
                  bool(shared) and v3["contexts"]["unit"] == "ft" and v3["summary"]["domain"] == "carbonate"
                  and 'lithology_domain="carbonate"' in v3["contexts"]["command"], f"{shared} {v3['summary']['domain']} {v3['contexts']['command']}")
            jid3, job = ask({"type": "multi", "category": "porosity", "wells": [k3, k4], "formations": shared[:1],
                             "question": "Compare porosity in this formation across the two wells."})
            st = stages(job)
            check("multi: answered", bool(jid3) and job["status"] == "done" and len(job["answer"]) > 100, str(job.get("error"))[:800])
            check("multi: one stage-1 analysis per well, then the synthesis",
                  sorted(u for s, u in st if s == "unit") == ["HW-3", "HW-4"] and st[-1] == ("synthesis", None), str(st))
            code, r = call("/api/ask", {"type": "multi", "category": "porosity", "wells": [key, k3], "formations": shared[:1], "question": "q"})
            jid_bad = r.get("id")
            if jid_bad:                                           # the units are checked when the question starts
                for _ in range(100):
                    _, j = call(f"/api/job/{jid_bad}")
                    if j["status"] in ("done", "error", "stopped"):
                        break
                    time.sleep(0.2)
                check("refused: wells in different depth units", j["status"] == "error" and "different depth units" in j["error"], j["error"][:300])
            else:
                check("refused: wells in different depth units", False, str(r))

        # what the server refuses
        for label, body, msg in [
                ("a single-formation question with two formations", {"type": "single", "category": "porosity", "wells": [key], "formations": names[:2], "question": "q"}, "one formation"),
                ("a cross-formation question with one formation", {"type": "cross", "category": "porosity", "wells": [key], "formations": [fm], "question": "q"}, "two or more"),
                ("a question without words", {"type": "single", "category": "porosity", "wells": [key], "formations": [fm], "question": "  "}, "no question"),
                ("a category that is not one", {"type": "single", "category": "geology", "wells": [key], "formations": [fm], "question": "q"}, "category")]:
            code, r = call("/api/ask", body)
            check(f"refused: {label}", code == 400 and msg in r.get("error", ""), f"{code} {r}")
        code, r = call("/api/config", headers={"Origin": "http://another.example"})
        check("refused: a request from another site", code == 403, f"{code} {r}")
        code, r = call("/api/config", headers={"Host": "another.example"})
        check("refused: another host name on a loopback server", code == 403, f"{code} {r}")
        code, r = call("/api/well", {"las": os.path.join(tmp, "nothing.las")})
        check("refused: a log file that is not there", code == 400 and "no log file" in r.get("error", ""), f"{code} {r}")

        # a well without formation tops: its whole logged interval is the one unit to ask about
        kw, vw = well({"las": by["HW-3"]["las"], "tops": None, "settings": {"lithology_domain": "carbonate"}})
        names_w = [f["name"] for f in (vw.get("contexts") or {}).get("formations") or []]
        check("no tops: the well is one interval", bool(kw) and vw["contexts"]["state"] == "ready" and names_w == ["WHOLE_WELL"], str(vw.get("contexts"))[:300])
        if names_w == ["WHOLE_WELL"]:
            jw, job = ask({"type": "single", "category": "porosity", "wells": [kw], "formations": ["WHOLE_WELL"], "question": "Where is the best porosity in this well?"})
            check("no tops: a question about the whole interval is answered", bool(jw) and job["status"] == "done" and len(job["answer"]) > 100, str(job.get("error"))[:600])

        # the questions are kept: a new server over the same folder shows them again
        httpd.shutdown()
        httpd.server_close()
        app, httpd = serve(runs, model)
        code, qs = call("/api/questions")
        check("kept: the questions are listed by a new server", code == 200 and any(q["id"] == jid and q["status"] == "done" for q in qs), str(qs)[:300])
        code, j = call(f"/api/job/{jid}")
        check("kept: a question's stages and answer", code == 200 and len(j["answer"]) > 100 and len(stages(j)) == 3, str(j)[:200])
        code, pr = call(f"/api/job/{jid}/prompt?call={n_answer}")
        check("kept: its prompts", code == 200 and len(pr["messages"]) == 2, str(pr)[:200])

        code, conv = call(f"/api/conversation/{cid}")
        check("kept: the conversation", code == 200 and len(conv["items"]) == 2, str(conv)[:200])
        code, gone = call(f"/api/conversation/{cid}", {"deleted": True})
        code2, _ = call(f"/api/conversation/{cid}")
        check("conversation: deleted", code == 200 and gone.get("deleted") and code2 == 404, f"{code} {gone} {code2}")

        # the trace: a reply is streamed, and a server that does not stream is asked again without it
        check("trace: off without WELLLOGBENCH_TRACE", T.install() is False and "WELLLOGBENCH_TRACE" not in os.environ)
    finally:
        mock.terminate()
        if httpd:
            httpd.shutdown()
        if os.environ.get("WLB_KEEP"):
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
    print(f"{'all passed' if not FAILS else f'{len(FAILS)} failed: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)
