"""The WellLogLLM page's server: `welllogbench ui`.

WellLogLLM answers a question about a well in one pass, not as an agent: Petrophys interprets the well and writes
its context, Dynamic Feature Selection keeps the context keys the question needs, the post-trained prompt builder
writes the prompt, and the model answers. Multi-well and cross-formation questions do this once per well or
formation (stage 1, in parallel) and then write one synthesis (stage 2). The page shows each of these as it happens.

Nothing of the pipeline is reimplemented here. A question is answered by the repository's own command
(`welllogbench wells ask`, the benchmark's prompt drivers) run as a process, with its model calls traced
(welllogbench/trace.py) so the page can show the feature selection, the prompt and the answer as it streams.

    GET  /                          the page
    GET  /api/config                version, the model in use, the profiles and categories
    GET  /api/samples               Petrophys's sample wells
    GET  /api/las?path=             a log file's header
    POST /api/upload?kind=          las | tops | lithology | codes: the file's bytes, header X-Filename -> {path}
    GET  /api/settings              the interpretation settings, grouped, with their defaults and help
    POST /api/check                 {kind: las | tops | lithology | codes, path, las} -> what Petrophys read of the file, or why it
                                    cannot be used (its own words)
    GET  /api/conversations         the conversations, newest first; POST /api/conversation -> {id}: a new one
    GET  /api/conversation/ID       its wells (their inputs) and questions, in order; POST: {title} or {deleted: true}
    POST /api/preview               the same inputs as /api/well -> what Petrophys makes of the well with them (petro.summary):
                                    the page asks the rock domain and shows the values Petrophys will use before a well is added
    POST /api/well                  {las, tops, lithology_kind (auto | intervals | curve), lithology_value, lithology_file,
                                    lithology_codes, settings} -> {key}: Petrophys interprets the well, then writes its contexts
    GET  /api/well/KEY              its state, and once interpreted what Petrophys did (petro.summary)
    GET  /api/well/KEY/logview      what the log viewer can show: every curve, Petrophys's tracks, the lithology, the formations
    GET  /api/well/KEY/logdata?top=&base=&points=&curves=A,B   those curves over a depth window, thinned for the screen
    GET  /api/well/KEY/figure?top=&base=     Petrophys's own log display of that window (PNG)
    GET  /api/formats               the layouts of the tops, lithology and codebook tables (Petrophys's input templates)
    GET  /api/template?kind=        one of those templates, as a file to fill in
    GET  /api/well/KEY/groups?formation=&category=   the lithology groups of a formation's context
    GET  /api/well/KEY/context?formation=&category=&file=   one context document, as Petrophys wrote it
    GET  /api/categories?type=&category=     the sub-categories of a question type and category, with example questions
    POST /api/ask                   {type, category, wells: [KEY], formations: [NAME], question, sub_category} -> {id}
    GET  /api/job/ID?since=N        a question's status and its events from N on
    GET  /api/job/ID/prompt?call=C  one model call's messages in full
    POST /api/stop/ID               stop a question
    GET  /api/questions             the questions asked, newest first
    GET  /api/model, POST /api/model, POST /api/model/check     the model endpoint in use; set it; list a server's models
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse
from urllib.request import Request, urlopen

from .. import __version__ as VERSION
from .. import benchmark as B
from .. import reasoning as R
from . import petro as P

STATIC = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {".png": "image/png", ".svg": "image/svg+xml", ".ico": "image/x-icon", ".jpg": "image/jpeg"}
LOOPBACK = frozenset({"localhost", "127.0.0.1", "::1"})
MAX_UPLOAD, MAX_JSON = 400 * 2 ** 20, 2 * 2 ** 20
UPLOAD_KINDS = {"las": (".las", ".dlis", ".csv", ".tsv"), "tops": (".csv", ".tsv", ".txt", ".xlsx", ".xls"),
                "lithology": (".csv", ".tsv", ".txt", ".xlsx", ".xls"), "codes": (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".json")}
#: The thinking levels WellLogLLM's chat template has, for the feature-selection calls (the answer is always written at
#: "high"). The page selects at "low" unless the question box's slider says otherwise; the published runs selected at
#: "high".
SELECT_EFFORTS = ("low", "medium", "high")
PROFILES = {"welllog-llm-grpo": "WellLogLLM: the post-trained prompt builder with Dynamic Feature Selection",
            "dfs": "Any model, with Dynamic Feature Selection",
            "full-context": "Any model, with the full context"}
SELECT_RE = re.compile(r"select the most relevant key paths from the (\w+) section")
KEYS_RE = re.compile(r"Available Key Paths in \w+ section:\n(.*?)\n\n", re.S)
UNIT_RE = re.compile(r"You are analyzing \*\*(well|formation): (.+?)\*\*")
SYNTH_RE = re.compile(r"\*\*individual (well|formation) analyses\*\*")
TYPE_WORDS = {"single": "one formation", "cross": "formations compared", "multi": "wells compared"}


class Job:
    """A question being answered: its inputs, status and events (appended as the run goes; the page polls them)."""

    def __init__(self, inputs: dict, folder: Path):
        self.id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.inputs, self.folder = inputs, folder / self.id
        self.status, self.error, self.events = "queued", "", []
        self.created, self.finished, self.proc, self.stop = time.time(), None, None, False
        self.calls = {}                                           # (pid, n) -> the call's index on the page
        self.answer, self.record = "", {}
        self.lock = threading.Lock()

    def emit(self, kind: str, **fields) -> None:
        with self.lock:
            self.events.append({"t": round(time.time() - self.created, 2), "kind": kind, **fields})

    def view(self, since: int = 0) -> dict:
        with self.lock:
            events = self.events[since:]
            n = len(self.events)
        return {"id": self.id, "status": self.status, "inputs": self.inputs, "error": self.error, "events": events,
                "n_events": n, "elapsed": round((self.finished or time.time()) - self.created, 1), "answer": self.answer,
                "record": self.record}

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        slim = [e for e in self.events if e["kind"] != "delta"]   # the streamed pieces are in each reply, whole
        with open(self.folder / "question.json", "w") as fh:
            json.dump({**self.view(), "events": slim, "n_events": len(slim), "created": self.created}, fh, default=str)

    @classmethod
    def saved(cls, path: Path):
        """A question of an earlier session, from its question.json (None: not readable)."""
        try:
            d = json.load(open(path))
        except (OSError, ValueError):
            return None
        job = cls.__new__(cls)
        job.id, job.inputs, job.folder = d["id"], d["inputs"], path.parent
        job.status = d["status"] if d["status"] in ("done", "error", "stopped") else "stopped"
        job.error, job.events = d.get("error", ""), d.get("events") or []
        job.created = d.get("created") or path.stat().st_mtime
        job.finished, job.proc, job.stop = job.created + float(d.get("elapsed") or 0), None, False
        job.calls, job.answer, job.record = {}, d.get("answer", ""), d.get("record") or {}
        job.lock = threading.Lock()
        return job


class App:
    def __init__(self, runs: str, model: dict = None, workers: int = 4):
        self.runs = Path(runs).resolve()
        for sub in ("uploads", "wells", "contexts", "questions", "conversations"):
            (self.runs / sub).mkdir(parents=True, exist_ok=True)
        self.wells, self.jobs = {}, {}
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=workers)          # wells: interpret, then write the contexts
        self.asks = ThreadPoolExecutor(max_workers=workers)          # questions
        for path in sorted((self.runs / "questions").glob("*/question.json")):
            job = Job.saved(path)
            if job:
                self.jobs[job.id] = job
        self.model = {"endpoint": "", "api_key": "", "served": "", "profile": "welllog-llm-grpo", "tokenizer": "",
                      "max_model_len": None, "select_effort": "low"}     # select_effort: the thinking level of feature selection
        saved = self.runs / "model.json"
        if saved.exists():
            self.model.update({k: v for k, v in json.load(open(saved)).items() if k in self.model and k != "api_key"})
        self.model.update({k: v for k, v in (model or {}).items() if v})
        self._samples = None
        self._name_model()

    # ---- configuration
    def config(self) -> dict:
        try:
            pp_version = getattr(P.pp(), "__version__", "")
        except P.InputError as exc:
            pp_version = ""
            note = str(exc)
        else:
            note = ""
        return {"version": VERSION, "petrophys": pp_version, "petrophys_note": note, "model": self.model_view(),
                "profiles": PROFILES, "categories": list(B.CATEGORIES), "types": TYPE_WORDS, "runs": str(self.runs),
                "templates": bool(B.td3_assets())}

    def _name_model(self) -> None:
        """Without a model name, take the server's own when it lists exactly one model (and its context length)."""
        m = self.model
        if not m.get("endpoint") or m.get("served"):
            return
        try:
            found = self.check_model(m["endpoint"], m.get("api_key", ""))["models"]
        except P.InputError:
            return
        if len(found) == 1:
            m["served"] = found[0]["id"]
            if not m.get("max_model_len") and found[0].get("max_model_len"):
                m["max_model_len"] = int(found[0]["max_model_len"])

    def model_view(self) -> dict:
        return {**{k: v for k, v in self.model.items() if k != "api_key"}, "has_key": bool(self.model.get("api_key"))}

    def set_model(self, body: dict) -> dict:
        for k in ("endpoint", "served", "profile", "tokenizer", "api_key"):
            if k in body:
                self.model[k] = str(body[k] or "").strip()
        if "max_model_len" in body:
            self.model["max_model_len"] = int(body["max_model_len"]) if body["max_model_len"] else None
        if "select_effort" in body:
            if body["select_effort"] not in SELECT_EFFORTS:
                raise P.InputError(f"WHAT: thinking level {body['select_effort']!r} for feature selection. "
                                   f"FIX: choose one of {', '.join(SELECT_EFFORTS)}.")
            self.model["select_effort"] = body["select_effort"]
        if self.model["profile"] not in PROFILES:
            raise P.InputError(f"WHAT: profile {self.model['profile']!r}. FIX: choose one of {', '.join(PROFILES)}.")
        self._name_model()
        with open(self.runs / "model.json", "w") as fh:           # (the key is kept in memory only)
            json.dump({k: v for k, v in self.model.items() if k != "api_key"}, fh)
        return self.model_view()

    @staticmethod
    def check_model(endpoint: str, api_key: str = "") -> dict:
        """The models an OpenAI-compatible server lists (GET <endpoint>/models), with each one's context length where
        the server states it (vLLM: max_model_len)."""
        url = str(endpoint or "").strip().rstrip("/")
        if not re.match(r"^https?://", url):
            raise P.InputError("WHAT: no server address. FIX: give the endpoint, for example http://localhost:8000/v1.")
        req = Request(url + "/models", headers={"Authorization": f"Bearer {api_key or 'EMPTY'}"})
        try:
            with urlopen(req, timeout=8) as r:
                data = json.loads(r.read().decode())
        except Exception as exc:  # noqa: BLE001
            raise P.InputError(f"WHAT: {url} did not answer ({type(exc).__name__}: {exc}). FIX: check the address and "
                               "that the model server is running.") from None
        models = [{"id": str(m.get("id")), "max_model_len": m.get("max_model_len")} for m in (data.get("data") or [])]
        return {"endpoint": url, "models": models}

    def samples(self) -> list:
        if self._samples is None:
            self._samples = P.samples()
        return self._samples

    def upload(self, kind: str, filename: str, body: bytes) -> str:
        name = re.sub(r"[^A-Za-z0-9._ -]+", "_", os.path.basename(unquote(filename or ""))).strip() or f"{kind}.dat"
        if os.path.splitext(name)[1].lower() not in UPLOAD_KINDS[kind]:
            raise P.InputError(f"WHAT: {name} is not a {kind} file this page takes. FIX: give one of "
                               f"{', '.join(UPLOAD_KINDS[kind])}.")
        folder = self.runs / "uploads" / uuid.uuid4().hex[:8]
        folder.mkdir(parents=True)
        (folder / name).write_bytes(body)
        return str(folder / name)

    # ---- wells
    @staticmethod
    def _inputs(inputs: dict) -> dict:
        clean = {k: inputs.get(k) or None for k in ("las", "tops", "lithology_kind", "lithology_value", "lithology_file", "lithology_codes")}
        clean["settings"] = dict(inputs.get("settings") or {})
        clean["las"] = P._file(clean["las"], "log file")
        return clean

    def preview(self, inputs: dict) -> dict:
        """What Petrophys makes of the well with these inputs (kept: adding the well with the same inputs interprets
        nothing again)."""
        return P.summary(P.interpret(self._inputs(inputs)))

    # ---- conversations: the wells and questions of one thread, in order (kept on disk)
    def _conv_path(self, cid: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", str(cid or "")):
            raise KeyError(cid)
        return self.runs / "conversations" / f"{cid}.json"

    def conversation(self, cid: str) -> dict:
        path = self._conv_path(cid)
        if not path.exists():
            raise KeyError(cid)
        return json.load(open(path))

    def _conv_save(self, conv: dict) -> dict:
        conv["updated"] = time.time()
        path = self._conv_path(conv["id"])
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w") as fh:
            json.dump(conv, fh, default=str)
        os.replace(tmp, path)
        return conv

    def new_conversation(self) -> dict:
        return self._conv_save({"id": uuid.uuid4().hex[:12], "title": "", "created": time.time(), "items": []})

    def conversations(self) -> list:
        out = []
        for path in (self.runs / "conversations").glob("*.json"):
            try:
                c = json.load(open(path))
            except (OSError, ValueError):
                continue
            wells = [i for i in c.get("items") or [] if i.get("kind") == "well"]
            out.append({"id": c["id"], "title": c.get("title") or "", "updated": c.get("updated") or 0,
                        "wells": [{"name": i.get("name") or "", "inputs": i.get("inputs")} for i in wells],
                        "questions": sum(i.get("kind") == "question" for i in c.get("items") or [])})
        return sorted(out, key=lambda c: c["updated"], reverse=True)

    def _conv_add(self, cid, item: dict, title: str = "") -> None:
        """Append an item to a conversation (a well is kept once, by its inputs' key); the first question names it."""
        if not cid:
            return
        with self.lock:
            try:
                conv = self.conversation(cid)
            except KeyError:
                return
            if item["kind"] == "well" and any(i.get("kind") == "well" and i.get("key") == item["key"] for i in conv["items"]):
                return
            conv["items"].append(item)
            if title and not conv.get("title"):
                conv["title"] = title[:120]
            self._conv_save(conv)

    def conversation_update(self, cid: str, body: dict) -> dict:
        with self.lock:
            conv = self.conversation(cid)
            if body.get("deleted"):
                self._conv_path(cid).unlink()
                return {"id": cid, "deleted": True}
            if "title" in body:
                conv["title"] = str(body["title"] or "")[:120]
            if body.get("remove_well"):
                conv["items"] = [i for i in conv["items"] if not (i.get("kind") == "well" and i.get("key") == body["remove_well"])]
            return self._conv_save(conv)

    def add_well(self, inputs: dict) -> dict:
        """Start a well: Petrophys interprets it, then writes its contexts (in the background). Returns its key."""
        clean = self._inputs(inputs)
        key = P.key_of(clean)
        self._conv_add(inputs.get("conversation"), {"kind": "well", "key": key, "inputs": clean,
                                                    "name": str(inputs.get("name") or os.path.basename(clean["las"]))})
        with self.lock:
            well = self.wells.get(key)
            if well and well["state"] != "error":
                return {"key": key}
            well = self.wells[key] = {"key": key, "inputs": clean, "state": "interpreting", "error": "", "summary": None,
                                      "contexts": {"state": "waiting", "error": "", "seconds": None}, "ctx": None,
                                      "started": time.time()}
        self.pool.submit(self._run_well, well)
        return {"key": key}

    def _run_well(self, well: dict) -> None:
        try:
            interp = P.interpret(well["inputs"])
            well["interp"] = interp
            well["summary"] = P.summary(interp)
            well["state"] = "interpreted"
        except Exception as exc:  # noqa: BLE001
            well["state"], well["error"] = "error", str(exc) if isinstance(exc, P.InputError) else f"{type(exc).__name__}: {exc}"
            return
        well["contexts"]["state"] = "building"
        t0 = time.time()
        try:
            ctx = well["ctx"] = P.contexts(interp, str(self.runs / "contexts"))
            folder = next(iter(ctx["meta"]["wells"]))
            well["contexts"].update(state="ready", seconds=round(time.time() - t0, 1), wells=ctx["meta"]["wells"],
                                    unit=ctx["meta"]["depth_unit"], folder=folder, command=ctx["command"],
                                    formations=self._formations(well, folder))
        except Exception as exc:  # noqa: BLE001
            well["contexts"].update(state="error", error=str(exc) if isinstance(exc, P.InputError) else f"{type(exc).__name__}: {exc}")

    @staticmethod
    def _formations(well: dict, folder: str) -> list:
        """The formations questions can be asked about (the context package's, in depth order), each with Petrophys's
        formation-summary values where the summary has a formation of that name."""
        plain = lambda n: re.sub(r"[^a-z0-9]+", "", str(n).lower())       # noqa: E731  ("Etive Fm." = "ETIVE FM")
        own = {plain(f["name"]): f for f in (well.get("summary") or {}).get("formations") or []}
        ctx, out = well["ctx"], []
        for name, d in ctx["meta"]["wells"][folder].items():
            there = Path(ctx["root"]) / "contexts" / ctx["name"] / "single_formation" / "porosity" / folder / name
            row = own.get(plain(name)) or {}
            out.append({"name": name, "top": d.get("min_depth"), "base": d.get("max_depth"), "thickness": d.get("thickness"),
                        "groups": len(list(there.glob("*.json"))) if there.is_dir() else 0,
                        **{k: row.get(k) for k in ("net_pay", "phie", "sw", "vcl")}})
        return sorted(out, key=lambda f: (f["top"] is None, f["top"] or 0, -(f["thickness"] or 0)))

    def well(self, key: str) -> dict:
        well = self.wells.get(key)
        if not well:
            raise KeyError(key)
        return well

    def well_view(self, key: str) -> dict:
        w = self.well(key)
        return {"key": key, "state": w["state"], "error": w["error"], "summary": w["summary"], "contexts": w["contexts"],
                "inputs": {k: (os.path.basename(v) if k != "settings" and isinstance(v, str) and os.sep in v else v)
                           for k, v in w["inputs"].items()},
                "elapsed": round(time.time() - w["started"], 1)}

    def logview(self, key: str) -> dict:
        """The log viewer's index of a well, with the formations to mark on it (the contexts' once they are written)."""
        from . import logview as LV
        w = self.well(key)
        if not w.get("interp"):
            raise P.InputError("WHAT: the well is not interpreted yet. FIX: wait for Petrophys to finish.")
        fms = w["contexts"].get("formations") or [{"name": f["name"], "top": f["top"], "base": f["base"]}
                                                  for f in (w.get("summary") or {}).get("formations") or []]
        return {**LV.index(w["interp"]), "formations": [{k: f.get(k) for k in ("name", "top", "base")} for f in fms]}

    def logdata(self, key: str, top: float, base: float, curves: list, points: int) -> dict:
        from . import logview as LV
        w = self.well(key)
        if not w.get("interp"):
            raise P.InputError("WHAT: the well is not interpreted yet. FIX: wait for Petrophys to finish.")
        return LV.window(w["interp"], top, base, curves, points)

    def figure(self, key: str, top, base) -> tuple:
        w = self.well(key)
        if not w.get("interp"):
            raise P.InputError("WHAT: the well is not interpreted yet. FIX: wait for Petrophys to finish.")
        tag = f"{'all' if top is None else f'{float(top):.3f}'}_{'all' if base is None else f'{float(base):.3f}'}"
        path = str(self.runs / "wells" / key / f"logs_{tag}.png")
        meta = P.figure(w["interp"], path, top, base)
        return path, meta

    # ---- questions
    def ask(self, body: dict) -> dict:
        typ = body.get("type") or "single"
        cat = body.get("category")
        question = " ".join(str(body.get("question") or "").split())
        keys, fms = list(body.get("wells") or []), [str(f) for f in (body.get("formations") or [])]
        if typ not in B.TYPES:
            raise P.InputError(f"WHAT: question type {typ!r}. FIX: single, cross or multi.")
        if cat not in B.CATEGORIES:
            raise P.InputError(f"WHAT: no category chosen. FIX: choose one of {', '.join(B.CATEGORIES)}.")
        if not question:
            raise P.InputError("WHAT: no question. FIX: write the question.")
        if not self.model.get("endpoint"):
            raise P.InputError("WHAT: no model is connected. FIX: open Model (bottom left) and give the model server's address.")
        self._name_model()
        need = {"single": (1, 1, 1, 1), "cross": (1, 1, 2, 99), "multi": (2, 99, 1, 1)}[typ]
        if not (need[0] <= len(keys) <= need[1] and need[2] <= len(fms) <= need[3]):
            raise P.InputError({"single": "WHAT: a single-formation question is about one formation of one well. FIX: choose one well and one formation.",
                                "cross": "WHAT: a cross-formation question compares formations of one well. FIX: choose one well and two or more of its formations.",
                                "multi": "WHAT: a multi-well question compares one formation across wells. FIX: choose two or more wells and one formation they share."}[typ])
        wells = [self.well(k) for k in keys]
        for w in wells:
            if w["state"] == "error" or w["contexts"]["state"] == "error":
                raise P.InputError(f"WHAT: a chosen well has no context ({w['error'] or w['contexts']['error']}). FIX: load it again.")
        job = Job({"type": typ, "category": cat, "question": question, "wells": keys, "formations": fms,
                   "sub_category": body.get("sub_category") or None, "model": self.model_view(),
                   "well_names": [((w.get("summary") or {}).get("well") or {}).get("name") or "" for w in wells]},
                  self.runs / "questions")
        with self.lock:
            self.jobs[job.id] = job
        self._conv_add(body.get("conversation"), {"kind": "question", "id": job.id}, title=question)
        self.asks.submit(self._run_question, job, wells)
        return {"id": job.id}

    def _root(self, job: Job, wells: list) -> tuple:
        """The question's own data root: the chosen wells' contexts side by side (links to each well's package), one
        basin.json of them all, and no other question. Returns (root, basin name, {well key: its folder name})."""
        name, root = "ui", job.folder / "root"
        units = {w["ctx"]["meta"]["depth_unit"] for w in wells}
        if len(units) > 1:
            raise P.InputError(f"WHAT: the wells are in different depth units ({', '.join(sorted(units))}). WHY: the wells of "
                               "one question share a depth unit. FIX: compare wells logged in the same unit.")
        meta, folders = {"name": name, "depth_unit": units.pop(), "wells": {}}, {}
        for w in wells:
            src = Path(w["ctx"]["root"]) / "contexts" / w["ctx"]["name"]
            for folder, fms in w["ctx"]["meta"]["wells"].items():
                if folder in meta["wells"]:
                    raise P.InputError(f"WHAT: two of the wells are both named {folder}. FIX: compare different wells.")
                meta["wells"][folder] = fms
                folders[w["key"]] = folder
                for kind in ("single_formation", "multi_well", "cross_formation"):
                    for cat in B.CATEGORIES:
                        there = src / kind / cat / folder
                        if there.is_dir():
                            here = root / "contexts" / name / kind / cat
                            here.mkdir(parents=True, exist_ok=True)
                            os.symlink(there, here / folder)
            for extra in src.glob("*.json"):                       # the package's own notes (curve names)
                if not (root / "contexts" / name / extra.name).exists():
                    shutil.copy(extra, root / "contexts" / name / extra.name)
            assets = Path(w["ctx"]["root"]) / "assets"
            if assets.is_dir() and not (root / "assets").exists():
                os.symlink(assets, root / "assets")
        bench = root / "benchmark" / f"aligned_{name}"
        for d in B.TYPE_DIR.values():
            (bench / f"qa_pairs_eval_{name}" / d).mkdir(parents=True, exist_ok=True)
        with open(bench / "basin.json", "w") as fh:
            json.dump(meta, fh, indent=1)
        return root, name, folders

    def _run_question(self, job: Job, wells: list) -> None:
        try:
            job.status = "running"
            job.folder.mkdir(parents=True, exist_ok=True)
            while any(w["contexts"]["state"] in ("waiting", "building") and w["state"] != "error" for w in wells):
                if job.stop:
                    raise InterruptedError
                if not any(e["kind"] == "phase" and e.get("name") == "contexts" for e in job.events):
                    job.emit("phase", name="contexts", status="building")
                time.sleep(0.5)
            for w in wells:
                if w["state"] == "error" or w["contexts"]["state"] != "ready":
                    raise P.InputError(f"WHAT: a well's contexts were not built ({w['error'] or w['contexts']['error']}). FIX: load it again.")
            root, name, folders = self._root(job, wells)
            i, m = job.inputs, self.model
            names = [folders[k] for k in i["wells"]]
            from .. import wells as W
            try:
                main, sub = W.pick_category(i["type"], i["category"], i["question"], i.get("sub_category"))
            except SystemExit as exc:
                raise P.InputError(f"WHAT: {exc}. FIX: choose a sub-category of the list, or leave it to the question.") from None
            units = []                                             # what the model can be given: each unit's context
            for w in wells:
                for fm in i["formations"]:
                    groups = P.groups(w["ctx"], folders[w["key"]], fm, i["category"])
                    if not groups:
                        have = ", ".join(sorted(w["ctx"]["meta"]["wells"][folders[w["key"]]]))
                        raise P.InputError(f"WHAT: {fm} has no {i['category']} context in well {folders[w['key']]}. "
                                           f"FIX: choose a formation of the well ({have}).")
                    units.append({"well": folders[w["key"]], "formation": fm, "groups": groups})
            job.emit("context", units=units, main_category=main, sub_category=sub, unit=wells[0]["ctx"]["meta"]["depth_unit"])
            cmd = [sys.executable, "-u", "-m", "welllogbench", "wells", "ask", "--data", str(root), "--name", name,
                   "--category", i["category"], "--type", i["type"], "--question", i["question"], "--profile", m["profile"],
                   "--endpoint", m["endpoint"], "--run-dir", str(job.folder / "run")]
            cmd += ["--wells", *names] if i["type"] == "multi" else ["--well", names[0]]
            cmd += ["--formations", *i["formations"]] if i["type"] == "cross" else ["--formation", i["formations"][0]]
            if i.get("sub_category"):
                cmd += ["--sub-category", i["sub_category"]]
            if m.get("tokenizer"):
                cmd += ["--tokenizer", m["tokenizer"]]
            if m.get("max_model_len"):
                cmd += ["--max-model-len", str(m["max_model_len"])]
            env = dict(os.environ)
            trace = job.folder / "events.jsonl"
            env.update({"WELLLOGBENCH_TRACE": str(trace), "PYTHONUNBUFFERED": "1",
                        "PYTHONPATH": os.pathsep.join(x for x in (B.PKG_ROOT, env.get("PYTHONPATH")) if x)})
            if m.get("api_key"):
                env["OPENAI_API_KEY"] = m["api_key"]
            if m["profile"] == "welllog-llm-grpo":                 # the profile's own name for the drivers; the server's on the wire
                if m.get("served"):
                    env["WELLLOGBENCH_SERVED_AS"] = m["served"]
                cmd += ["--select-reasoning-effort", m.get("select_effort") or "low"]   # feature selection thinks at this level
            elif m.get("served"):
                cmd += ["--served-model-name", m["served"]]
            job.emit("phase", name="started", units=names if i["type"] == "multi" else i["formations"])
            with open(job.folder / "run.log", "w") as log:
                job.proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                offset = 0
                while True:
                    done = job.proc.poll() is not None
                    offset = self._read_trace(job, trace, offset)
                    if done:
                        break
                    if job.stop:
                        try:
                            os.killpg(job.proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    time.sleep(0.2)
            if job.stop:
                raise InterruptedError
            self._finish(job, name)
        except InterruptedError:
            job.status = "stopped"
        except Exception as exc:  # noqa: BLE001
            job.status, job.error = "error", str(exc) if isinstance(exc, P.InputError) else f"{type(exc).__name__}: {exc}"
        finally:
            job.finished = time.time()
            job.emit("phase", name="finished", status=job.status)
            try:
                job.save()
            except OSError:
                pass

    @staticmethod
    def classify(messages: list) -> dict:
        """What a model call is, from its prompt: a feature selection (with the keys it was offered), the stage-1
        analysis of one well or formation of a multi-well or cross-formation question, the stage-2 synthesis of those
        analyses, else the answer of a single-formation question."""
        system = messages[0]["content"] if messages else ""
        user = messages[-1]["content"] if messages else ""
        m = SELECT_RE.search(system)
        if m:
            block = KEYS_RE.search(user + "\n\n")
            keys = [k.strip()[2:].strip() for k in (block.group(1).splitlines() if block else []) if k.strip().startswith("- ")]
            return {"stage": "select", "section": m.group(1), "available": keys}
        m = UNIT_RE.search(user[:600])
        if m:
            return {"stage": "unit", "unit_kind": m.group(1), "unit": m.group(2)}
        if SYNTH_RE.search(user[:1500]):
            return {"stage": "synthesis"}
        return {"stage": "answer"}

    def _read_trace(self, job: Job, path: Path, offset: int) -> int:
        """Pass the trace's new lines on as the question's events (a call's messages stay in the file: sizes only)."""
        if not path.exists():
            return offset
        with open(path, "rb") as fh:
            fh.seek(offset)
            data = fh.read()
        whole = data.rfind(b"\n") + 1
        for raw in data[:whole].splitlines():
            try:
                e = json.loads(raw)
            except ValueError:
                continue
            ident = (e.get("pid"), e.get("n"))
            if e["kind"] == "call":
                job.calls[ident] = c = len(job.calls) + 1
                msgs = e.get("messages") or []
                job.emit("call", call=c, model=e.get("served_as") or e.get("model"), **self.classify(msgs),
                         system_chars=len(msgs[0]["content"]) if msgs else 0, user_chars=len(msgs[-1]["content"]) if msgs else 0)
            elif ident in job.calls and e["kind"] == "delta":
                job.emit("delta", call=job.calls[ident], content=e.get("content") or "", reasoning=e.get("reasoning") or "")
            elif ident in job.calls and e["kind"] == "reply":
                c = job.calls[ident]
                stage = next((x for x in job.events if x["kind"] == "call" and x["call"] == c), {})
                out = {"call": c, "finish_reason": e.get("finish_reason"), "usage": e.get("usage") or {}, "seconds": e.get("seconds"),
                       "reasoning": e.get("reasoning") or "", "content": e.get("content") or "", "error": e.get("error") or ""}
                if stage.get("stage") == "select":
                    out["selected"] = _keys(e.get("content") or "")
                job.emit("reply", **out)
        return offset + whole

    def _finish(self, job: Job, name: str) -> None:
        """The run's own outcome: the answer the command collected (answers.jsonl) and the driver's record of it."""
        from ..answers import read
        from ..infer import driver_records
        run = job.folder / "run"
        rows = read(str(run / "answers.jsonl")) if (run / "answers.jsonl").exists() else []
        row = next((r for r in rows if B.norm(r.get("question", "")) == B.norm(job.inputs["question"])), None)
        rec = driver_records(str(run)).get(B.norm(job.inputs["question"])) or {}
        keys = rec.get("selected_keys") or {}
        if not keys:
            for audit in run.glob("audit/*/selection_audit.jsonl"):
                for line in open(audit):
                    try:
                        a = json.loads(line)
                    except ValueError:
                        continue
                    if B.norm(a.get("question", "")) == B.norm(job.inputs["question"]):
                        keys = {"statistics": a.get("statistics_keys") or [], "analysis_summary": a.get("analysis_summary_keys") or []}
        job.record = {"status": (row or {}).get("status"), "main_category": rec.get("main_category"),
                      "sub_category": rec.get("sub_category"), "selected_keys": keys,
                      "returncode": job.proc.returncode if job.proc else None}
        job.answer = str((row or {}).get("answer") or (row or {}).get("answer_raw") or "")
        if job.answer:
            job.status = "done"
        else:
            tail = ""
            try:
                tail = (job.folder / "run.log").read_text()[-600:]
            except OSError:
                pass
            job.status, job.error = "error", "No answer came back. The end of the run's log: " + tail.strip()

    def job(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if not job:
            raise KeyError(job_id)
        return job

    def prompt(self, job_id: str, call: int) -> dict:
        """A model call's messages in full: the call-th call of the question's trace (calls are numbered in the order
        the trace records them)."""
        path = self.job(job_id).folder / "events.jsonl"
        if not path.exists():
            raise KeyError(call)
        n = 0
        for raw in open(path, encoding="utf-8"):
            try:
                e = json.loads(raw)
            except ValueError:
                continue
            if e.get("kind") == "call":
                n += 1
                if n == call:
                    return {"call": call, "messages": e.get("messages") or [], "params": e.get("params") or {},
                            "model": e.get("served_as") or e.get("model")}
        raise KeyError(call)

    def questions(self) -> list:
        out = [{"id": j.id, "status": j.status, "question": j.inputs["question"], "type": j.inputs["type"],
                "category": j.inputs["category"], "formations": j.inputs.get("formations") or [],
                "well_names": j.inputs.get("well_names") or [], "elapsed": round((j.finished or time.time()) - j.created, 1)}
               for j in self.jobs.values()]
        return sorted(out, key=lambda r: r["id"], reverse=True)


def _keys(text: str) -> list:
    """The key paths a selection reply names: its JSON array (the text after any reasoning)."""
    text = R.split(text)[0]
    m = re.search(r"\[.*\]", text, re.S)
    try:
        return [str(k) for k in json.loads(m.group(0))] if m else []
    except ValueError:
        return re.findall(r'"([^"\n]+)"', m.group(0)) if m else []


class Handler(BaseHTTPRequestHandler):
    server_version = "WellLogBenchUI"
    app: App = None
    loopback = True
    allow_hosts: frozenset = frozenset()

    def _refused(self, method: str, path: str):
        """Why an API request is refused, or None: another site's page cannot use this server through the user's
        browser (a request from another origin, or a POST that is not the page's own), and a server on a loopback
        address answers its own host names only."""
        host = (self.headers.get("Host") or "").strip().lower()
        name = urlparse("//" + host).hostname or ""
        if self.loopback and name not in LOOPBACK | self.allow_hosts:
            return (f"WHAT: a request for host {host!r}. WHY: this server listens on a loopback address and answers its own "
                    "host names only. FIX: open http://localhost:PORT, or start it with --allow-host NAME.")
        origin = self.headers.get("Origin")
        if origin is not None and (origin == "null" or (urlparse(origin).netloc or "").lower() != host):
            return f"WHAT: a request from another site ({origin}). FIX: use the page this server serves."
        if method == "POST":
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json" and not (path == "/api/upload" and self.headers.get("X-Filename") is not None):
                return "WHAT: a request the page does not send. FIX: use the page this server serves."
        return None

    def log_message(self, fmt, *args):
        if self.path.split("?")[0] in ("/", "/index.html"):
            sys.stderr.write(f"{self.log_date_time_string()} {self.client_address[0]} {fmt % args}\n")

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, default=str).encode(), "application/json")

    def _body(self, limit: int) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            raise P.InputError(f"WHAT: the upload is {n / 2 ** 20:.0f} MB. FIX: keep it under {limit // 2 ** 20} MB.")
        return self.rfile.read(n) if n else b""

    def _payload(self) -> dict:
        try:
            return json.loads(self._body(MAX_JSON) or b"{}")
        except ValueError:
            raise P.InputError("WHAT: the request is not JSON. FIX: send the page's form.") from None

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def _route(self, method: str) -> None:
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        parts = [p for p in url.path.split("/") if p]
        app = self.app
        num = lambda k: float(q[k]) if q.get(k) not in (None, "") else None      # noqa: E731
        try:
            if method == "GET" and url.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            if method == "GET" and len(parts) == 2 and parts[0] == "img":
                f = (STATIC / "img" / parts[1]).resolve()
                kind = CONTENT_TYPES.get(f.suffix.lower())
                if kind is None or f.parent != (STATIC / "img").resolve() or not f.is_file():
                    return self._json({"error": "not found"}, 404)
                return self._send(200, f.read_bytes(), kind)
            if not parts or parts[0] != "api":
                return self._json({"error": "not found"}, 404)
            why = self._refused(method, url.path)
            if why:
                return self._json({"error": why}, 403)
            what, arg, sub = (parts + ["", "", ""])[1:4]
            if method == "GET" and what == "config":
                return self._json(app.config())
            if method == "GET" and what == "samples":
                return self._json(app.samples())
            if method == "GET" and what == "las":
                return self._json(P.las_info(q.get("path")))
            if method == "GET" and what == "settings":
                from . import settings as S
                P.pp()
                return self._json(S.schema())
            if method == "POST" and what == "upload":
                kind = q.get("kind", "las")
                if kind not in UPLOAD_KINDS:
                    raise P.InputError(f"WHAT: upload kind {kind!r}. FIX: one of {', '.join(UPLOAD_KINDS)}.")
                path = app.upload(kind, self.headers.get("X-Filename") or "", self._body(MAX_UPLOAD))
                return self._json(P.las_info(path) if kind == "las" else {"path": path, "file": os.path.basename(path)})
            if method == "GET" and what == "formats":
                return self._json(P.formats())
            if method == "GET" and what == "template":
                path = P.template(q.get("kind") or "")
                name = os.path.basename(path)
                self.send_response(200)
                body = Path(path).read_bytes()
                for k, v in (("Content-Type", "text/csv; charset=utf-8"), ("Content-Length", str(len(body))),
                             ("Content-Disposition", f'attachment; filename="{name}"'), ("Cache-Control", "no-store")):
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
                return None
            if method == "POST" and what == "check":
                body = self._payload()
                return self._json(P.check(str(body.get("kind") or ""), body.get("path"), body.get("las")))
            if method == "GET" and what == "conversations":
                return self._json(app.conversations())
            if what == "conversation":
                if method == "POST" and not arg:
                    return self._json(app.new_conversation())
                if method == "GET" and arg:
                    return self._json(app.conversation(arg))
                if method == "POST" and arg:
                    return self._json(app.conversation_update(arg, self._payload()))
            if method == "POST" and what == "preview":
                return self._json(app.preview(self._payload()))
            if what == "well":
                if method == "POST" and not arg:
                    return self._json(app.add_well(self._payload()))
                if method == "GET" and arg and not sub:
                    return self._json(app.well_view(arg))
                if method == "GET" and sub == "logview":
                    return self._json(app.logview(arg))
                if method == "GET" and sub == "logdata":
                    if num("top") is None or num("base") is None:
                        raise P.InputError("WHAT: no depth window. FIX: give top and base.")
                    names = [c for c in (q.get("curves") or "").split(",") if c]
                    return self._json(app.logdata(arg, num("top"), num("base"), names, int(float(q.get("points") or 1500))))
                if method == "GET" and sub == "figure":
                    path, _ = app.figure(arg, num("top"), num("base"))
                    return self._send(200, Path(path).read_bytes(), "image/png")
                if method == "GET" and sub == "figure.json":
                    return self._json(app.figure(arg, num("top"), num("base"))[1])
                if method == "GET" and sub == "groups":
                    w = app.well(arg)
                    if not w.get("ctx"):
                        return self._json([])
                    folder = next(iter(w["ctx"]["meta"]["wells"]))
                    return self._json(P.groups(w["ctx"], folder, q.get("formation") or "", q.get("category") or "porosity"))
                if method == "GET" and sub == "context":
                    w = app.well(arg)
                    if not w.get("ctx"):
                        raise P.InputError("WHAT: the well's contexts are not written yet. FIX: wait for them.")
                    folder = next(iter(w["ctx"]["meta"]["wells"]))
                    return self._json(P.document(w["ctx"], folder, q.get("formation") or "", q.get("category") or "porosity",
                                                 q.get("file") or ""))
            if method == "GET" and what == "categories":
                from .. import wells as W
                return self._json([{"main": m, "sub": s, "examples": ex[:3]}
                                   for m, s, ex in W.categories(q.get("type") or "single", q.get("category") or "porosity")])
            if method == "POST" and what == "ask":
                return self._json(app.ask(self._payload()))
            if method == "GET" and what == "job" and sub == "prompt":
                return self._json(app.prompt(arg, int(q.get("call") or 0)))
            if method == "GET" and what == "job":
                return self._json(app.job(arg).view(int(q.get("since") or 0)))
            if method == "POST" and what == "stop":
                job = app.job(arg)
                job.stop = True
                return self._json({"id": job.id, "status": "stopping"})
            if method == "GET" and what == "questions":
                return self._json(app.questions())
            if what == "model":
                if method == "GET":
                    return self._json(app.model_view())
                body = self._payload()
                if arg == "check":
                    return self._json(app.check_model(body.get("endpoint") or app.model["endpoint"], body.get("api_key") or app.model.get("api_key", "")))
                return self._json(app.set_model(body))
            return self._json({"error": "not found"}, 404)
        except P.InputError as exc:
            return self._json({"error": str(exc)}, 400)
        except KeyError as exc:
            return self._json({"error": f"not found: {exc}"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            return None
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def serve(host: str = "127.0.0.1", port: int = 7870, runs: str = "./welllogbench-ui-runs", model: dict = None,
          allow_hosts=(), open_browser: bool = False) -> None:
    app = App(runs, model)
    handler = type("BoundHandler", (Handler,), {"app": app, "loopback": host in LOOPBACK,
                                                "allow_hosts": frozenset(h.lower() for h in allow_hosts)})
    httpd = ThreadingHTTPServer((host, port), handler)
    httpd.daemon_threads = True
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    print(f"WellLogLLM page on http://{shown}:{port}\n  runs: {app.runs}\n  model: "
          f"{app.model['endpoint'] or 'none connected yet: open Model (bottom left) in the page'}", flush=True)
    if host not in LOOPBACK:
        print("  listening beyond this computer: anyone who can reach the port can ask questions and read the files "
              "this server can read", flush=True)
    if open_browser:
        import webbrowser
        threading.Timer(0.6, lambda: webbrowser.open(f"http://{shown}:{port}")).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
