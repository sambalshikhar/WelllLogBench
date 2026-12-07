"""The Petrophys side of the page: the sample wells, a log file's header, an interpretation (`petrophys.interpret`)
and what the page shows of it (its formations, the steps Petrophys ran and skipped, its warnings, the settings it used,
and Petrophys's own log display of a depth window), and the well's context package (`welllogbench.wells.build`, the
contexts WellLogLLM answers from).

Nothing is computed here: Petrophys interprets, draws and writes the contexts; this module calls it and reads its
records. An interpretation is kept in memory (the last few) and a context package on disk, each under a key of its
inputs, so asking again about the same well costs nothing.
"""
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import warnings
from collections import OrderedDict

KEEP = 4                      # interpretations kept in memory
_pp_lock = threading.Lock()     # Petrophys works on one request at a time in this process (interpret, draw)
_interp_lock = threading.Lock()
_interps: "OrderedDict[str, dict]" = OrderedDict()


class InputError(ValueError):
    """Something in the inputs is wrong; the message says what and what to do."""


def pp():
    try:
        import matplotlib
        matplotlib.use("Agg")          # figures are written to files, never shown
        import petrophys
    except ImportError:
        raise InputError("WHAT: Petrophys is not installed. FIX: pip install 'welllogbench[wells]' (or pip install petrophys).") from None
    return petrophys


def _file(path, what: str) -> str:
    p = os.path.abspath(os.path.expanduser(str(path or "").strip()))
    if not str(path or "").strip() or not os.path.isfile(p):
        raise InputError(f"WHAT: no {what} at {path or '(no path given)'}. FIX: give the path of an existing file on this "
                         "computer, or upload it.")
    return p


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else round(v, 6)


# ------------------------------------------------------------------ sample wells
#: Tops tables the page ships for the sample wells Petrophys ships without one: examples/formations_<dataset>.csv,
#: one table per dataset with a `well` column.
EXAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples")


def _example_tops(group: str, name: str):
    """The page's own tops table for a sample dataset, when it has rows for this well."""
    path = os.path.join(EXAMPLES, f"formations_{group}.csv")
    if not os.path.exists(path):
        return None
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    with open(path, encoding="utf-8") as fh:
        next(fh, None)
        wells = {re.sub(r"[^a-z0-9]", "", line.split(",", 1)[0].lower()) for line in fh}
    return path if key in wells else None


def samples() -> list:
    """Petrophys's sample wells, by dataset: [{"name", "group", "las", "tops", "lithology"}] (tops, lithology: the
    sample's own formation tops and lithology intervals, where Petrophys ships them; else the page's tops table for
    the dataset, where it has the well)."""
    P = pp()
    paths = {}
    for name in P.list_samples():
        try:
            paths[name] = str(P.sample(name))
        except Exception:  # noqa: BLE001  (a sample Petrophys lists but cannot give is left out)
            continue
    out = []
    for name, path in paths.items():
        if os.path.splitext(path)[1].lower() != ".las":
            continue
        group = os.path.basename(os.path.dirname(path))
        tops = (paths.get(f"formations_{name}") or paths.get(f"{name}_formation_tops") or paths.get(f"formations_{group}")
                or _example_tops(group, name))
        out.append({"name": name, "group": group, "las": path, "tops": tops, "lithology": paths.get(f"lithology_{name}")})
    return sorted(out, key=lambda s: (s["group"], s["name"]))


def las_info(path) -> dict:
    """A log file's header, as Petrophys reads it: the well's name, its depth range, unit and step, and its curves."""
    P = pp()
    p = _file(path, "log file")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = P.read(p)
    except Exception as exc:  # noqa: BLE001
        raise InputError(f"WHAT: Petrophys could not read {os.path.basename(p)}: {exc}. FIX: give a LAS file (or a DLIS, "
                         "CSV or TSV file Petrophys reads).") from None
    curves = []
    for name in list(w.curves):
        c = w.get(name)
        curves.append({"name": str(name), "unit": str(getattr(c, "unit", "") or ""), "about": str(getattr(c, "description", "") or "")[:90]})
    return {"path": p, "file": os.path.basename(p), "well": str(w.name or os.path.splitext(os.path.basename(p))[0]),
            "unit": str(w.depth_unit or ""), "top": _num(w.start_depth), "base": _num(w.stop_depth), "step": _num(w.step),
            "samples": int(w.n_samples), "curves": curves}


# ------------------------------------------------------------------ an interpretation
def key_of(inputs: dict) -> str:
    """A key of the inputs an interpretation depends on: the files (path, size, time changed), the lithology choice and
    the settings."""
    def stamp(p):
        if not p:
            return None
        st = os.stat(p)
        return [os.path.abspath(p), st.st_size, int(st.st_mtime)]
    body = {"las": stamp(inputs.get("las")), "tops": stamp(inputs.get("tops")),
            "lithology": [inputs.get("lithology_kind") or "auto", stamp(inputs.get("lithology_file")) or inputs.get("lithology_value")],
            "codes": stamp(inputs.get("lithology_codes")), "settings": sorted((inputs.get("settings") or {}).items())}
    return hashlib.sha1(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:12]


def options(inputs: dict) -> dict:
    """The inputs as Petrophys takes them, for `petrophys.interpret` and `petrophys.export_context` alike:
    {"formations": the tops table, "lithology": a table of lithology intervals, "settings": the interpretation settings}.
    A lithology code curve and its codebook are settings (lithology_curve, lithology_codes), as is the rock domain
    (lithology_domain, given among the settings); a setting given by name is the one used."""
    out, extra = {}, {}
    if inputs.get("tops"):
        out["formations"] = _file(inputs["tops"], "tops file")
    kind = inputs.get("lithology_kind") or "auto"
    if kind == "intervals":
        out["lithology"] = _file(inputs.get("lithology_file"), "lithology intervals file")
    elif kind == "curve" and inputs.get("lithology_value"):
        extra["lithology_curve"] = str(inputs["lithology_value"])
        if inputs.get("lithology_codes"):
            extra["lithology_codes"] = _file(inputs["lithology_codes"], "lithology codebook")
    out["settings"] = {**extra, **(inputs.get("settings") or {})}
    return out


def interpret(inputs: dict) -> dict:
    """Interpret the well with Petrophys (kept under the inputs' key): {"key", "result", "seconds", "noted"} where
    `noted` are the warnings Petrophys raised while reading and interpreting."""
    from . import settings as S
    P = pp()
    las = _file(inputs.get("las"), "log file")
    bad = S.validate(inputs.get("settings") or {})
    if bad:
        raise InputError("WHAT: " + "; ".join(f"{k}: {v}" for k, v in bad.items()) + ". FIX: correct the setting, or reset it.")
    key = key_of({**inputs, "las": las})
    with _interp_lock:
        if key in _interps:
            _interps.move_to_end(key)
            return _interps[key]
    opts = options(inputs)
    t0 = time.time()
    try:
        with _pp_lock, warnings.catch_warnings(record=True) as noted:
            warnings.simplefilter("always")
            result = P.interpret(las, formations=opts.get("formations"), lithology=opts.get("lithology"), **opts["settings"])
    except InputError:
        raise
    except Exception as exc:  # noqa: BLE001  (Petrophys says what it could not use)
        raise InputError(f"WHAT: Petrophys could not interpret {os.path.basename(las)}: {exc}. FIX: check the log file, "
                         "the tops and lithology files and the settings.") from None
    if not hasattr(result, "well"):
        raise InputError(f"WHAT: {os.path.basename(las)} holds several wells. FIX: give one well's file.")
    interp = {"key": key, "result": result, "seconds": round(time.time() - t0, 2), "inputs": {**inputs, "las": las},
              "noted": list(dict.fromkeys(str(w.message) for w in noted))[:20]}
    with _interp_lock:
        _interps[key] = interp
        while len(_interps) > KEEP:
            _interps.popitem(last=False)
    return interp


def _simple(params: dict, limit: int = 14) -> dict:
    """A step's parameters the page lists: its plain values (a number, a word, a switch), the first few."""
    out = {}
    for k, v in (params or {}).items():
        if isinstance(v, bool) or isinstance(v, str) and len(v) <= 60:
            out[k] = v
        elif isinstance(v, (int, float)) and _num(v) is not None:
            out[k] = float(f"{v:.6g}") if isinstance(v, float) else v
        if len(out) >= limit:
            break
    return out


def summary(interp: dict) -> dict:
    """What the page shows of an interpretation: the well, its formations (Petrophys's formation summary), the steps
    Petrophys ran (method, the curves read and written, its decisions in its own words, its plain parameters), the steps
    it skipped with the reason, its warnings, and the settings it used."""
    from . import settings as S
    P = pp()
    r = interp["result"]
    w = r.well
    trace = r.to_trace_dict()
    try:
        own = r.summary() or {}
    except Exception:  # noqa: BLE001
        own = {}
    results = [{"curve": str(k), "unit": str(v.get("unit") or ""), **{x: _num(v.get(x)) for x in ("valid", "samples", "min", "p10", "median", "mean", "p90", "max")}}
               for k, v in (own.get("key_results") or {}).items() if isinstance(v, dict)]
    net = {k: _num(v) for k, v in (own.get("net_thickness") or {}).items() if k != "depth_unit"}
    formations = []
    try:
        fs = r.formation_summary()
        col = {c.lower(): c for c in fs.columns}
        pick = lambda row, *names: next((_num(row[col[n]]) for n in names if n in col), None)   # noqa: E731
        for _, row in fs.iterrows():
            formations.append({"name": str(row[col["formation"]]), "top": _num(row[col["top"]]), "base": _num(row[col["bottom"]]),
                               "gross": pick(row, f"gross ({w.depth_unit})", "gross (m)", "gross (ft)"),
                               "net_pay": pick(row, f"net pay ({w.depth_unit})", "net pay (m)", "net pay (ft)"),
                               "phie": pick(row, "avg phie"), "sw": pick(row, "avg sw"), "vcl": pick(row, "avg vcl"),
                               "samples": int(row[col["samples"]]) if "samples" in col else None})
    except Exception:  # noqa: BLE001  (a well without tops has no formation table)
        formations = []
    steps = [{"step": s.get("step"), "method": s.get("method"), "reads": list(s.get("input_curves") or []),
              "writes": list(s.get("output_curves") or []), "decisions": [str(d) for d in (s.get("decisions") or [])][:8],
              "parameters": _simple(s.get("parameters")), "message": str(s.get("message") or "")}
             for s in trace.get("steps") or []]
    measured = set(next((s["reads"] for s in steps if s["step"] == "normalization"), []))
    computed = sorted({c for s in steps for c in s["writes"]} - measured)
    context = next((s for s in steps if s["step"] == "input_context"), {})
    solve = next((s for s in steps if s["step"] == "lithology"), {})     # the mineral solve: it infers the lithology when none is given
    return {"key": interp["key"], "seconds": interp["seconds"], "petrophys": getattr(P, "__version__", ""),
            "well": {"name": str(w.name or ""), "unit": str(w.depth_unit or ""), "top": _num(w.start_depth),
                     "base": _num(w.stop_depth), "step": _num(w.step), "samples": int(w.n_samples),
                     "curves": len(list(w.curves)), "computed": computed},
            "status": str(trace.get("status") or ""), "domain": str(trace.get("lithology_domain") or ""),
            "matrix": str((own.get("resolved") or {}).get("matrix_type") or ""),
            "lithology": {**{k: context.get("parameters", {}).get(k) for k in ("selected_source", "vendor_curve", "requested_source",
                                                                              "vendor_available", "external_available")},
                          "method": str(solve.get("method") or ""), "note": (solve.get("decisions") or [""])[0],
                          "file": os.path.basename(str(interp["inputs"].get("lithology_file") or ""))},
            "formations": formations, "steps": steps, "results": results, "net": net,
            "skipped": {str(k): str(v) for k, v in (trace.get("specific_steps_skipped") or {}).items()},
            "warnings": [str(x) for x in (trace.get("warnings") or [])][:30], "noted": interp["noted"],
            "used": S.used(r)}


def figure(interp: dict, out_path: str, top=None, base=None) -> dict:
    """Petrophys's own log display of the interpreted well between two depths (`petrophys.plot`), written to `out_path`
    (PNG) once. Returns what the page says of it: the window, the tracks Petrophys drew with their curves."""
    P = pp()
    meta_path = out_path + ".json"
    if os.path.exists(out_path) and os.path.exists(meta_path):
        return json.load(open(meta_path))
    r = interp["result"]
    with _pp_lock:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            viewer = P.plot(r, **({"top": float(top)} if top is not None else {}), **({"bottom": float(base)} if base is not None else {}))
            try:
                os.makedirs(os.path.dirname(out_path), exist_ok=True)
                viewer.save(out_path)
                tracks = []
                for tr in getattr(viewer.template, "tracks", []) or []:
                    curves = [{"name": str(getattr(c, "curve_name", "") or ""), "label": str(getattr(c, "display_name", "") or ""),
                               "color": str(getattr(c, "color", "") or "")} for c in (getattr(tr, "curves", None) or [])]
                    if curves:
                        tracks.append({"title": str(getattr(tr, "display_name", "") or ""), "curves": curves})
                w, h = (viewer.fig.get_size_inches() * viewer.fig.dpi) if getattr(viewer, "fig", None) is not None else (0, 0)
            finally:
                viewer.close()
    meta = {"top": _num(top) if top is not None else _num(r.well.start_depth), "base": _num(base) if base is not None else _num(r.well.stop_depth),
            "unit": str(r.well.depth_unit or ""), "tracks": tracks, "width": int(w), "height": int(h)}
    with open(meta_path, "w") as fh:
        json.dump(meta, fh)
    return meta


# ------------------------------------------------------------------ the contexts
def context_command(inputs: dict, root: str, name: str, shown: bool = False) -> list:
    """`welllogbench wells context` for these inputs: the command that writes the well's context package. `shown`: the
    command as the page shows it, its files by name (a path on this computer is not the reader's)."""
    opts = options(inputs)
    file = os.path.basename if shown else str
    cmd = ["welllogbench", "wells", "context", file(inputs["las"]), "--out", "my_wells" if shown else root]
    if not shown:
        cmd += ["--name", name]
    for flag, key in (("--formations", "formations"), ("--lithology", "lithology")):
        if opts.get(key):
            cmd += [flag, file(str(opts[key]))]
    for k, v in sorted(opts["settings"].items()):
        cmd += ["--setting", f"{k}={json.dumps(file(v) if shown and k == 'lithology_codes' else v)}"]
    return cmd


def contexts(interp: dict, cache_dir: str) -> dict:
    """The well's context package as a data root of the benchmark's layout, kept under the interpretation's key. It is
    written by the repository's own command (`welllogbench wells context`, which has Petrophys interpret the well with
    the same inputs and write one document per category, formation and lithology group), run as its own process.
    Returns {"root", "name", "meta", "command"} (meta: basin.json; command: the command as you would type it)."""
    from .. import benchmark as B
    name = f"w{interp['key']}"
    root = os.path.join(cache_dir, name)
    meta_path = os.path.join(root, "benchmark", f"aligned_{name}", "basin.json")
    cmd = context_command(interp["inputs"], root, name)
    if not os.path.exists(meta_path):
        if os.path.exists(root):                                   # a build that was cut short: start again
            import shutil
            shutil.rmtree(root)
        env = dict(os.environ)
        env.update({"PYTHONPATH": os.pathsep.join(x for x in (B.PKG_ROOT, env.get("PYTHONPATH")) if x), "MPLBACKEND": "Agg",
                    "PYTHONWARNINGS": "ignore"})
        os.makedirs(cache_dir, exist_ok=True)
        log = os.path.join(cache_dir, f"{name}.log")
        with open(log, "w") as fh:
            done = subprocess.run([sys.executable, "-m", "welllogbench", *cmd[1:]], env=env, stdout=fh, stderr=subprocess.STDOUT)
        if done.returncode or not os.path.exists(meta_path):
            lines = [x.strip() for x in open(log, errors="replace").read().strip().splitlines() if x.strip()]
            reason = re.sub(r"^(\w+\.)*\w*(Error|Exception|Exit|Warning)\w*:\s*", "", lines[-1]) if lines else "no output"   # the reason, without its exception's name
            raise InputError(f"WHAT: the contexts could not be written: {reason[-500:].rstrip('.')}. "
                             "FIX: check the tops and lithology inputs.")
    shown = context_command(interp["inputs"], root, name, shown=True)
    return {"root": root, "name": name, "meta": json.load(open(meta_path)), "command": " ".join(shlex.quote(c) for c in shown)}


def groups(ctx: dict, well: str, formation: str, category: str) -> list:
    """The lithology groups of a formation in a category's context, in depth order: [{"file", "lithology", "top",
    "base", "thickness", "bytes", "statistics", "analysis"}] (statistics, analysis: how many keys each section holds)."""
    import glob
    folder = os.path.join(ctx["root"], "contexts", ctx["name"], "single_formation", category, well, formation)
    out = []
    for path in glob.glob(os.path.join(folder, "*.json")):
        doc = json.load(open(path))
        res = doc.get("analysis_results") or {}
        info = res.get("lithology_group_info") or {}
        out.append({"file": os.path.basename(path), "lithology": str(res.get("lithology") or res.get("lithology group") or ""),
                    "top": _num(info.get("start_depth")), "base": _num(info.get("end_depth")),
                    "thickness": _num(info.get("thickness")), "bytes": os.path.getsize(path),
                    "statistics": len(res.get("statistics") or {}), "analysis": len(res.get("analysis_summary") or {})})
    return sorted(out, key=lambda g: (g["top"] is None, g["top"] or 0))


def document(ctx: dict, well: str, formation: str, category: str, file: str) -> dict:
    """One context document (a lithology group of a formation, in a category), as Petrophys wrote it."""
    folder = os.path.realpath(os.path.join(ctx["root"], "contexts", ctx["name"], "single_formation", category, well, formation))
    path = os.path.realpath(os.path.join(folder, os.path.basename(file)))
    if os.path.dirname(path) != folder or not os.path.isfile(path):
        raise InputError("WHAT: no such context document. FIX: choose one of the formation's lithology groups.")
    return json.load(open(path))


# ------------------------------------------------------------------ the input tables' layouts
TEMPLATES = {"tops": "formation_tops_template", "lithology": "lithology_intervals_template", "codes": "lithology_codes_template"}


def template(kind: str) -> str:
    """The path of Petrophys's input template for a table (tops, lithology, codes)."""
    if kind not in TEMPLATES:
        raise InputError(f"WHAT: no template {kind!r}. FIX: one of {', '.join(TEMPLATES)}.")
    try:
        return str(pp().sample(TEMPLATES[kind]))
    except Exception as exc:  # noqa: BLE001
        raise InputError(f"WHAT: Petrophys has no {kind} template here ({exc}). FIX: update Petrophys.") from None


def formats() -> dict:
    """The layout of each input table, read from Petrophys's templates: {kind: {"file", "columns", "rows"}}."""
    import csv
    out = {}
    for kind in TEMPLATES:
        try:
            with open(template(kind), newline="") as fh:
                rows = [r for r in csv.reader(fh) if r]
        except (InputError, OSError):
            continue
        out[kind] = {"file": f"{TEMPLATES[kind]}.csv", "columns": rows[0], "rows": rows[1:4]}
    return out


# ------------------------------------------------------------------ checking what was uploaded
def _noted(noted) -> list:
    return list(dict.fromkeys(str(w.message) for w in noted))


def check(kind: str, path, las=None) -> dict:
    """Check an uploaded file with Petrophys before anything is interpreted: {"ok", "kind", "file", "problem" (Petrophys's
    words when the file cannot be used), "notes", and what was read}.

    las: the log file itself (its header, and the lithology log Petrophys would use, if the file has one).
    tops, lithology: the table read against the well (`petrophys.read_formations`, `read_lithology_intervals` with
    `well=`), so another well's rows, a depth that is no number, overlapping intervals and depths that miss the logged
    interval are all found here. codes: the codebook read."""
    P = pp()
    path = _file(path, {"las": "log file", "tops": "tops table", "lithology": "lithology table", "codes": "codebook"}.get(kind, "file"))
    out = {"kind": kind, "file": os.path.basename(path), "path": path, "ok": True, "problem": "", "notes": []}
    if kind == "las":
        out["info"] = las_info(path)
        try:                                                    # the lithology log Petrophys would take from this file
            interp = interpret({"las": path, "settings": {}})
            trace = interp["result"].to_trace_dict()
            ctx = next((s.get("parameters") or {} for s in trace.get("steps") or [] if s.get("step") == "input_context"), {})
            out["lithology_log"] = ctx.get("vendor_curve") if ctx.get("vendor_available") else None
        except InputError as exc:
            out.update(ok=False, problem=str(exc))
        return out
    if kind not in ("tops", "lithology", "codes"):
        raise InputError(f"WHAT: no check for {kind!r}. FIX: las, tops, lithology or codes.")
    if kind == "codes":
        try:
            table = P.io.read_lithology_codes(path)
        except Exception as exc:  # noqa: BLE001
            return {**out, "ok": False, "problem": str(exc)}
        rows = [[str(k), str(v)] for k, v in list(dict(table).items())]
        return {**out, "rows": len(rows), "table": {"columns": ["code", "lithology"], "rows": rows[:8]}}
    las = _file(las, "log file")
    try:
        with warnings.catch_warnings(record=True) as noted:
            warnings.simplefilter("always")
            well = P.read(las)
            table = (P.read_formations if kind == "tops" else P.io.read_lithology_intervals)(path, well=well)
    except Exception as exc:  # noqa: BLE001  (Petrophys says which row or column it cannot use)
        return {**out, "ok": False, "problem": str(exc)}
    report = (getattr(table, "attrs", None) or {}).get("import_report") or {}
    lo, hi, unit = float(well.start_depth), float(well.stop_depth), str(well.depth_unit or "")
    out.update(rows=int(len(table)), unit=unit, logged=[_num(lo), _num(hi)],
               mapping={str(k): str(v) for k, v in (report.get("column_mapping") or {}).items() if str(k) != str(v)},
               notes=[n for n in _noted(noted) + [str(x) for x in report.get("diagnostics") or []]
                      if "depth_reference" not in n and "datum" not in n])
    if kind == "tops":
        rows = [{"name": str(r["formation_name"]), "top": _num(r["top_depth"]), "base": _num(r.get("bottom_depth"))} for _, r in table.iterrows()]
        inside = [r for r in rows if r["top"] is not None and lo <= r["top"] <= hi]
        out.update(formations=rows, inside=len(inside))
        if not inside:
            miss = next((n for n in out["notes"] if "overlaps the logged interval" in n), "")
            out.update(ok=False, problem=miss or f"None of the {len(rows)} formation tops lies in the logged interval "
                                                 f"{lo:g} to {hi:g} {unit}.")
        return out
    span = max(hi - lo, 1e-9)
    rows = [{"lithology": str(r["lithology"]), "top": _num(r["top"]), "base": _num(r["bottom"])} for _, r in table.iterrows()]
    covered = sum(max(0.0, min(hi, r["base"]) - max(lo, r["top"])) for r in rows if r["top"] is not None and r["base"] is not None)
    unknown = []
    try:
        from petrophys.interpretation.lithology.labels import lithology_group_for_label
        unknown = sorted({r["lithology"] for r in rows if lithology_group_for_label(r["lithology"]) is None})
    except Exception:  # noqa: BLE001  (the names are then checked when the well is interpreted)
        pass
    out.update(intervals=rows[:400], covered=round(100.0 * covered / span, 1), unknown=unknown,
               rocks=sorted({r["lithology"] for r in rows}))
    if covered <= 0:
        miss = next((n for n in out["notes"] if "overlaps the logged interval" in n), "")
        out.update(ok=False, problem=miss or f"None of the {len(rows)} intervals lies in the logged interval {lo:g} to {hi:g} {unit}.")
    return out
