"""Your own wells: Petrophys contexts from raw logs, your questions, and the benchmark's answering pipeline.

A *data root* of your own wells has the benchmark's layout, under a basin name of your choice:

  <root>/contexts/<name>/{single_formation,multi_well,cross_formation}/<category>/<well>/...   (Petrophys, from your logs)
  <root>/benchmark/aligned_<name>/basin.json                                                    (depth unit, wells, formations)
  <root>/benchmark/aligned_<name>/qa_pairs_eval_<name>/qa_pairs_<type>/*.json                   (your questions)

so every profile answers your questions exactly as it answers the benchmark's: the same prompt builders (the post-trained
builder for welllog-llm-grpo, the benchmark builders for full-context and dfs), the same Dynamic Feature Selection and the
same two-stage multi-well / cross-formation pipeline.

  welllogbench wells context LOGS --out ROOT [--name NAME] [--formations TOPS] [--lithology LITHO] [--setting rw=0.07]
  welllogbench wells add --data ROOT --category porosity --well W --formation F --question "..."
  welllogbench wells ask --data ROOT --category porosity --well W --formation F --question "..." \\
      --profile welllog-llm-grpo --endpoint http://localhost:8000/v1 --run-dir runs/my-wells
  welllogbench run --data ROOT --profile ... --mode infer --run-dir ...      # every question of the root

How the contexts are made: Petrophys interprets each well (`petrophys.export_context(..., layout="package")`) and writes one
JSON per category, well, formation and lithology group, the benchmark's single-formation contexts. The multi-well and
cross-formation contexts of a formation are its lithology-group documents in depth order, the rule the benchmark's own
multi-well and cross-formation contexts follow.
"""
import ast
import glob
import importlib.util
import json
import os
import re
import shutil
import tempfile
import time
from difflib import get_close_matches

from . import benchmark as B
from .infer import log

TYPE_FILE = {"single": "single_form_{c}_qa_pairs.json", "multi": "multiwell_{c}_qa_pairs.json",
             "cross": "cross_form_{c}_qa_pairs.json"}
TYPE_ID = {"single": "single_form", "multi": "multi_well", "cross": "cross_form"}
CONTEXT_KIND = {"single": "single_formation", "multi": "multi_well", "cross": "cross_formation"}
# Each driver's category map: (module path under engines/posttrained_grpo, variable per category)
CATEGORY_MAPS = {
    "single": ("single_formation/category_map.py", {
        "porosity": "porosity_categories", "permeability": "permeability_categories", "saturation": "saturation_categories",
        "lithology": "lithology_advanced_categories", "numerical": "numerical_statistical_categories",
        "hydrocarbon": "hydrocarbon_categories"}),
    "multi": ("multi_well/category_map_multiwell.py", {
        "porosity": "porosity_multi_well_categories", "permeability": "permeability_multi_well_categories",
        "saturation": "saturation_multi_well_categories", "lithology": "lithology_multi_well_categories",
        "numerical": "numerical_statistical_multi_well_categories", "hydrocarbon": "hydrocarbon_multi_well_categories"}),
    "cross": ("cross_formation/category_map_cross.py", {
        "porosity": "porosity_cross_form_categories", "permeability": "permeability_cross_form_categories",
        "saturation": "saturation_cross_form_categories", "lithology": "lithology_cross_form_categories",
        "numerical": "numerical_statistical_cross_form_categories", "hydrocarbon": "hydrocarbon_cross_form_categories"}),
}
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


# ------------------------------------------------------------------ contexts
def _start_depth(doc) -> float:
    info = (doc.get("analysis_results") or {}).get("lithology_group_info") or {}
    try:
        return float(info.get("start_depth"))
    except (TypeError, ValueError):
        return float("inf")


def _doc_unit(doc):
    for part in (doc.get("formation_info") or {}, (doc.get("analysis_results") or {}).get("lithology_group_info") or {}):
        if part.get("depth_unit"):
            return str(part["depth_unit"])
    return None


def _one_formation_name(single):
    """Give every formation one name: its folder's. Petrophys names a formation's folder safely for every file system
    (a tops name 'BRENT GP.' becomes the folder 'BRENT GP') but keeps the tops name in the documents and file names; the
    prompt builders find a formation's lithology groups by its name, so the three must agree, as in the benchmark.
    Returns {name in the documents: folder name} of the names changed."""
    renamed = {}
    for fdir in glob.glob(os.path.join(single, "*", "*", "*")):
        fm = os.path.basename(fdir)
        for path in glob.glob(os.path.join(fdir, "*.json")):
            doc = json.load(open(path))
            info, res = doc.get("formation_info") or {}, doc.get("analysis_results") or {}
            old = info.get("name") or res.get("formation_name")
            if not old or old == fm:
                continue
            renamed[old] = fm
            info["name"] = fm
            if res.get("formation_name") == old:
                res["formation_name"] = fm
            with open(path, "w") as fh:
                json.dump(doc, fh, indent=1)
            base = os.path.basename(path)
            if base.startswith(old + "_"):
                os.replace(path, os.path.join(fdir, fm + base[len(old):]))
    return renamed


def build(logs, out, name="mywells", formations=None, lithology=None, lithology_codes=None, zones=None, settings=None,
          pattern=None, recursive=False, well_names=None, reader_options=None, tops_rank=None, lithology_domain=None,
          min_thickness=None, depth_unit=None):
    """Interpret the wells in `logs` (a file or a folder) with Petrophys and write the data root `out` for basin `name`.
    Returns basin.json's content."""
    try:
        import petrophys as pp
    except ImportError:
        raise SystemExit("welllogbench wells needs Petrophys: pip install 'welllogbench[wells]' (or pip install petrophys)")
    if not NAME_RE.match(name) or name in B.BASINS:
        raise SystemExit(f"--name {name!r}: lower-case letters, digits, '-' and '_', and not one of the benchmark's basins "
                         f"({', '.join(B.BASINS)})")
    ctx_root = os.path.join(out, "contexts", name)
    bench = os.path.join(out, "benchmark", f"aligned_{name}")
    if os.path.exists(ctx_root):
        raise SystemExit(f"{ctx_root} exists: choose another --name or --out (a basin is written once)")
    logs = os.path.abspath(logs)
    if not os.path.exists(logs):
        raise SystemExit(f"{logs} not found")
    os.makedirs(out, exist_ok=True)
    work = tempfile.mkdtemp(prefix=f".petrophys_{name}_", dir=out)
    try:
        if os.path.isfile(logs):                                 # one file: a folder holding a link to it
            folder = os.path.join(work, "logs")
            os.makedirs(folder)
            os.symlink(logs, os.path.join(folder, os.path.basename(logs)))
            pattern = pattern or f"*{os.path.splitext(logs)[1] or '.las'}"
        else:
            folder = logs
        options = {k: v for k, v in dict(formations=formations, lithology=lithology, lithology_codes=lithology_codes,
                                         zones=zones, pattern=pattern, recursive=recursive or None, well_names=well_names,
                                         reader_options=reader_options, tops_rank=tops_rank,
                                         lithology_domain=lithology_domain, min_thickness=min_thickness).items()
                   if v is not None}
        options.update(settings or {})
        pkg = os.path.join(work, "package")
        log(f"Petrophys {getattr(pp, '__version__', '?')}: interpreting {logs}")
        records = pp.export_context(folder, pkg, layout="package", **options)
        field = lambda r, k: r.get(k) if isinstance(r, dict) else getattr(r, k, None)       # noqa: E731
        bad = [r for r in records if not field(r, "success")]
        for r in bad[:5]:
            log(f"Petrophys could not export {field(r, 'source_file')}: {'; '.join(map(str, field(r, 'errors') or []))[:300]}")
        if not os.path.isdir(pkg) or not glob.glob(os.path.join(pkg, "*", "*", "*", "*.json")):
            raise SystemExit("Petrophys wrote no context: check the log files, --pattern and the formation tops")
        single = os.path.join(ctx_root, "single_formation")
        os.makedirs(single)
        for entry in sorted(os.listdir(pkg)):
            src = os.path.join(pkg, entry)
            shutil.move(src, os.path.join(ctx_root if entry.endswith(".json") else single, entry))
    finally:
        shutil.rmtree(work, ignore_errors=True)
    renamed = _one_formation_name(single)
    if renamed:
        log(f"formation names as their folders: {', '.join(f'{a!r} -> {b!r}' for a, b in sorted(renamed.items()))}")
    wells, units = {}, set()
    for fdir in sorted(glob.glob(os.path.join(single, "*", "*", "*"))):
        if not os.path.isdir(fdir):
            continue
        cat, well, fm = fdir.split(os.sep)[-3:]
        docs = sorted((json.load(open(f)) for f in glob.glob(os.path.join(fdir, "*.json"))), key=_start_depth)
        if not docs:
            continue
        units.update(u for u in map(_doc_unit, docs) if u)
        for kind in ("multi_well", "cross_formation"):             # a formation's groups in depth order
            dst = os.path.join(ctx_root, kind, cat, well, f"{fm}.json")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "w") as fh:
                json.dump(docs, fh, indent=1)
        info = docs[0].get("formation_info") or {}
        wells.setdefault(well, {})[fm] = {k: info.get(k) for k in ("min_depth", "max_depth", "thickness")}
    unit = depth_unit or (units.pop() if len(units) == 1 else None)
    if not unit:
        raise SystemExit(f"the wells are in different depth units ({', '.join(sorted(units)) or 'none recorded'}): write "
                         "them to separate data roots, or pass --depth-unit")
    meta = {"name": name, "depth_unit": unit, "wells": wells, "created": time.strftime("%F %T"),
            "petrophys": getattr(pp, "__version__", None), "source": logs,
            "settings": {k: v for k, v in (settings or {}).items()}}
    os.makedirs(bench, exist_ok=True)
    with open(os.path.join(bench, "basin.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)
    for t in B.TYPE_DIR.values():
        os.makedirs(os.path.join(bench, f"qa_pairs_eval_{name}", t), exist_ok=True)
    td3 = B.td3_assets()                                           # the post-trained prompt templates (welllog-llm-grpo)
    if td3:
        os.makedirs(os.path.join(out, "assets"), exist_ok=True)
        shutil.copy(td3, os.path.join(out, "assets", B.TD3_ASSETS))
    else:
        log("the post-trained prompt templates were not found (welllogbench download): welllog-llm-grpo will need them")
    n = sum(len(v) for v in wells.values())
    log(f"{name}: {len(wells)} well(s), {n} formation(s), depth in {unit} -> {os.path.abspath(out)}")
    return meta


# ------------------------------------------------------------------ questions
def _maps(typ):
    path, names = CATEGORY_MAPS[typ]
    spec = importlib.util.spec_from_file_location(f"wlb_catmap_{typ}", os.path.join(
        os.path.dirname(__file__), "engines", "posttrained_grpo", path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {cat: getattr(mod, var) for cat, var in names.items()}


def _words(text):
    return {w for w in re.findall(r"[a-z]+", str(text).lower()) if len(w) > 2}


def categories(typ, category):
    """[(main_category, sub_category, example questions)] of a question type and category, as the drivers' category maps
    list them."""
    out = []
    for main, spec in _maps(typ)[category].items():
        subs = spec.get("subcategories", {}) if isinstance(spec, dict) else {}
        for sub, desc in subs.items():
            examples = desc.get("example_question_style", []) if isinstance(desc, dict) else []
            out.append((main, sub, [" ".join(str(e).split()) for e in examples]))
    return out


def pick_category(typ, category, question, sub_category=None):
    """(main, sub) for a question: the given sub-category, else the one whose name and example questions share the most
    words with the question (the first listed on a tie)."""
    opts = categories(typ, category)
    if sub_category:
        hit = [o for o in opts if o[1].lower() == sub_category.strip().lower()]
        if not hit:
            raise SystemExit(f"--sub-category {sub_category!r} is not a {typ} {category} sub-category; choose one of: "
                             + ", ".join(o[1] for o in opts))
        return hit[0][:2]
    q = _words(question) - {"formation", "formation_name", "well", "what", "the", "and", "how", "does", "across"}
    best = max(opts, key=lambda o: (2 * len(q & _words(o[1].replace("_", " "))) + len(q & _words(" ".join(o[2])))))
    return best[:2]


def _meta(root, name):
    p = os.path.join(root, "benchmark", f"aligned_{name}", "basin.json")
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found: build the data root first (welllogbench wells context)")
    return json.load(open(p))


def _check(meta, root, name, category, wells, formations):
    ctx = os.path.join(root, "contexts", name, "single_formation", category)
    for w in wells:
        if w not in meta["wells"]:
            close = get_close_matches(w, list(meta["wells"]), n=3)
            raise SystemExit(f"well {w!r} is not in {name} (wells: {', '.join(meta['wells'])})"
                             + (f"; did you mean {', '.join(close)}?" if close else ""))
        for f in formations.get(w, []):
            if not os.path.isdir(os.path.join(ctx, w, f)):
                have = sorted(os.listdir(os.path.join(ctx, w))) if os.path.isdir(os.path.join(ctx, w)) else []
                close = get_close_matches(f, have, n=3, cutoff=0.4)
                raise SystemExit(f"formation {f!r} has no {category} context in well {w} (formations: {', '.join(have)})"
                                 + (f"; did you mean {', '.join(close)}?" if close else ""))


def _block(meta, well, fm):
    d = meta["wells"][well][fm]
    return f"name: {fm},  min_depth: {d['min_depth']},  max_depth: {d['max_depth']},  thickness: {d['thickness']}"


def record(meta, root, name, row):
    """One question as the benchmark's QA record of its type (validated against the data root)."""
    typ = row.get("type", "single")
    cat = row.get("category")
    if typ not in TYPE_FILE:
        raise SystemExit(f"type {typ!r}: single, multi or cross")
    if cat not in B.CATEGORIES:
        raise SystemExit(f"category {cat!r}: one of {', '.join(B.CATEGORIES)}")
    q = " ".join(str(row.get("question", "")).split())
    if not q:
        raise SystemExit("a question is required")
    if typ == "single":
        wells, fms = [row["well"]], {row["well"]: [row["formation"]]}
    elif typ == "multi":
        wells = list(row["wells"])
        fms = {w: [row["formation"]] for w in wells}
        if len(wells) < 2:
            raise SystemExit("a multi-well question needs two or more wells (--wells)")
    else:
        wells, fms = [row["well"]], {row["well"]: list(row["formations"])}
        if len(fms[row["well"]]) < 2:
            raise SystemExit("a cross-formation question needs two or more formations (--formations)")
    _check(meta, root, name, cat, wells, fms)
    main, sub = pick_category(typ, cat, q, row.get("sub_category"))
    if typ == "single":
        well_field, blocks = wells[0], _block(meta, wells[0], fms[wells[0]][0])
    elif typ == "multi":
        well_field, blocks = repr(wells), "\n\n".join(_block(meta, w, fms[w][0]) for w in wells)
    else:                                                           # formations in depth order
        ordered = sorted(fms[wells[0]], key=lambda f: float(meta["wells"][wells[0]][f]["min_depth"] or 0))
        well_field, blocks = wells[0], "\n\n".join(_block(meta, wells[0], f) for f in ordered)
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(wells + sum(fms.values(), [])))[:120]
    rec = {"qa_id": f"{TYPE_ID[typ]}_{cat}_{tag}_{time.strftime('%Y%m%d%H%M%S')}", "question": q, "well_name": well_field,
           "formation_info": blocks, "main_category": main, "sub_category": sub, "source_category": cat}
    if row.get("reference_answer"):
        rec["reference_answer"] = row["reference_answer"]
    return typ, cat, rec


def add(root, name, rows):
    """Add questions to the data root (a question already there is kept once). Returns the added records."""
    meta = _meta(root, name)
    qdir = os.path.join(root, "benchmark", f"aligned_{name}", f"qa_pairs_eval_{name}")
    added = []
    for row in rows:
        typ, cat, rec = record(meta, root, name, row)
        path = os.path.join(qdir, B.TYPE_DIR[typ], TYPE_FILE[typ].format(c=cat))
        recs = json.load(open(path)) if os.path.exists(path) else []
        if any(B.norm(r.get("question", "")) == B.norm(rec["question"]) for r in recs):
            log(f"already in {name}: {rec['question'][:80]}")
            added.append(next(r for r in recs if B.norm(r.get("question", "")) == B.norm(rec["question"])))
            continue
        recs.append(rec)
        with open(path, "w") as fh:
            json.dump(recs, fh, indent=1)
        log(f"added {typ} {cat} ({rec['main_category']} / {rec['sub_category']}): {rec['question'][:80]}")
        added.append(rec)
    B.load.cache_clear()
    return added


def read_rows(path):
    """Questions from a JSONL or JSON file: one object per question (question, category, type, well/wells,
    formation/formations, optional sub_category and reference_answer)."""
    text = open(path).read().strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def summary(root, name):
    """basin.json and the questions of the data root, for `welllogbench wells list`."""
    meta = _meta(root, name)
    n = {t: 0 for t in B.TYPES}
    for t, d in B.TYPE_DIR.items():
        for f in glob.glob(os.path.join(root, "benchmark", f"aligned_{name}", f"qa_pairs_eval_{name}", d, "*.json")):
            n[t] += len(json.load(open(f)))
    return {"name": name, "depth_unit": meta["depth_unit"], "wells": {w: list(f) for w, f in meta["wells"].items()},
            "questions": n}


def names(root):
    """Basins of your own wells in a data root."""
    return sorted(d[len("aligned_"):] for d in os.listdir(os.path.join(root, "benchmark"))
                  if d.startswith("aligned_") and os.path.exists(os.path.join(root, "benchmark", d, "basin.json")))


def parse_setting(text):
    """NAME=VALUE (the value read as JSON, else as text), as petrophys-context --setting."""
    if "=" not in text:
        raise SystemExit(f"--setting {text!r}: NAME=VALUE")
    k, v = text.split("=", 1)
    try:
        return k.strip(), json.loads(v)
    except ValueError:
        try:
            return k.strip(), ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return k.strip(), v
