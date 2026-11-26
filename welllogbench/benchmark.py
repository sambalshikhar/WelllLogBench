"""Benchmark access: questions, reference answers, categories, multi/cross units and the public/private split.

Layout (data/benchmark): aligned_<basin>/qa_pairs_eval_<basin>[_aligned]/qa_pairs_{single_formation,multi_well,cross_formation}/*.json
Each file is a JSON list of QA records. Public (public60) records carry the expert reference answer in `reference_answer`;
private (private40) records have no reference (held out for the leaderboard on welllogbench.com).

A data root may also hold your own wells (`welllogbench wells`): a basin of any other name, with its contexts under
contexts/<name>/ and its questions under benchmark/aligned_<name>/, and its depth unit in benchmark/aligned_<name>/basin.json.
"""
import ast
import csv
import glob
import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("WELLLOGBENCH_DATA", os.path.join(PKG_ROOT, "data"))
BENCH = os.path.join(DATA, "benchmark")
CONTEXTS = os.path.join(DATA, "contexts")
CONTEXT_ARCHIVES = os.path.join(DATA, "contexts_archives")
ASSETS = os.path.join(DATA, "assets")
BENCHMARK_DATA = DATA                 # the downloaded benchmark's root, kept when set_data switches to a root of your own wells
TD3_ASSETS = "td3_gs480_prompt_assets.json"

BASINS = ("geolink", "danish", "costa")              # the benchmark's basins
TYPES = ("single", "multi", "cross")
CATEGORIES = ("hydrocarbon", "lithology", "numerical", "permeability", "porosity", "saturation")
SPLITS = ("public60", "private40")
TYPE_DIR = {"single": "qa_pairs_single_formation", "multi": "qa_pairs_multi_well", "cross": "qa_pairs_cross_formation"}
DIR_TYPE = {v: k for k, v in TYPE_DIR.items()}
DEPTH_UNIT = {"geolink": "m", "danish": "ft", "costa": "ft"}


def norm(q) -> str:
    """Join key used everywhere: whitespace-normalized question text."""
    return " ".join(str(q).split())


def _names(v) -> List[str]:
    """Parse the well / formation list fields (list, list-repr, dict-repr or 'name: X, ...' blocks)."""
    if isinstance(v, list):
        return [x["name"] if isinstance(x, dict) else str(x) for x in v]
    s = str(v).strip()
    if s.startswith("["):
        try:
            return [x["name"] if isinstance(x, dict) else str(x) for x in ast.literal_eval(s)]
        except Exception:
            pass
    return [p.split(",")[0].replace("name:", "").strip() for p in s.split("\n\n") if p.strip()]


@dataclass
class QA:
    basin: str
    type: str
    category: str
    qa_id: str
    question: str
    ground_truth: str                  # expert reference answer; "" when held out (private40)
    wells: List[str] = field(default_factory=list)
    formations: List[str] = field(default_factory=list)
    eval_file: str = ""

    @property
    def key(self) -> str:
        return norm(self.question)

    @property
    def units(self) -> List[str]:
        """Stage-1 units of a two-stage question: wells (multi) or formations (cross)."""
        return self.wells if self.type == "multi" else self.formations if self.type == "cross" else []

    @property
    def split(self):
        return splits().get(self.key)

    @property
    def scorable(self) -> bool:
        """Judged locally: has a reference answer and is not in the private split (private40 is scored by the leaderboard)."""
        return bool(self.ground_truth.strip()) and self.split != "private40"


def set_data(path: str):
    """Use another data root (e.g. one built by `welllogbench wells context`) for everything that follows."""
    global DATA, BENCH, CONTEXTS, CONTEXT_ARCHIVES, ASSETS
    DATA = os.path.abspath(path)
    os.environ["WELLLOGBENCH_DATA"] = DATA                 # inherited by the drivers and any worker processes
    BENCH, CONTEXTS = os.path.join(DATA, "benchmark"), os.path.join(DATA, "contexts")
    CONTEXT_ARCHIVES, ASSETS = os.path.join(DATA, "contexts_archives"), os.path.join(DATA, "assets")
    load.cache_clear()
    splits.cache_clear()


def td3_assets():
    """The post-trained prompt templates (welllog-llm-grpo): the data root's, else the downloaded benchmark's, else the
    repository's data/; None when none has them (run `welllogbench download`)."""
    for root in (DATA, BENCHMARK_DATA, os.path.join(PKG_ROOT, "data")):
        p = os.path.join(root, "assets", TD3_ASSETS)
        if os.path.exists(p):
            return p
    return None


def basins() -> List[str]:
    """The basins of the data root: the benchmark's that are present, then your own (any other aligned_<name> folder)."""
    found = sorted(d[len("aligned_"):] for d in (os.listdir(BENCH) if os.path.isdir(BENCH) else [])
                   if d.startswith("aligned_") and os.path.isdir(os.path.join(BENCH, d)))
    return [b for b in BASINS if b in found] + [b for b in found if b not in BASINS]


def depth_unit(basin: str) -> str:
    """Depth unit of a basin: fixed for the benchmark's, from benchmark/aligned_<basin>/basin.json for your own."""
    if basin in DEPTH_UNIT:
        return DEPTH_UNIT[basin]
    meta = os.path.join(BENCH, f"aligned_{basin}", "basin.json")
    if not os.path.exists(meta):
        raise SystemExit(f"{meta} not found: a basin of your own wells needs its depth unit (welllogbench wells context writes it)")
    return json.load(open(meta))["depth_unit"]


def eval_dir(basin: str) -> str:
    hits = sorted(glob.glob(os.path.join(BENCH, f"aligned_{basin}", "qa_pairs_eval_*")))
    if not hits:
        raise FileNotFoundError(f"no benchmark folder for basin {basin!r} under {BENCH} (run `welllogbench download`)")
    return hits[0]


def context_dir(basin: str) -> str:
    return os.path.join(CONTEXTS, basin)


def check_data(contexts: bool = True):
    """Fail early with a clear message when the data has not been downloaded / unpacked."""
    if not os.path.isdir(BENCH):
        raise SystemExit(f"benchmark data not found in {DATA}; run `welllogbench download` (or set WELLLOGBENCH_DATA)")
    if contexts and not all(os.path.isdir(context_dir(b)) for b in basins()):
        raise SystemExit(f"contexts not unpacked under {CONTEXTS}; run `welllogbench setup-data`")


@lru_cache(maxsize=1)
def load() -> Dict[str, QA]:
    out: Dict[str, QA] = {}
    for basin in basins():
        try:
            root = eval_dir(basin)
        except FileNotFoundError:
            continue
        for typ, sub in TYPE_DIR.items():
            for f in sorted(glob.glob(os.path.join(root, sub, "*.json"))):
                cat = next((c for c in CATEGORIES if c in os.path.basename(f).lower()), None)
                if not cat:
                    continue
                for r in json.load(open(f)):
                    if not isinstance(r, dict) or not r.get("question"):
                        continue
                    wells = _names(r["well_name"]) if str(r.get("well_name", "")).strip().startswith("[") else [str(r.get("well_name", ""))]
                    # listed order, duplicates removed: this is the unit order the stage-2 synthesis prompts were built with
                    fms = list(dict.fromkeys(_names(r.get("formation_info", r.get("formation/formations_info", "")))))
                    qa = QA(basin, typ, cat, str(r.get("qa_id", "")), r["question"], str(r.get("reference_answer") or ""),
                            wells, fms, f)
                    out[qa.key] = qa
    return out


def select(basins=None, types=None, categories=None) -> List[QA]:
    return [q for q in load().values() if (not basins or q.basin in basins) and (not types or q.type in types)
            and (not categories or q.category in categories)]


@lru_cache(maxsize=1)
def splits() -> Dict[str, str]:
    """question key -> 'public60' | 'private40' (data/benchmark/splits.csv), empty if the file is absent."""
    p = os.path.join(BENCH, "splits.csv")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return {norm(r["question"]): r["split"] for r in csv.DictReader(f)}
