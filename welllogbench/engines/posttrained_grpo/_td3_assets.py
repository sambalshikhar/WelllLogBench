"""Frozen GRPO-training prompt layout (TD3_GS480_ALIGN) for the K2H GRPO single-formation prompts.

The original pipeline read these templates from the GRPO training parquet through
`convert_luna_gpt56_to_gs480_grpo.load_reference_assets`. They were frozen to
`data/assets/td3_gs480_prompt_assets.json` (18 (formation_type, category) buckets); the two helper
functions below are verbatim copies of the converter's `normalize_spaces` / `extract_data_block`.
"""
import json
import os
from functools import lru_cache
from typing import Any

_DEFAULT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "assets", "td3_gs480_prompt_assets.json")


@lru_cache(maxsize=1)
def _assets():
    path = os.environ.get("TD3_ASSETS_JSON") or os.path.normpath(_DEFAULT)
    with open(path) as f:
        return json.load(f)


def load_reference_assets(_unused=None):
    """Same return shape as the converter: ({(type, cat): system}, {(type, cat): units}, None)."""
    a = _assets()
    systems = {tuple(k.split("|", 1)): v for k, v in a["systems"].items()}
    units = {tuple(k.split("|", 1)): _depth_units(v) for k, v in a["units"].items()}
    return systems, units, None


def _depth_units(block: str) -> str:
    """The frozen unit block states DEPT in m. When DEPTH_UNIT is set (COSTA, Danish and your own wells in feet) it
    states that unit, as BASIN_UNITS_FIX does for the drivers' own unit blocks; without it the block is as run."""
    unit = os.environ.get("DEPTH_UNIT")
    if not unit or unit == "m":
        return block
    lines = []
    for line in block.split("\n"):
        if line.startswith("- DEPT: m ("):
            line = f"- DEPT: {unit} (" + line[len("- DEPT: m ("):]
        elif unit == "ft" and line.startswith("- ") and ": " in line and line.split(": ", 1)[1].split(" (", 1)[0].endswith("/m"):
            name, rest = line.split(": ", 1)
            u, tail = rest.split(" (", 1)
            line = f"{name}: {u[:-2]}/ft ({tail}"
        lines.append(line)
    return "\n".join(lines)


def normalize_spaces(value: Any) -> str:
    return " ".join(str(value or "").split())


def extract_data_block(user: str, formation_type: str) -> str:
    output_markers = _assets()["output_markers"]
    marker = "LITHOLOGICAL INTERVAL DATA AVAILABLE" if formation_type == "single" else "DATA AVAILABLE"
    marker_pos = user.find(marker)
    if marker_pos < 0:
        raise ValueError(f"Missing {marker!r} block")
    start = user.rfind("\n", 0, marker_pos) + 1
    end = len(user)
    for output_marker in output_markers:
        marker_end = user.find(output_marker, marker_pos)
        if marker_end >= 0:
            end = min(end, marker_end)
    block = user[start:end].rstrip()
    if not block:
        raise ValueError("Empty DATA AVAILABLE block")
    if formation_type == "single":
        lines = block.splitlines()
        for index in range(min(2, len(lines))):
            if lines[index].startswith("        "):
                lines[index] = lines[index][4:]
        block = "\n".join(lines)
    return block
