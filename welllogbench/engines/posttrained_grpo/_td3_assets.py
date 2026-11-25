"""Frozen GRPO-training prompt layout (TD3_GS480_ALIGN) for the K2H GRPO / GRCO singles.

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
    units = {tuple(k.split("|", 1)): v for k, v in a["units"].items()}
    return systems, units, None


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
