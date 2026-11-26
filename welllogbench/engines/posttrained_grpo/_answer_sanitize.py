#!/usr/bin/env python3
"""STANDARD sanitation layer for ALL pipeline text that flows between stages or into judges.

Single source of truth — every consumer imports THIS module instead of hand-rolling cleanup:
  - stage-2 synthesis inputs (stage-1 analyses)
  - judge-prep answer parsing (delegates to the LOCKED parse_synth_answer)
  - any merge/consolidation step

Hard rules enforced here (fail loud, never silently default):
  1. clean_think(): strip chain-of-thought — everything up to the LAST </think>-style marker.
  2. parse_answer(): LOCKED gs800 parse (think-split FIRST, then A:/trailing-marker cut).
  3. require_env(): env contract — missing required env vars raise, no silent defaults.
  4. gate_stage1(): validation gate for stage-1 analyses before ANY synthesis — think-free,
     length-sane; returns cleaned list or raises GateError with a per-item report.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _synth_inference_prompt import parse_synth_answer as _locked_parse

THINK_ENDS = ("</think>", "</think_fast>")


class GateError(RuntimeError):
    pass


def clean_think(text):
    """Strip CoT: keep only what follows the LAST think-end marker. Idempotent."""
    t = str(text)
    for end in THINK_ENDS:
        if end in t:
            t = t.split(end)[-1]
    return t.strip()


def parse_answer(text):
    """Canonical judge-prep parse (LOCKED module): think-split, A: strip, trailing-marker cut.
    Returns clean answer text or None (caller must treat None as a flagged residual, never judge it)."""
    return _locked_parse(text)


def require_env(name):
    """Env contract: raise on missing/empty instead of silently defaulting."""
    v = os.environ.get(name, "")
    if not v:
        raise GateError(f"required env var {name} is missing/empty — refusing to guess")
    return v


def basin_depth_unit(basin):
    if os.environ.get("DEPTH_UNIT"):                     # your own wells (welllogbench wells): their depth unit
        return os.environ["DEPTH_UNIT"]
    units = {"geolink": "m", "danish": "ft", "costa": "ft"}
    if basin not in units:
        raise GateError(f"unknown basin {basin!r} — refusing to guess depth unit")
    return units[basin]


_COT_OPENERS = ("the user wants", "let me", "we need", "i need to", "thinking through",
                "the task", "okay, so", "first, i", "thinking process")  # "thinking process": k2dpo250 emits plain-prose CoT with this opener (24 rows, 2026-07-30)


def looks_like_unclosed_cot(text):
    """Text with NO think-end marker that reads like chain-of-thought (the un-strippable case:
    the model never closed its think block, so marker-based stripping cannot help)."""
    t = str(text)
    if any(end in t for end in THINK_ENDS):
        return False
    head = t[:300].lower()
    return any(p in head for p in _COT_OPENERS)


def gate_stage1(analyses, min_len=500, label=""):
    """Validate + clean stage-1 analyses before synthesis. Returns cleaned list or raises.
    Catches: leftover markers, post-clean thinness, AND unclosed-CoT (no marker to strip —
    regeneration is the only fix; discovered 2026-07-29, 11 QAs)."""
    cleaned = []
    problems = []
    for i, a in enumerate(analyses):
        if looks_like_unclosed_cot(a):
            problems.append(f"[{i}] unclosed-CoT (no think-end marker, reads as reasoning) — needs stage-1 regen")
        c = clean_think(a)
        if any(end in c for end in THINK_ENDS):
            problems.append(f"[{i}] still contains think marker after clean")
        if len(c) < min_len:
            problems.append(f"[{i}] too short after clean ({len(c)} < {min_len})")
        cleaned.append(c)
    if problems:
        raise GateError(f"stage-1 gate failed {label}: " + "; ".join(problems))
    return cleaned


def parse_selection(text, available_keys):
    """Parse a feature-selection LLM response into a list of VALID keys (subset of
    available_keys), tolerant of k2-family CoT: strips think, then tries every
    bracket-span from the LAST backwards (the array, when present, follows the
    reasoning). Maps unprefixed names onto available keys by suffix. Returns None
    when no parseable array exists (caller decides the fallback) — never guesses.
    Added 2026-08-02 after the k2 selection-starvation finding (multi sat/num)."""
    import json as _json
    import re as _re
    t = clean_think(str(text)).strip()
    cands = []
    try:
        v = _json.loads(t)
        if isinstance(v, list):
            cands.append(v)
    except Exception:
        pass
    if not cands:
        for span in reversed(_re.findall(r"\[[^\[\]]{0,40000}?\]", t, _re.S)):
            try:
                v = _json.loads(span)
            except Exception:
                continue
            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                cands.append(v)
                break
    if not cands:
        return None
    sel = [str(x).strip() for x in cands[0]]
    avail = list(available_keys or [])
    valid = [k for k in sel if k in avail]
    if not valid:
        for k in sel:
            hits = [a for a in avail if a.endswith("." + k) or a.split(".")[-1] == k]
            valid += hits[:1]
    return valid or None
