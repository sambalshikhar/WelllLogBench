"""The logs of an interpreted well for the page's log viewer: every curve of the well, and any depth window at the
detail it needs.

The tracks are Petrophys's own: its log display template for the well (`petrophys.visualization.LogViewer(...).template`)
says which curves go on which track, on what scale and in what colour, which track is logarithmic, which stacks its
curves (the mineral volumes), which curves are core points and which are flags. The page draws them and lets the user
move along depth, zoom, read values and add or remove curves. Nothing is computed here but the display: a curve is
thinned to at most `points` samples for the window on screen (a flag keeps a set sample of every window, so a thin
flagged run stays visible).

The lithology column is the per-depth lithology Petrophys interpreted with: the intervals given, else the log file's
lithology code curve, else the lithology its mineral solver inferred (LITHO).
"""
import math

import numpy as np

from . import petro as P

MAX_POINTS = 1500
DASHES = {"-": [], "--": [5, 3], ":": [1.5, 2.5], "-.": [6, 2, 1.5, 2]}
SKIP = {"DEPT", "DEPTH", "MD"}


def _round(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return float(f"{x:.5g}") if math.isfinite(x) else None


def _hex(color):
    """A colour as the page's canvas takes it (#rrggbb); None when Petrophys names none."""
    if not color:
        return None
    try:
        from matplotlib.colors import to_hex
        return to_hex(color)
    except Exception:  # noqa: BLE001
        return None


def _scale(values: np.ndarray, log: bool) -> list:
    """A scale to start from for a curve the template does not place: its values' P1-P99."""
    v = values[np.isfinite(values)]
    if log:
        v = v[v > 0]
    if not v.size:
        return [0.1, 1000] if log else [0, 1]
    lo, hi = (float(x) for x in np.percentile(v, [1, 99]))
    if hi <= lo:
        lo, hi = (lo / 2, lo * 2) if log and lo > 0 else (lo - 0.5, hi + 0.5)
    return [_round(lo), _round(hi)]


def _thin(values: np.ndarray, k: int, flag: bool = False) -> list:
    if k > 1:
        if flag:                                   # the window's set sample, so a thin run stays visible
            n = values.size
            values = np.array([np.nanmax(values[s:s + k]) if np.isfinite(values[s:s + k]).any() else np.nan
                               for s in range(0, n, k)])
        else:
            values = values[::k]
    return [_round(x) for x in values]


def _values(interp: dict, name: str) -> np.ndarray:
    held = interp.setdefault("_arrays", {})
    if name not in held:
        try:
            held[name] = np.asarray(interp["result"].well.get(name).values, dtype=float)
        except (TypeError, ValueError):            # a curve of text: nothing to draw
            held[name] = np.full(int(interp["result"].well.n_samples), np.nan)
    return held[name]


def _runs(depth: np.ndarray, labels: list) -> list:
    """Runs of one lithology along depth: [{"lithology", "top", "base"}] (a sample reaches half a step either way)."""
    step = float(np.median(np.diff(depth))) if depth.size > 1 else 0.0
    runs = []
    for i, lab in enumerate(labels):
        if lab is None:
            continue
        if runs and runs[-1]["lithology"] == lab and runs[-1]["_end"] == i - 1:
            runs[-1]["base"], runs[-1]["_end"] = depth[i], i
        else:
            runs.append({"lithology": lab, "top": depth[i], "base": depth[i], "_end": i})
    for r in runs:
        r["top"], r["base"] = round(float(r["top"] - step / 2), 3), round(float(r["base"] + step / 2), 3)
        r.pop("_end")
    return runs


def _lithology(interp: dict, viewer, depth: np.ndarray) -> tuple:
    """(the lithology runs, the curve they are read from or None): the per-depth lithology Petrophys interpreted with."""
    from petrophys import visualization as V
    w = interp["result"].well
    source = str(getattr(viewer, "lithology_source", "") or "")
    table = getattr(viewer, "lithology_intervals", None)
    if source == "external" and table is not None and len(table):
        col = {str(c).lower(): c for c in table.columns}
        rows = [{"lithology": str(r[col["lithology"]]), "top": float(r[col["top"]]), "base": float(r[col["bottom"]])} for _, r in table.iterrows()]
        rows = [{**r, "top": round(r["top"], 3), "base": round(r["base"], 3)} for r in rows if math.isfinite(r["top"]) and math.isfinite(r["base"])]
        return sorted(rows, key=lambda r: r["top"]), None
    names = [str(n) for n in w.curves]
    track = next((t for t in viewer.template.tracks if getattr(t, "track_type", "") == "lithology"), None)
    wanted = [c.curve_name for c in (track.curves if track else [])] if source == "vendor" else []
    name = next((n for n in wanted + ["LITHO"] if n in names), None)
    if name is None:
        return [], None
    values = _values(interp, name)
    custom = getattr(getattr(w.get(name), "metadata", None), "custom", None) or {}
    table = custom.get("category_labels") or dict(V.LITHOLOGY_CODE_LABELS)
    table = {int(k): str(v) for k, v in table.items() if v is not None}
    labels = []
    for v in values:
        lab = table.get(int(v)) if math.isfinite(v) else None
        labels.append(None if lab is None or lab.lower() == "unknown" else lab.replace("_", " "))
    return _runs(depth, labels), name


def index(interp: dict) -> dict:
    """What the viewer can show of the well (kept with the interpretation): its depth range, every curve with a value
    (unit, what it is, measured in the log file or computed by Petrophys, its kind, a scale to start from), the
    tracks of Petrophys's display template (title, scale, its curves with their colours, scales, line styles, fills
    and markers), the flags, and the lithology runs."""
    if "_logindex" in interp:
        return interp["_logindex"]
    P.pp()
    from petrophys import visualization as V
    r = interp["result"]
    w = r.well
    depth = np.asarray(w.depth, dtype=float)
    with P._pp_lock:
        viewer = V.LogViewer(w, interpreted=True)
    trace = r.to_trace_dict()
    measured = set(next((s.get("input_curves") or [] for s in trace.get("steps") or [] if s.get("step") == "normalization"), []))
    info = {}
    for name in (str(n) for n in w.curves):
        if name.upper() in SKIP:
            continue
        values = _values(interp, name)
        fin = values[np.isfinite(values)]
        if not fin.size:
            continue
        got = w.get(name)
        custom = getattr(getattr(got, "metadata", None), "custom", None) or {}
        kind = "classes" if custom.get("category_labels") else "flag" if bool(np.all((fin == 0) | (fin == 1))) else "curve"
        info[name] = {"name": name, "unit": str(getattr(got, "unit", "") or ""), "about": str(getattr(got, "description", "") or "")[:120],
                      "source": "LAS" if name in measured else "Petrophys", "kind": kind, "log": False, "scale": _scale(values, False)}
    optional = set(getattr(viewer, "optional_tracks", None) or [])
    tracks, flags = [], []
    for t in viewer.template.tracks:
        kind = str(getattr(t, "track_type", "") or "")
        title = str(getattr(t, "display_name", "") or "")
        if kind == "flags":
            flags = [{"name": c.curve_name, "label": str(c.display_name or c.curve_name), "color": _hex(c.color)}
                     for c in t.curves if c.curve_name in info]
            continue
        if kind != "curves":
            continue
        log = str(getattr(t, "scale", "")) == "log"
        curves = []
        for c in t.curves:
            name = c.curve_name
            if name not in info:
                continue
            left, right = _round(getattr(c, "left", None)), _round(getattr(c, "right", None))
            scale = [left, right] if left is not None and right is not None and left != right else _scale(_values(interp, name), log)
            info[name].update(log=log, scale=scale)
            curves.append({"name": name, "label": str(c.display_name or name), "color": _hex(c.color), "scale": scale,
                           "dash": DASHES.get(str(getattr(c, "line_style", "-")), []), "fill": getattr(c, "fill", None) or None,
                           "fill_color": _hex(getattr(c, "fill_color", None)), "marker": getattr(c, "marker", None) or None})
        if curves:
            tracks.append({"title": title.capitalize(), "log": log, "stack": bool(getattr(t, "cumulative", False)),
                           "optional": title in optional, "curves": curves})
    runs, curve = _lithology(interp, viewer, depth)
    held = depth[np.isfinite(depth)]
    out = {"unit": str(w.depth_unit or ""), "top": _round(held.min()) if held.size else None,
           "base": _round(held.max()) if held.size else None, "samples": int(depth.size),
           "step": _round(float(np.median(np.diff(depth)))) if depth.size > 1 else 0.0,
           "curves": sorted(info.values(), key=lambda c: c["name"]), "tracks": tracks, "flags": flags, "lithology": runs,
           "lithology_from": {"source": str(getattr(viewer, "lithology_source", "") or ""), "curve": curve}}
    interp["_logindex"] = out
    return out


def window(interp: dict, top: float, base: float, curves: list, points: int = MAX_POINTS) -> dict:
    """The named curves between two depths, at most `points` samples each (every k-th beyond that; a flag keeps a set
    sample of each k): what the viewer draws for the window on screen, in full detail once it is zoomed in."""
    known = {c["name"]: c for c in index(interp)["curves"]}
    depth = np.asarray(interp["result"].well.depth, dtype=float)
    lo, hi = (top, base) if top <= base else (base, top)
    idx = np.flatnonzero((depth >= lo) & (depth <= hi))
    k = max(1, math.ceil(idx.size / max(1, min(int(points), 6000))))
    values = {name: _thin(_values(interp, name)[idx], k, flag=known[name]["kind"] == "flag") for name in curves if name in known}
    return {"top": float(top), "base": float(base), "samples": int(idx.size), "every": k,
            "depth": [round(float(d), 4) for d in depth[idx][::k]], "values": values}
