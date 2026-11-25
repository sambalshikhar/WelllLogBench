"""
Shared utility functions for cross-formation well log QA generation.

This module contains common utility functions used across different
"""

import re
import base64
import json
import os
import numpy as np
import pandas as pd
from typing import Optional, Any, Dict, List,Tuple


def minify_whitespace(obj):
    """Recursively minify whitespace in strings within nested data structures."""
    if isinstance(obj, str):
        return re.sub(r'\s+', ' ', obj).strip()
    if isinstance(obj, list):
        return [minify_whitespace(i) for i in obj]
    if isinstance(obj, dict):
        return {k: minify_whitespace(v) for k, v in obj.items()}
    return obj


def encode_image_to_base64(image_path: str) -> Optional[str]:
    """Encode image to base64 for OpenAI API."""
    try:
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    except Exception as e:
        print(f"Error encoding image {image_path}: {e}")
        return None


def custom_serializer(obj):
    """Custom JSON serializer for handling numpy and pandas objects."""
    if isinstance(obj, (np.integer)): 
        return int(obj)
    if isinstance(obj, (np.floating)):
        if np.isnan(obj) or np.isinf(obj): 
            return None
        return float(obj)
    if isinstance(obj, (np.bool_)): 
        return bool(obj)
    if isinstance(obj, np.ndarray): 
        return obj.tolist()
    if isinstance(obj, pd.Timestamp): 
        return obj.isoformat()
    if pd.isna(obj): 
        return None
    try: 
        return str(obj)
    except TypeError: 
        return f"UNSERIALIZABLE_TYPE_{obj.__class__.__name__}"


def clean_nans_in_dict_final_pass(d):
    """Recursively clean NaN and infinite values from nested dictionaries."""
    if isinstance(d, dict):
        return {k: clean_nans_in_dict_final_pass(v) for k, v in d.items() 
                if not (isinstance(v, float) and (np.isnan(v) or np.isinf(v)))}
    elif isinstance(d, list):
        return [clean_nans_in_dict_final_pass(i) for i in d]
    elif isinstance(d, float) and (np.isnan(d) or np.isinf(d)):
        return None
    return d


def validate_formation_data_structure(data: Dict) -> bool:
    """Validate that the formation data has the expected structure."""
    required_keys = ["formation_info", "analysis_results"]
    
    if not all(key in data for key in required_keys):
        return False
        
    # Check formation_info structure
    formation_info = data.get("formation_info", {})
    if "start" in formation_info:
        formation_info["min_depth"]=formation_info["start"]
        formation_info["max_depth"]=formation_info["end"]

    required_formation_keys = ["name", "min_depth", "max_depth", "thickness"]
    if not all(key in formation_info for key in required_formation_keys):
        return False
        
    # Check analysis_results structure
    analysis_results = data.get("analysis_results", {})
    required_analysis_keys = ["statistics", "data_completeness"]
    if not all(key in analysis_results for key in required_analysis_keys):
        return False
        
    return True


def normalize_log_name(log_name: str) -> str:
    """Normalize log name for consistency."""
    return log_name.upper().strip()


def save_context_data(context_data: Dict[str, Any], context_file_path: str) -> str:
    """Save context data to JSON file with proper serialization."""
    try:
        context_data_copy = json.loads(json.dumps(context_data, default=custom_serializer))
        context_data_copy = clean_nans_in_dict_final_pass(context_data_copy)
        
        with open(context_file_path, 'w', encoding='utf-8') as f:
            json.dump(context_data_copy, f, indent=2, ensure_ascii=False, allow_nan=False)
        return context_file_path
    except Exception as e:
        error_msg = f"Error saving context: {e}"
        print(f"  {error_msg}")
        return error_msg


def get_json_keys_structure(data, prefix="", max_depth=2, current_depth=0):
    """
    Get a list of all key paths in the JSON structure at exactly max_depth.
    This version handles dicts and lists (lists are traversed but do not add to depth).
    """
    keys = []
    if current_depth == max_depth:
        if prefix:
            keys.append(prefix)
        return keys

    if isinstance(data, dict):
        for key, value in data.items():
            current_path = f"{prefix}.{key}" if prefix else key
            keys.extend(get_json_keys_structure(value, current_path, max_depth, current_depth + 1))
    elif isinstance(data, list):
        # traverse each item in the list without increasing depth (list layer is not a key)
        for item in data:
            keys.extend(get_json_keys_structure(item, prefix, max_depth, current_depth))
    # remove duplicates while preserving order
    return list(dict.fromkeys(keys))


def _key_exists_in_data(data: Dict[Any, Any], key_path: str) -> bool:
    """
    Check if a dot-separated key path exists in the data.
    This version supports nested dicts and lists (returns True if any list element contains the path).
    """
    keys = key_path.split('.')

    def _check(current, remaining_keys):
        if not remaining_keys:
            return True
        k = remaining_keys[0]
        if isinstance(current, dict):
            if k in current:
                return _check(current[k], remaining_keys[1:])
            return False
        if isinstance(current, list):
            # True if any element in the list satisfies the remaining key path
            return any(_check(item, remaining_keys) for item in current)
        return False

    try:
        return _check(data, keys)
    except Exception:
        return False

def _clean_selected_keys(question: str, section_name: str, selected_keys: str, available_keys: List[str]) -> List[str]:
    # 2026-08-02: canonical CoT-tolerant parse FIRST (k2-family emits reasoning prose
    # around/without the array -> old greedy parse starved sat/num selections).
    import os as _os, sys as _sys
    _ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    if _ROOT not in _sys.path: _sys.path.insert(0, _ROOT)
    import _answer_sanitize as _SAN
    _v = _SAN.parse_selection(selected_keys, available_keys)
    if _v:
        print(f"[selection] canonical parse OK for {section_name}: {len(_v)} keys")
        return _v
    _d = _get_default_keys_for_section(question, section_name, available_keys)
    if _d:
        print(f"[selection] NO array in response for {section_name} -> keyword defaults ({len(_d)})")
        return _d
    print(f"[selection] NO array and NO keyword defaults for {section_name} -> ALL available keys ({len(available_keys or [])})")
    return list(available_keys or [])

    # Clean and parse the response
    if selected_keys is None:
        print(f"Warning: Empty OpenAI response for {section_name}; using default keys.")
        selective_keys = _get_default_keys_for_section(question, section_name, available_keys)
    elif not isinstance(selected_keys, str):
        print(f"Warning: Expected string response for {section_name}, got {type(selected_keys)}; using default keys.")
        selective_keys = _get_default_keys_for_section(question, section_name, available_keys)
    elif not selected_keys.strip():
        print(f"Warning: Blank OpenAI response for {section_name}; using default keys.")
        selective_keys = _get_default_keys_for_section(question, section_name, available_keys)
    else:
        selected_keys = selected_keys.strip()
        selective_keys = None

    if selective_keys is None:
        try:
            # Try to parse directly first
            selective_keys = json.loads(selected_keys)
            print(f"Successfully parsed JSON for {section_name}")
        except json.JSONDecodeError:
            print(f"Direct JSON parsing failed for {section_name}, trying to extract...")
            # If direct parsing fails, try to extract JSON from the response
            try:
                # Look for JSON array in the response
                import re
                json_match = re.search(r'\[.*\]', selected_keys, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                    print(f"Extracted JSON for {section_name}: {json_str}")
                    selective_keys = json.loads(json_str)
                else:
                    print(f"Warning: Could not extract JSON from OpenAI response for {section_name}: {selected_keys}")
                    selective_keys = _get_default_keys_for_section(question, section_name, available_keys)
            except json.JSONDecodeError as e:
                print(f"Error parsing OpenAI response for {section_name}: {e}")
                print(f"Raw response: {selected_keys}")
                # Return some default keys based on the question type
                selective_keys = _get_default_keys_for_section(question, section_name, available_keys)

    # Ensure selective_keys is a list
    if not isinstance(selective_keys, list):
        print(f"Warning: Expected list but got {type(selective_keys)} for {section_name}: {selective_keys}")
        selective_keys = []
    
    # Filter to ensure all returned keys are actually available
    valid_keys = [key for key in selective_keys if key in available_keys]
    if len(valid_keys) != len(selective_keys):
        print(f"Warning: Some keys were not found in available keys for {section_name}")
        print(f"Invalid keys: {set(selective_keys) - set(valid_keys)}")
    
    return valid_keys


def _get_default_keys_for_section(question: str, section_name: str, available_keys: List[str]) -> List[str]:
    """
    Get fallback keys when feature-selection output cannot be parsed.

    Finetuned models sometimes return malformed or empty feature-selection JSON.
    This keeps generation moving with conservative, question-relevant keys.
    """
    question_lower = question.lower()
    keys = []

    for key in available_keys:
        key_lower = key.lower()

        if any(word in question_lower for word in ['porosity', 'phi', 'pore']):
            if any(term in key_lower for term in ['phi', 'porosity']):
                keys.append(key)

        if any(word in question_lower for word in ['permeability', 'perm', 'flow', 'mobility']):
            if any(term in key_lower for term in ['perm', 'flow']):
                keys.append(key)

        if any(word in question_lower for word in ['lithology', 'formation', 'rock', 'zone']):
            if any(term in key_lower for term in ['lithology', 'formation', 'facies', 'carbonate', 'shale']):
                keys.append(key)

        if any(word in question_lower for word in ['hydrocarbon', 'hc', 'oil', 'gas']):
            if any(term in key_lower for term in ['hydrocarbon', 'saturation', 'sw', 'so', 'resistivity']):
                keys.append(key)

        if any(word in question_lower for word in ['saturation', 'water', 'fluid']):
            if any(term in key_lower for term in ['saturation', 'sw', 'water', 'fluid']):
                keys.append(key)

        if any(word in question_lower for word in ['numerical', 'statistical', 'correlation', 'variability', 'relationship']):
            if section_name == 'statistics':
                keys.append(key)

    if not keys:
        keys = available_keys[: min(12, len(available_keys))]

    return list(dict.fromkeys(keys))

def extract_relevant_data_from_context(context: Dict[str, Any],
                                      base_keys: List[str],
                                      statistics_keys: List[str],
                                      analysis_keys: List[str]) -> Dict[str, Any]:
    """
    Adapted for cross-formation context: operates on 'formations_data' instead of 'wells_data'.
    Builds a trimmed copy of the full context dict where each formation's entry
    preserves top-level keys (except analysis_results which is rebuilt) and
    analysis_results contains:
      - all original keys except 'statistics' and 'analysis_summary'
      - 'statistics' with only requested statistics_keys
      - 'analysis_summary' with only requested analysis_keys (nested)
    The returned structure mirrors the original context but with a reduced
    formations_data mapping (each formation maps to a single-item list containing the
    filtered dict).
    """
    def get_nested(d: Dict[str, Any], path: str):
        if not path:
            return None
        parts = path.split('.')
        cur = d
        for p in parts:
            if isinstance(cur, dict) and p in cur:
                cur = cur[p]
            else:
                return None
        return cur

    # Start with a shallow copy of top-level context (except formations_data, which we will rebuild)
    new_context = {k: v for k, v in context.items() if k != 'formations_data'}

    formations_orig = context.get('formations_data', {})
    new_formations: Dict[str, List[Dict[str, Any]]] = {}

    for formation_name, entries in formations_orig.items():
        if not entries:
            continue
        # entry = entries[0]  # use the first entry as in notebook usage

        new_formations[formation_name] = []

        # Copy everything except analysis_results (preserve top-level keys)
        for entry in entries:
            formation_dict = {k: v for k, v in entry.items() if k != 'analysis_results'}

            analysis_results_orig = entry.get('analysis_results', {}) or {}
            new_analysis_results: Dict[str, Any] = {}

            # Copy non-statistics and non-analysis_summary keys from analysis_results
            for k, v in analysis_results_orig.items():
                if k not in ('statistics', 'analysis_summary'):
                    new_analysis_results[k] = v

            # Build reduced statistics (flat keys under statistics)
            orig_stats = analysis_results_orig.get('statistics', {}) or {}
            new_statistics: Dict[str, Any] = {}
            for sk in statistics_keys:
                if not sk.startswith('statistics.'):
                    continue
                stat_path = sk.split('.', 1)[1]
                value = get_nested(orig_stats, stat_path)
                new_statistics[stat_path] = value
            new_analysis_results['statistics'] = new_statistics

            # Build reduced analysis_summary (nested)
            orig_summary = analysis_results_orig.get('analysis_summary', {}) or {}
            new_summary: Dict[str, Any] = {}
            for ak in analysis_keys:
                if not ak.startswith('analysis_summary.'):
                    continue
                sub_path = ak.split('.', 1)[1]
                parts = sub_path.split('.')
                value = get_nested(orig_summary, sub_path)
                cur = new_summary
                for i, part in enumerate(parts):
                    if i == len(parts) - 1:
                        cur[part] = value
                    else:
                        if part not in cur or not isinstance(cur[part], dict):
                            cur[part] = {}
                        cur = cur[part]
            new_analysis_results['analysis_summary'] = new_summary

            formation_dict['analysis_results'] = new_analysis_results
            # keep the notebook convention of formations_data mapping to a list of entries
            new_formations[formation_name].append(formation_dict)

    new_context['formations_data'] = new_formations
    return new_context


    


def _notes_union_intervals(intervals):
    """NOTES_UNION for multi/cross stage-1 units (2026-11-24, same rule as the single-formation builder): the
    derived_log_computation_notes copied into every lithological interval of the unit are stated ONCE (union of unique note
    lines, first-appearance order) and each interval's copy is replaced by a pointer. Env-gated; OFF = byte-identical."""
    import copy as _copy
    if not os.environ.get("NOTES_UNION") or not isinstance(intervals, list):
        return intervals, None
    seen, union, out = set(), [], []
    for it in intervals:
        dc = ((it.get("analysis_results") or {}).get("data_completeness") or {}) if isinstance(it, dict) else {}
        notes = dc.get("derived_log_computation_notes") if isinstance(dc, dict) else None
        if isinstance(notes, list) and notes:
            for n in notes:
                k = n if isinstance(n, str) else json.dumps(n, sort_keys=True)
                if k not in seen:
                    seen.add(k); union.append(n)
            it = _copy.deepcopy(it)
            it["analysis_results"]["data_completeness"]["derived_log_computation_notes"] = "see FORMATION PROCESSING NOTES above"
        out.append(it)
    return (out, union) if union else (intervals, None)


_NOTES_UNION_HEADER = ("FORMATION PROCESSING NOTES (derived-log computation notes for this formation: the union of the notes of all "
                       "lithological intervals below, each unique note stated once; each interval's derived_log_computation_notes refers here):")

def _build_data_available_section(formation_names: List[str], context_data: Dict[str, Any]) -> List[str]:
    """Build data available section with simple JSON dumps and clear formation headers."""
    
    formation_list_str = ", ".join(formation_names)
    well_name = context_data.get("well_name", "Unknown_Well")
    
    data_available_lines = [
        f"- Well: {well_name}, Formation Analysis: {formation_list_str}",
        f"- Number of Formations Analyzed: {len(formation_names)}"
    ]
    
    # Add formation depth ranges if available
    if "formation_depth_ranges" in context_data:
        formation_depth_ranges = context_data["formation_depth_ranges"]
        data_available_lines.append(f"- Formation Depth Ranges: {json.dumps(formation_depth_ranges)}")
    
    # Dump formations_data with clear headers for each formation
    if "formations_data" in context_data:
        formations_data = context_data["formations_data"]
        
        for fname in formation_names:
            if fname in formations_data:
                formation_data = formations_data[fname]
                
                data_available_lines.append(f"\n**=== FORMATION {fname.upper()} DATA ===**")
                
                # Check if formation_data is a list of lithology intervals or single formation data
                if isinstance(formation_data, list):
                    # Handle list format: multiple lithology intervals
                    data_available_lines.append(f"- Number of lithological intervals: {len(formation_data)}")
                    
                    # Organize by zones for summary
                    zones_summary = {}
                    for i, interval in enumerate(formation_data):
                        zone_name = interval.get("zone_info", {}).get("name", "NO-ZONE")
                        lithology = interval.get("analysis_results", {}).get("lithology", "Unknown")
                        if zone_name not in zones_summary:
                            zones_summary[zone_name] = []
                        zones_summary[zone_name].append(f"Interval {i+1}: {lithology}")
                    
                    # Add zone summary
                    for zone, intervals in zones_summary.items():
                        if zone != "NO-ZONE":
                            data_available_lines.append(f"- Zone {zone}: {len(intervals)} intervals ({', '.join(intervals)})")
                        else:
                            data_available_lines.append(f"- Formation-level intervals: {len(intervals)} intervals ({', '.join(intervals)})")
                    
                    data_available_lines.append("- Complete Lithological Intervals Data:")
                else:
                    # Handle single formation data format
                    data_available_lines.append("- Single formation data (traditional format)")
                
                # Dump the actual data (NOTES_UNION: unit processing notes stated once, intervals point to them)
                formation_data, _nu = _notes_union_intervals(formation_data)
                if _nu:
                    data_available_lines.append(_NOTES_UNION_HEADER)
                    data_available_lines.append(json.dumps(_nu))
                data_available_lines.append(json.dumps(formation_data))
                data_available_lines.append(f"**=== END OF FORMATION {fname.upper()} DATA ===**")
    
    return data_available_lines


def extract_formation_and_well_from_context(context_data: Dict[str, Any]) -> Tuple[str, str, str]:
    """Extract the formation name, well name, and zone name from list-based context data."""
    # print("Context data keys:", context_data.keys())
    
    # Try to get formation name from different possible locations
    formation_name = None
    zone_name = "NO-ZONE"
    
    if "formation_name" in context_data:
        formation_name = context_data["formation_name"]
    elif "formation_names" in context_data and context_data["formation_names"]:
        # Get first formation from formation_names list
        formation_name = context_data["formation_names"][0]
    elif "formations_data" in context_data:
        # Get first formation from formations_data keys
        formations_data = context_data["formations_data"]
        if formations_data:
            formation_name = list(formations_data.keys())[0]
    
    # Extract zone name from formations_data (check all intervals for zones)
    if "formations_data" in context_data:
        formations_data = context_data["formations_data"]
        zones_found = set()
        
        for fname, intervals_list in formations_data.items():
            if (formation_name and fname.startswith(formation_name.split("_")[0]) and 
                intervals_list and len(intervals_list) > 0):
                # Get zone info from all intervals in the list
                for interval in intervals_list:
                    zone_info = interval.get("zone_info", {})
                    interval_zone_name = zone_info.get("name", "NO-ZONE")
                    if interval_zone_name and interval_zone_name != "NO-ZONE":
                        zones_found.add(interval_zone_name)
        
        # If multiple zones found, use the first one or create a combined name
        if zones_found:
            if len(zones_found) == 1:
                zone_name = list(zones_found)[0]
            else:
                zone_name = f"MULTI-ZONE({','.join(sorted(zones_found))})"
            print(f"Found zone info in formation {formation_name}: {zone_name}")
    
    # Clean formation name by removing zone suffix
    if formation_name and "_" in formation_name:
        formation_name = formation_name.split("_")[0]
    
    # Get well name
    well_name = context_data.get("well_name", "Unknown_Well")
    
    print(f"Extracted - Formation: {formation_name}, Well: {well_name}, Zone: {zone_name}")
    
    return formation_name, well_name, zone_name
