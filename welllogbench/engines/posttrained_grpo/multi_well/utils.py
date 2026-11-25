"""
Utility functions for multi-well QA generation.

This module contains helper functions used across the multi-well QA generation system.
Note: Some functions may be duplicated from the cross-formation utils for modularity.
"""

import os
import json
import base64
import re
import numpy as np
import pandas as pd
from typing import Dict, Any, Union,List,Tuple
from pathlib import Path


def minify_whitespace(obj):
    """Recursively minify whitespace in strings within nested data structures."""
    if isinstance(obj, str):
        return re.sub(r'\s+', ' ', obj).strip()
    if isinstance(obj, list):
        return [minify_whitespace(i) for i in obj]
    if isinstance(obj, dict):
        return {k: minify_whitespace(v) for k, v in obj.items()}
    return obj


def encode_image_to_base64(image_path: str) -> Union[str, None]:
    """Encode an image file to base64 string."""
    try:
        if not os.path.exists(image_path):
            print(f"Image file not found: {image_path}")
            return None
        
        with open(image_path, "rb") as image_file:
            encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
            return encoded_string
    except Exception as e:
        print(f"Error encoding image {image_path}: {e}")
        return None


def custom_serializer(obj):
    """Custom JSON serializer for numpy and pandas objects."""
    try:
        import numpy as np
        import pandas as pd
        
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
    except ImportError:
        pass
    
    return str(obj)

def clean_nans_in_dict_final_pass(d):
    """Clean NaN and infinity values from nested dictionaries."""
    if isinstance(d, dict):
        return {
            k: clean_nans_in_dict_final_pass(v) 
            for k, v in d.items() 
            if not (isinstance(v, float) and (np.isnan(v) or np.isinf(v)))
        }
    elif isinstance(d, list):
        return [clean_nans_in_dict_final_pass(i) for i in d]
    elif isinstance(d, float) and (np.isnan(d) or np.isinf(d)):
        return None
    return d

def get_json_keys_structure(data, prefix="", max_depth=2, current_depth=0):
    """
    Get a list of all key paths in the JSON structure at exactly max_depth.
    E.g., if max_depth=2, returns keys of the form a.b.c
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
    return keys

def _key_exists_in_data(data: Dict[Any, Any], key_path: str) -> bool:
    """
    Check if a key path exists in the data
    
    Args:
        data: The JSON data
        key_path: Dot-separated key path (e.g., 'analysis_results.well_name')
        
    Returns:
        True if the key path exists, False otherwise
    """
    keys = key_path.split('.')
    current_data = data
    
    try:
        for key in keys:
            if isinstance(current_data, dict) and key in current_data:
                current_data = current_data[key]
            else:
                return False
        return True
    except:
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
                selective_keys = []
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
    Get default keys for a specific section when OpenAI parsing fails, based on question keywords

    Args:
        question: The question being asked
        section_name: Name of the section
        available_keys: Available keys for this section

    Returns:
        List of default relevant keys for the section
    """
    question_lower = question.lower()
    keys = []

    # Filter available keys based on question content and section
    for key in available_keys:
        key_lower = key.lower()

        # Porosity related
        if any(word in question_lower for word in ['porosity', 'phi', 'pore']):
            if any(phi_term in key_lower for phi_term in ['phi', 'porosity']):
                keys.append(key)

        # Permeability related
        if any(word in question_lower for word in ['permeability', 'perm', 'flow', 'mobility']):
            if any(perm_term in key_lower for perm_term in ['perm', 'flow']):
                keys.append(key)

        # Lithology/formation related
        if any(word in question_lower for word in ['lithology', 'formation', 'rock', 'zone']):
            if any(litho_term in key_lower for litho_term in ['lithology', 'formation', 'facies']):
                keys.append(key)

        # Hydrocarbon related
        if any(word in question_lower for word in ['hydrocarbon', 'hc', 'oil', 'gas']):
            if any(hc_term in key_lower for hc_term in ['hydrocarbon', 'saturation', 'sw', 'so']):
                keys.append(key)

        # Correlation/variability analysis
        if any(word in question_lower for word in ['correlation', 'variability', 'relationship']):
            if section_name == 'statistics':
                keys.append(key)  # Include all statistics for correlation analysis

    return list(set(keys))  # Remove duplicates

def extract_relevant_data_from_context(context: Dict[str, Any],
                                      base_keys: List[str],
                                      statistics_keys: List[str],
                                      analysis_keys: List[str]) -> Dict[str, Any]:
    """
    Build a trimmed copy of the full context dict where each well's entry
    preserves top-level keys (except analysis_results which is rebuilt)
    and analysis_results contains:
      - all original keys except 'statistics' and 'analysis_summary'
      - 'statistics' with only requested statistics_keys
      - 'analysis_summary' with only requested analysis_keys (nested)
    The returned structure mirrors the original context but with a reduced
    wells_data mapping (each well maps to a single-item list containing the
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

    # Start with a shallow copy of top-level context (except wells_data, which we will rebuild)
    new_context = {k: v for k, v in context.items() if k != 'wells_data'}

    wells_data_orig = context.get('wells_data', {})
    new_wells_data: Dict[str, List[Dict[str, Any]]] = {}

    for well_name, entries in wells_data_orig.items():
        if not entries:
            continue

        new_wells_data[well_name] = []

        for entry in entries:
            # Copy everything except analysis_results
            well_dict = {k: v for k, v in entry.items() if k != 'analysis_results'}

            analysis_results_orig = entry.get('analysis_results', {})
            new_analysis_results: Dict[str, Any] = {}

            # Copy non-statistics and non-analysis_summary keys from analysis_results
            for k, v in analysis_results_orig.items():
                if k not in ('statistics', 'analysis_summary'):
                    new_analysis_results[k] = v

            # Build reduced statistics
            orig_stats = analysis_results_orig.get('statistics', {}) or {}
            new_statistics: Dict[str, Any] = {}
            for sk in statistics_keys:
                if not sk.startswith('statistics.'):
                    continue
                stat_path = sk.split('.', 1)[1]
                value = get_nested(orig_stats, stat_path)
                # place value under the final stat name (flat)
                new_statistics[stat_path] = value
            new_analysis_results['statistics'] = new_statistics

            # Build reduced analysis_summary (nested)
            orig_summary = analysis_results_orig.get('analysis_summary', {}) or {}
            new_summary: Dict[str, Any] = {}
            for ak in analysis_keys:
                if not ak.startswith('analysis_summary.'):
                    continue
                sub_path = ak.split('.', 1)[1]  # e.g. "HYDROCARBON_ANALYSIS.petrophysical_hydrocarbon_indicators"
                parts = sub_path.split('.')
                # fetch value from original summary using sub_path
                value = get_nested(orig_summary, sub_path)
                # place value into nested dict new_summary following parts
                cur = new_summary
                for i, part in enumerate(parts):
                    if i == len(parts) - 1:
                        cur[part] = value
                    else:
                        if part not in cur or not isinstance(cur[part], dict):
                            cur[part] = {}
                        cur = cur[part]
            new_analysis_results['analysis_summary'] = new_summary

            well_dict['analysis_results'] = new_analysis_results
            # keep the notebook convention of wells_data mapping to a list of entries
            new_wells_data[well_name].append(well_dict)

    new_context['wells_data'] = new_wells_data
    return new_context


def validate_formation_data_structure(data: Dict) -> bool:
    """Validate that the formation data has the expected structure."""
    required_keys = ["formation_info", "analysis_results"]
    
    if not all(key in data for key in required_keys):
        return False
        
    # Check formation_info structure
    formation_info = data.get("formation_info", {})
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


def save_context_data(context_data: Dict[str, Any], file_path: str) -> str:
    """Save context data to a JSON file with proper error handling."""
    try:
        # Clean the context data
        context_data_copy = json.loads(json.dumps(context_data, default=custom_serializer))
        context_data_copy = clean_nans_in_dict_final_pass(context_data_copy)
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        # Save the file
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(context_data_copy, f, indent=2, ensure_ascii=False, allow_nan=False)
        
        return file_path
        
    except Exception as e:
        error_msg = f"Error saving context {file_path}: {e}"
        print(error_msg)
        return error_msg


def load_well_formation_data(well_name: str, formation_name: str, stats_base_dir: str) -> Union[Dict, None]:
    """Load formation data for a specific well and formation."""
    try:
        well_dir = Path(stats_base_dir) / well_name
        formation_file = well_dir / f"{formation_name}.json"
        
        if not formation_file.exists():
            print(f"Formation file not found: {formation_file}")
            return None
        
        with open(formation_file, 'r') as f:
            data = json.load(f)
        
        data = minify_whitespace(data)
        
        if not validate_formation_data_structure(data):
            print(f"Invalid formation data structure in {formation_file}")
            return None
            
        return data
        
    except Exception as e:
        print(f"Error loading formation data for {well_name}/{formation_name}: {e}")
        return None


def extract_statistical_summary(stats_data: Dict, log_name: str, stat_type: str = "overall") -> Dict:
    """Extract statistical summary for a specific log."""
    try:
        normalized_log = normalize_log_name(log_name)
        stats_key = f"{normalized_log}_{stat_type}"
        
        if stats_key in stats_data:
            stat_info = stats_data[stats_key]
            if isinstance(stat_info, dict) and stat_info.get('count', 0) > 0:
                return {
                    'log_name': log_name,
                    'count': stat_info.get('count', 0),
                    'mean': stat_info.get('mean'),
                    'median': stat_info.get('p50'),
                    'std': stat_info.get('std'),
                    'min': stat_info.get('min'),
                    'max': stat_info.get('max'),
                    'p10': stat_info.get('p10'),
                    'p90': stat_info.get('p90')
                }
    except Exception as e:
        print(f"Error extracting statistics for {log_name}: {e}")
    
    return {}


def compare_well_statistics(wells_data: Dict[str, Dict], formation_name: str, log_name: str) -> Dict:
    """Compare statistics for a specific log across multiple wells."""
    comparison = {
        'log_name': log_name,
        'formation_name': formation_name,
        'wells_comparison': {}
    }
    
    for well_name, well_data in wells_data.items():
        if formation_name in well_data:
            formation_data = well_data[formation_name]
            if "analysis_results" in formation_data and "statistics" in formation_data["analysis_results"]:
                stats = formation_data["analysis_results"]["statistics"]
                log_stats = extract_statistical_summary(stats, log_name)
                if log_stats:
                    comparison['wells_comparison'][well_name] = log_stats
    
    return comparison


def get_common_logs_across_wells(wells_data: Dict[str, Dict], formation_name: str) -> List[str]:
    """Get logs that are available across all wells for a specific formation."""
    if not wells_data:
        return []
    
    common_logs = None
    
    for well_name, well_data in wells_data.items():
        if formation_name in well_data:
            formation_data = well_data[formation_name]
            if "analysis_results" in formation_data:
                data_completeness = formation_data["analysis_results"].get("data_completeness", {})
                available_logs = set(data_completeness.get("available_primary_logs", []))
                
                if common_logs is None:
                    common_logs = available_logs
                else:
                    common_logs = common_logs.intersection(available_logs)
    
    return sorted(list(common_logs)) if common_logs else []


def generate_multi_well_summary(wells_data: Dict[str, Dict], formation_name: str) -> Dict:
    """Generate a comprehensive summary for multi-well analysis."""
    summary = {
        'formation_name': formation_name,
        'number_of_wells': len(wells_data),
        'well_names': list(wells_data.keys()),
        'common_logs': get_common_logs_across_wells(wells_data, formation_name),
        'depth_ranges': {},
        'thickness_comparison': {},
        'data_quality_summary': {}
    }
    
    # Analyze each well
    for well_name, well_data in wells_data.items():
        if formation_name in well_data:
            formation_data = well_data[formation_name]
            
            # Formation info
            if "formation_info" in formation_data:
                info = formation_data["formation_info"]
                summary['depth_ranges'][well_name] = {
                    'start': info.get('min_depth'),
                    'end': info.get('max_depth'),
                    'thickness': info.get('thickness')
                }
                summary['thickness_comparison'][well_name] = info.get('thickness')
            
            # Data quality
            if "analysis_results" in formation_data:
                analysis = formation_data["analysis_results"]
                data_completeness = analysis.get("data_completeness", {})
                
                summary['data_quality_summary'][well_name] = {
                    'available_logs': len(data_completeness.get("available_primary_logs", [])),
                    'missing_logs': len(data_completeness.get("missing_primary_logs", [])),
                    'derived_logs': len(analysis.get("derived_logs_computed", [])),
                    'lithology_present': analysis.get("ground_truth_lithology_present", False),
                    'core_data_present': analysis.get("core_k_present", False)
                }
    
    return summary


def format_well_comparison_text(wells_data: Dict[str, Dict], formation_name: str, 
                               analysis_focus: str = "general", depth_unit: str = "m") -> str:
    """Format a text summary for multi-well comparison."""
    summary = generate_multi_well_summary(wells_data, formation_name)
    
    text_lines = []
    text_lines.append(f"Multi-Well Analysis Summary for Formation {formation_name}")
    text_lines.append(f"Wells analyzed: {', '.join(summary['well_names'])} ({summary['number_of_wells']} wells)")
    
    # Depth and thickness comparison
    if summary['depth_ranges']:
        text_lines.append("\nDepth and Thickness Comparison:")
        for well, depth_info in summary['depth_ranges'].items():
            text_lines.append(
                f"  {well}: {depth_info['start']:.1f}-{depth_info['end']:.1f}{depth_unit} "
                f"(thickness: {depth_info['thickness']:.1f}{depth_unit})"
            )
    
    # Common logs
    if summary['common_logs']:
        text_lines.append(f"\nCommon logs available across all wells: {', '.join(summary['common_logs'][:10])}")
        if len(summary['common_logs']) > 10:
            text_lines.append(f"  ... and {len(summary['common_logs']) - 10} more logs")
    
    # Data quality
    text_lines.append("\nData Quality Summary:")
    for well, quality in summary['data_quality_summary'].items():
        text_lines.append(f"  {well}: {quality['available_logs']} available logs, "
                         f"{'lithology data present' if quality['lithology_present'] else 'no lithology data'}, "
                         f"{'core data present' if quality['core_data_present'] else 'no core data'}")
    
    return "\n".join(text_lines)


def validate_multi_well_context(context_data: Dict[str, Any]) -> bool:
    """Validate multi-well context data structure."""
    required_keys = ["well_names", "formation_name", "wells_data", "multi_well_summary"]
    
    if not all(key in context_data for key in required_keys):
        return False
    
    # Check that we have data for each well
    well_names = context_data.get("well_names", [])
    wells_data = context_data.get("wells_data", {})
    
    if len(well_names) < 2:
        return False
    
    for well_name in well_names:
        if well_name not in wells_data:
            return False
    
    return True


def extract_key_statistics_for_comparison(wells_data: Dict[str, Dict], formation_name: str,
                                        key_logs: List[str] = None) -> Dict:
    """Extract key statistics for multi-well comparison."""
    if key_logs is None:
        key_logs = ["GR", "RHOB", "NPHI", "RDEP", "PHIE_AVG", "PERM_TIXIER"]
    
    comparison_data = {}
    
    for log_name in key_logs:
        log_comparison = compare_well_statistics(wells_data, formation_name, log_name)
        if log_comparison['wells_comparison']:
            comparison_data[log_name] = log_comparison
    
    return comparison_data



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

def _build_data_available_section(well_names: List[str], formation_name: str, context_data: Dict[str, Any]) -> List[str]:
    """Build data available section with simple JSON dumps and clear well headers, handling both single and list formats."""
    
    well_list_str = ", ".join(well_names)
    
    data_available_lines = [
        f"- Formation: {formation_name}, Multi-Well Analysis: {well_list_str}",
        f"- Number of Wells Analyzed: {len(well_names)}"
    ]
    
    # Add well depth ranges if available
    if "well_depth_ranges" in context_data:
        well_depth_ranges = context_data["well_depth_ranges"]
        data_available_lines.append(f"- Well Depth Ranges: {json.dumps(well_depth_ranges, default=str)}")
    
    # Dump wells_data with clear headers for each well
    if "wells_data" in context_data:
        wells_data = context_data["wells_data"]
        
        for well_name in well_names:
            if well_name in wells_data:
                well_data = wells_data[well_name]
                
                data_available_lines.append(f"\n**=== WELL {well_name} DATA IN FORMATION {formation_name} ===**")
                
                # Check if well_data is a list of lithology intervals or single formation data
                if isinstance(well_data, list):
                    # Handle list format: multiple lithology intervals
                    data_available_lines.append(f"- Number of lithological intervals: {len(well_data)}")
                    
                    # Organize by zones for summary
                    zones_summary = {}
                    for i, interval in enumerate(well_data):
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
                well_data, _nu = _notes_union_intervals(well_data)
                if _nu:
                    data_available_lines.append(_NOTES_UNION_HEADER)
                    data_available_lines.append(json.dumps(_nu))
                data_available_lines.append(json.dumps(well_data))
                data_available_lines.append(f"**=== END OF WELL {well_name} DATA ===**")
    
    return data_available_lines

def extract_well_formation_and_zone_from_context(context_data: Dict[str, Any]) -> Tuple[str, str, str]:
    """Extract the formation name, well names, and zone information from multi-well context data."""
    print("Multi-well context data keys:", context_data.keys())
    
    # Get formation name
    formation_name = context_data.get("formation_name", "Unknown_Formation")
    
    # Get well names
    well_names = context_data.get("well_names", [])
    well_names_str = ", ".join(well_names) if well_names else "Unknown_Wells"
    
    # Extract zone information from wells_data
    zones_found = set()
    if "wells_data" in context_data:
        wells_data = context_data["wells_data"]
        
        for well_name, well_data in wells_data.items():
            # Check if well_data is a list of intervals (new format)
            if isinstance(well_data, list):
                for interval in well_data:
                    zone_info = interval.get("zone_info", {})
                    interval_zone_name = zone_info.get("name", "NO-ZONE")
                    if interval_zone_name and interval_zone_name != "NO-ZONE":
                        zones_found.add(interval_zone_name)
            # Check traditional format
            elif "analysis_results" in well_data and "zone_info" in well_data["analysis_results"]:
                zone_info = well_data["analysis_results"]["zone_info"]
                zone_name = zone_info.get("name", "NO-ZONE")
                if zone_name and zone_name != "NO-ZONE":
                    zones_found.add(zone_name)
    
    # Create zone name string
    if zones_found:
        if len(zones_found) == 1:
            zone_name = list(zones_found)[0]
        else:
            zone_name = f"MULTI-ZONE({','.join(sorted(zones_found))})"
        print(f"Found zone info across wells: {zone_name}")
    else:
        zone_name = "NO-ZONE"
    
    print(f"Extracted - Formation: {formation_name}, Wells: {well_names_str}, Zones: {zone_name}")
    
    return formation_name, well_names_str, zone_name

# Additional utility functions for specific analysis types
def get_porosity_logs() -> List[str]:
    """Get standard porosity-related log names."""
    return ["PHIE_AVG", "PHI_D", "NPHI", "PHIN_SHC", "PHID_SHC", "DRHO"]


def get_permeability_logs() -> List[str]:
    """Get standard permeability-related log names."""
    return ["PERM_TIXIER", "PERM_WYK_EXP", "PERM_COATES", "PERM_TIMUR", 
            "PERM_MORRIS_BIGGS_MODIFIED", "K_CORE", "RQI", "FZI"]


def get_saturation_logs() -> List[str]:
    """Get standard saturation-related log names."""
    return ["SW_ARCHIE", "RDEP", "RXO", "RMED", "BVW"]


def get_lithology_logs() -> List[str]:
    """Get standard lithology-related log names."""
    return ["GR", "VSHALE_GR", "RHOB", "NPHI", "SP", "DTC", "DTS", "Lithology Attribute"]


def get_analysis_specific_logs(analysis_type: str) -> List[str]:
    """Get logs specific to an analysis type."""
    log_mapping = {
        "porosity": get_porosity_logs(),
        "permeability": get_permeability_logs(),
        "saturation": get_saturation_logs(),
        "lithology": get_lithology_logs(),
        "numerical": []  # Use all available logs
    }
    
    return log_mapping.get(analysis_type.lower(), [])
