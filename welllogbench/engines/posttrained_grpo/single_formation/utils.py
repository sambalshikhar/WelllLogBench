"""
Shared utility functions for single-formation well log QA generation.

This module contains common utility functions used across different
single-formation QA generation components.
"""

import re
import base64
import json
import numpy as np
import pandas as pd
from typing import Optional, Any, Dict, List, Tuple
import os
from collections import defaultdict
from typing import Any, Dict, List
    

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
        formation_info["min_depth"] = formation_info["start"]
        formation_info["max_depth"] = formation_info["end"]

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

def extract_log_statistics(formation_data: Dict[str, Any]) -> Dict[str, Any]:
    """Extract and organize log statistics from formation data."""
    if "analysis_results" not in formation_data:
        return {}
    
    statistics = formation_data["analysis_results"].get("statistics", {})
    organized_stats = {}
    
    for log_name, log_stats in statistics.items():
        if isinstance(log_stats, dict):
            # Clean and organize the statistics
            clean_stats = {}
            for stat_key, stat_value in log_stats.items():
                if isinstance(stat_value, (int, float)) and not (np.isnan(stat_value) if isinstance(stat_value, float) else False):
                    clean_stats[stat_key] = stat_value
                elif stat_value is not None:
                    clean_stats[stat_key] = stat_value
            
            if clean_stats:
                organized_stats[log_name] = clean_stats
    
    return organized_stats


def get_formation_depth_info(formation_data: Dict[str, Any]) -> Dict[str, float]:
    """Extract depth information from formation data."""
    formation_info = formation_data.get("formation_info", {})
    
    depth_info = {
        "start": formation_info.get("start", formation_info.get("min_depth", 0)),
        "end": formation_info.get("end", formation_info.get("max_depth", 0)),
        "thickness": formation_info.get("thickness", 0)
    }
    
    # Calculate thickness if not provided
    if depth_info["thickness"] == 0 and depth_info["end"] > depth_info["start"]:
        depth_info["thickness"] = depth_info["end"] - depth_info["start"]
    
    return depth_info


def analyze_log_quality(formation_data: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze the quality and completeness of log data for a formation."""
    statistics = formation_data.get("analysis_results", {}).get("statistics", {})
    data_completeness = formation_data.get("analysis_results", {}).get("data_completeness", {})
    
    quality_analysis = {
        "total_logs": len(statistics),
        "available_logs": list(statistics.keys()),
        "log_coverage": {},
        "data_quality_score": 0,
        "issues": [],
        "recommendations": []
    }
    
    # Analyze each log
    valid_logs = 0
    total_points = 0
    
    for log_name, log_stats in statistics.items():
        if isinstance(log_stats, dict):
            count = log_stats.get("count", 0)
            mean_val = log_stats.get("mean")
            std_val = log_stats.get("std")
            
            log_quality = {
                "count": count,
                "has_valid_data": count > 0 and mean_val is not None,
                "completeness": min(100, (count / 1000) * 100) if count > 0 else 0  # Assuming 1000 is good coverage
            }
            
            if log_quality["has_valid_data"]:
                valid_logs += 1
                total_points += log_quality["completeness"]
            
            quality_analysis["log_coverage"][log_name] = log_quality
    
    # Calculate overall quality score
    if valid_logs > 0:
        quality_analysis["data_quality_score"] = min(100, total_points / valid_logs)
    
    # Generate recommendations
    if quality_analysis["data_quality_score"] < 50:
        quality_analysis["issues"].append("Low overall data quality")
        quality_analysis["recommendations"].append("Review data acquisition and processing")
    
    if valid_logs < 3:
        quality_analysis["issues"].append("Limited log suite")
        quality_analysis["recommendations"].append("Consider acquiring additional log types")
    
    # Check for common logs
    common_logs = ["GR", "NPHI", "RHOB", "RT"]
    missing_common = []
    for common_log in common_logs:
        if not any(common_log in log_name.upper() for log_name in statistics.keys()):
            missing_common.append(common_log)
    
    if missing_common:
        quality_analysis["recommendations"].append(f"Consider acquiring missing common logs: {missing_common}")
    
    return quality_analysis


def format_statistics_for_display(statistics: Dict[str, Any], max_decimals: int = 3) -> Dict[str, Any]:
    """Format statistics for clean display, rounding floats and handling special values."""
    formatted_stats = {}
    
    for log_name, log_stats in statistics.items():
        if isinstance(log_stats, dict):
            formatted_log_stats = {}
            for stat_key, stat_value in log_stats.items():
                if isinstance(stat_value, float):
                    if np.isnan(stat_value) or np.isinf(stat_value):
                        formatted_log_stats[stat_key] = None
                    else:
                        formatted_log_stats[stat_key] = round(stat_value, max_decimals)
                elif isinstance(stat_value, (int, str)):
                    formatted_log_stats[stat_key] = stat_value
                else:
                    formatted_log_stats[stat_key] = str(stat_value) if stat_value is not None else None
            
            formatted_stats[log_name] = formatted_log_stats
        else:
            formatted_stats[log_name] = log_stats
    
    return formatted_stats


def validate_qa_pair_structure(qa_pair: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the structure of a generated QA pair."""
    required_fields = [
        "qa_id", "question", "answer", "formation_name_analyzed",
        "main_category", "sub_category", "well_name"
    ]
    
    validation_result = {
        "valid": True,
        "missing_fields": [],
        "issues": [],
        "warnings": []
    }
    
    # Check required fields
    for field in required_fields:
        if field not in qa_pair:
            validation_result["missing_fields"].append(field)
            validation_result["valid"] = False
    
    # Check field content
    if "question" in qa_pair:
        question = qa_pair["question"]
        if not question or len(question.strip()) < 10:
            validation_result["issues"].append("Question too short or empty")
            validation_result["valid"] = False
    
    if "answer" in qa_pair:
        answer = qa_pair["answer"]
        if not answer or len(answer.strip()) < 20:
            validation_result["issues"].append("Answer too short or empty")
            validation_result["valid"] = False
    
    # Check for formation reference
    if "formation_name_analyzed" in qa_pair and "question" in qa_pair:
        formation_name = qa_pair["formation_name_analyzed"]
        question = qa_pair["question"]
        if formation_name not in question:
            validation_result["warnings"].append("Formation name not explicitly mentioned in question")
    
    return validation_result


def generate_qa_summary_report(qa_pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate a summary report for a collection of QA pairs."""
    if not qa_pairs:
        return {"error": "No QA pairs provided"}
    
    # Basic statistics
    total_pairs = len(qa_pairs)
    formations = list(set(qa.get("formation_name_analyzed", "") for qa in qa_pairs))
    categories = list(set(qa.get("main_category", "") for qa in qa_pairs))
    subcategories = list(set(qa.get("sub_category", "") for qa in qa_pairs))
    
    # Audit results
    audit_verdicts = [qa.get("final_audit_verdict", "unknown") for qa in qa_pairs]
    kept_pairs = sum(1 for verdict in audit_verdicts if verdict == "keep")
    
    # Question/Answer lengths
    question_lengths = [len(qa.get("question", "")) for qa in qa_pairs]
    answer_lengths = [len(qa.get("answer", "")) for qa in qa_pairs]
    
    summary = {
        "total_qa_pairs": total_pairs,
        "formations_covered": len(formations),
        "formation_list": formations,
        "categories_used": len(categories),
        "category_list": categories,
        "subcategories_used": len(subcategories),
        "audit_success_rate": (kept_pairs / total_pairs * 100) if total_pairs > 0 else 0,
        "average_question_length": np.mean(question_lengths) if question_lengths else 0,
        "average_answer_length": np.mean(answer_lengths) if answer_lengths else 0,
        "audit_verdict_distribution": {
            verdict: audit_verdicts.count(verdict) for verdict in set(audit_verdicts)
        },
        "category_distribution": {
            category: sum(1 for qa in qa_pairs if qa.get("main_category") == category)
            for category in categories
        },
        "formation_distribution": {
            formation: sum(1 for qa in qa_pairs if qa.get("formation_name_analyzed") == formation)
            for formation in formations
        }
    }
    
    return summary


def export_qa_pairs_to_formats(qa_pairs: List[Dict[str, Any]], base_filename: str) -> Dict[str, str]:
    """Export QA pairs to multiple formats (JSON, CSV, TXT)."""
    import csv
    import os
    
    results = {}
    
    try:
        # JSON format (already handled by main class)
        json_filename = f"{base_filename}.json"
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, indent=2, default=custom_serializer, ensure_ascii=False)
        results["json"] = json_filename
        
        # CSV format for tabular analysis
        csv_filename = f"{base_filename}.csv"
        if qa_pairs:
            with open(csv_filename, 'w', newline='', encoding='utf-8') as f:
                # Get all possible field names
                all_fields = set()
                for qa in qa_pairs:
                    all_fields.update(qa.keys())
                
                writer = csv.DictWriter(f, fieldnames=sorted(all_fields))
                writer.writeheader()
                
                for qa in qa_pairs:
                    # Clean the data for CSV
                    clean_qa = {}
                    for key, value in qa.items():
                        if isinstance(value, (list, dict)):
                            clean_qa[key] = json.dumps(value, default=custom_serializer)
                        else:
                            clean_qa[key] = value
                    writer.writerow(clean_qa)
        
        results["csv"] = csv_filename
        
        # TXT format for human reading
        txt_filename = f"{base_filename}.txt"
        with open(txt_filename, 'w', encoding='utf-8') as f:
            f.write("SINGLE FORMATION QA PAIRS EXPORT\n")
            f.write("=" * 50 + "\n\n")
            
            for i, qa in enumerate(qa_pairs, 1):
                f.write(f"QA PAIR #{i}\n")
                f.write("-" * 20 + "\n")
                f.write(f"ID: {qa.get('qa_id', 'N/A')}\n")
                f.write(f"Formation: {qa.get('formation_name_analyzed', 'N/A')}\n")
                f.write(f"Well: {qa.get('well_name', 'N/A')}\n")
                f.write(f"Category: {qa.get('main_category', 'N/A')} / {qa.get('sub_category', 'N/A')}\n")
                f.write(f"Difficulty: {qa.get('difficulty_requested_for_generation', 'N/A')}\n")
                f.write(f"Audit Verdict: {qa.get('final_audit_verdict', 'N/A')}\n\n")
                
                f.write("QUESTION:\n")
                f.write(qa.get('question', 'No question available') + "\n\n")
                
                f.write("ANSWER:\n")
                f.write(qa.get('answer', 'No answer available') + "\n\n")
                
                f.write("DATA SUPPORT:\n")
                f.write(qa.get('summarized_evidence_generated_by_llm', 'No data support available') + "\n\n")
                
                f.write("=" * 50 + "\n\n")
        
        results["txt"] = txt_filename
        
    except Exception as e:
        results["error"] = str(e)
    
    return results


def extract_formation_and_well_from_context(context_data: Dict[str, Any]) -> Tuple[str, str]:
    """Extract the formation name and well name from context data, removing zone suffix."""
    # print("Context data keys:", context_data.keys())
    if not context_data:
        return "", ""
    formation_name = context_data["formation_name"].split("_")[0]
    well_name = context_data["well_name"] 
    return formation_name, well_name


def load_lithology_group_data(formation_name: str, category: str, well_name: str, lithology_files_path: str = None, generate_question_only: bool = False) -> Dict[str, Any]:
    """Load all lithology group data for a given formation from the directory structure: 
    prompt_stats/{category_label}/{well_name}/{FORMATION_NAME}_{LITHOLOGY_GROUP}.json"""
    
    lithology_group_data = {}
    
    # Map category to directory label
    if "POROSITY" in category:
        category_label = "porosity"
    elif "PERMEABILITY" in category:
        category_label = "permeability"
    elif "NUMERICAL" in category:
        category_label = "numerical"
    elif "SATURATION" in category:
        category_label = "saturation"
    else:
        category_label = "lithology"

    if lithology_files_path is None:
        # lithology_files_path = os.path.join("prompt_stats_train","single_formation",category_label, well_name)
        lithology_files_path = os.path.join("prompt_stats_geolink_corrected","single_formation",category_label, well_name)
        # lithology_files_path = os.path.join("prompt_stats_danish","single_formation",category_label, well_name)
        # lithology_files_path = os.path.join("prompt_stats_costa","single_formation",category_label, well_name)

    if os.path.exists(lithology_files_path):
        # welllogbench: filename-sorted = the order the published runs saw (their filesystem listed these dirs sorted; raw
        # os.listdir order is filesystem-dependent and changed the group order in prompts after a fresh unpack)
        filenames = sorted(os.listdir(lithology_files_path))[:1] if generate_question_only else sorted(os.listdir(lithology_files_path))
        for filename in filenames:
            if filename.endswith(".json") and filename.startswith(f"{formation_name}_"):
                # Extract lithology group name from pattern: FORMATION_NAME_LITHOLOGY_GROUP.json
                base_name = filename.replace(".json", "")
                
                # Remove formation name and underscore to get lithology group name
                if base_name.startswith(f"{formation_name}_"):
                    lithology_group_name = base_name[len(formation_name) + 1:]  # +1 for the underscore
                    
                    file_path = os.path.join(lithology_files_path, filename)
                    
                    try:
                        with open(file_path, 'r') as f:
                            group_content = json.load(f)
                            # Minify whitespace to reduce token size
                            lithology_group_data[lithology_group_name] = minify_whitespace(group_content)
                    except (json.JSONDecodeError, IOError) as e:
                        print(f"Warning: Could not load {filename}: {e}")
    else:
        print(f"Warning: Lithology group files directory not found: {lithology_files_path}")
    
    # SORT_LITH_FILES (2026-08-17, gs720 alignment): the gs480-format training parquets order
    # intervals by (start_depth, end_depth, group name) — group_sort_key in
    # build_kimi_single_v2_gs480_parquet.py. Env-gated; unset = historical listdir order.
    if os.environ.get("SORT_LITH_FILES") and isinstance(lithology_group_data, dict):
        def _gsk(item):
            g, block = item
            a = (block.get("analysis_results") or {}) if isinstance(block, dict) else {}
            info = a.get("lithology_group_info") or {}
            st, en = info.get("start_depth"), info.get("end_depth")
            fnum = lambda x: float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else float("inf")
            return (fnum(st), fnum(en), str(a.get("lithology group") or ""))
        lithology_group_data = dict(sorted(lithology_group_data.items(), key=_gsk))
    return lithology_group_data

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

def extract_relevant_data_from_context(context, base_keys, statistics_keys, analysis_keys):
    """
    Extracts relevant data from the context dictionary using the provided keys.
    Copies all keys from the original context, but for statistics and analysis_summary,
    only includes the requested keys.
    """
    def get_nested(d, key_path):
        keys = key_path.split('.')
        for k in keys:
            if isinstance(d, dict) and k in d:
                d = d[k]
            else:
                return None
        return d

    extracted = {}
    for well, data in context.items():
        # Start with a shallow copy of the original data
        well_dict = {k: v for k, v in data.items() if k != 'analysis_results'}

        # Handle analysis_results
        analysis_results = data.get('analysis_results', {})
        new_analysis_results = {}

        # Copy all keys in analysis_results except statistics and analysis_summary
        for k, v in analysis_results.items():
            if k not in ['statistics', 'analysis_summary']:
                new_analysis_results[k] = v

        # Handle statistics
        new_statistics = {}
        for key in statistics_keys:
            parts = key.split('.')
            if len(parts) == 2 and parts[0] == 'statistics':
                stat_name = parts[1]
                value = get_nested(analysis_results.get('statistics', {}), stat_name)
                new_statistics[stat_name] = value
        new_analysis_results['statistics'] = new_statistics

        # Handle analysis_summary
        new_analysis_summary = {}
        for key in analysis_keys:
            parts = key.split('.')
            if len(parts) >= 2 and parts[0] == 'analysis_summary':
                d = new_analysis_summary
                for i, k in enumerate(parts[1:]):
                    if i == len(parts[1:]) - 1:
                        value = get_nested(analysis_results.get('analysis_summary', {}), '.'.join(parts[1:]))
                        d[k] = value
                    else:
                        if k not in d or not isinstance(d[k], dict):
                            d[k] = {}
                        d = d[k]
        new_analysis_results['analysis_summary'] = new_analysis_summary

        # Add analysis_results to well_dict
        well_dict['analysis_results'] = new_analysis_results

        extracted[well] = well_dict
    return extracted
    

# def get_json_keys_structure(data: Dict[Any, Any], prefix: str = "", max_depth: int = 4, current_depth: int = 0) -> List[str]:
#     """
#     Get a list of all available key paths in the JSON structure
    
#     Args:
#         data: The JSON data
#         prefix: Current key path prefix
#         max_depth: Maximum depth to traverse
#         current_depth: Current traversal depth
        
#     Returns:
#         List of all key paths
#     """
#     if current_depth >= max_depth:
#         return [prefix] if prefix else []
    
#     keys = []
    
#     if isinstance(data, dict):
#         for key, value in data.items():
#             current_path = f"{prefix}.{key}" if prefix else key
            
#             if isinstance(value, dict):
#                 # Add the current path
#                 keys.append(current_path)
#                 # Recursively get nested keys
#                 keys.extend(get_json_keys_structure(value, current_path, max_depth, current_depth + 1))
#             else:
#                 # For non-dict values, just add the path
#                 keys.append(current_path)

#     return keys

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

def find_all_flattened_nested_key_paths(
    d: dict, target_keys: list, prefix: str = "", max_depth: int = None
) -> list:
    """
    For each target key, return all flattened key paths to its nested keys, up to max_depth.
    If max_depth is None, search all depths.
    """
    paths = []
    for k, v in d.items():
        current_path = f"{prefix}.{k}" if prefix else k
        if k in target_keys and isinstance(v, dict):
            def collect_paths(subdict, subprefix, depth):
                subpaths = []
                if max_depth is not None and depth > max_depth:
                    return subpaths
                for subk, subv in subdict.items():
                    subpath = f"{subprefix}.{subk}"
                    if isinstance(subv, dict) and (max_depth is None or depth < max_depth):
                        subpaths.extend(collect_paths(subv, subpath, depth + 1))
                    else:
                        subpaths.append(subpath)
                return subpaths
            paths.extend(collect_paths(v, current_path, 1))
        elif isinstance(v, dict):
            paths.extend(find_all_flattened_nested_key_paths(v, target_keys, current_path, max_depth))
    return paths

def _build_lithology_interval_data_section(
    lithology_group_data: Dict[str, Any],
    formation_name: str,
    depth_unit: str = "m",
) -> List[str]:
    """Build the comprehensive data available section for all lithological intervals in the formation,
    including zone context when available."""
    data_lines = []

    if not lithology_group_data:
        data_lines.append("No lithological interval data available for this formation.")
        return data_lines

    # NOTES_UNION (2026-10-09 K2H gs200 pilot, user-approved): derived_log_computation_notes are copied into every lithology group;
    # NOTES_UNION=1 states the union of all unique note lines (first-appearance order) ONCE above the intervals and replaces each
    # group's copy with a pointer. Env-gated; OFF = byte-identical.
    _notes_union = None
    if os.environ.get("NOTES_UNION") and isinstance(lithology_group_data, dict):
        import copy as _copy
        _seen, _union, _new = set(), [], {}
        for _g, _c in lithology_group_data.items():
            _dc = ((_c.get("analysis_results") or {}).get("data_completeness") or {}) if isinstance(_c, dict) else {}
            _notes = _dc.get("derived_log_computation_notes") if isinstance(_dc, dict) else None
            if isinstance(_notes, list) and _notes:
                for _n in _notes:
                    _k = _n if isinstance(_n, str) else json.dumps(_n, sort_keys=True)
                    if _k not in _seen:
                        _seen.add(_k); _union.append(_n)
                _c = _copy.deepcopy(_c)
                _c["analysis_results"]["data_completeness"]["derived_log_computation_notes"] = "see FORMATION PROCESSING NOTES above"
            _new[_g] = _c
        if _union:
            lithology_group_data, _notes_union = _new, _union

    data_lines.append(f"FORMATION {formation_name.upper()} - COMPREHENSIVE LITHOLOGICAL DEPTH INTERVAL ANALYSIS:")
    data_lines.append(f"Total lithological intervals identified: {len(lithology_group_data)}")
    if _notes_union:
        data_lines.append("FORMATION PROCESSING NOTES (derived-log computation notes for this formation: the union of the notes of all lithological intervals below, each unique note stated once; each interval's derived_log_computation_notes refers here):")
        data_lines.append(json.dumps(minify_whitespace(_notes_union)))

    # --- helpers ---
    def _is_num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    def _fmt_depth(x, ndp=1):
        return f"{x:.{ndp}f}" if _is_num(x) else "Unknown"

    def _fmt_range(a, b, unit="m/ft", ndp=1):
        if _is_num(a) and _is_num(b):
            return f"{a:.{ndp}f}-{b:.{ndp}f} {unit}"
        return "Unknown"

    for group_name, group_content in lithology_group_data.items():
        print(f"Processing lithological interval - {group_name}")

        if isinstance(group_content, dict):
            # Pull core sections
            analysis_results = group_content.get("analysis_results", {})
            lithology_info = analysis_results.get("lithology_group_info", {})
            lithology_type = (analysis_results.get("lithology") or "Unknown").title()

            # Interval depths (from lithology_group_info)
            start_depth = lithology_info.get("start_depth", "Unknown")
            end_depth = lithology_info.get("end_depth", "Unknown")
            interval_range = _fmt_range(start_depth, end_depth, unit=depth_unit, ndp=1)
            interval_thk = lithology_info.get("thickness", "Unknown")
            interval_thk_str = f"{interval_thk:.1f} {depth_unit}" if _is_num(interval_thk) else "Unknown"

            # Zone info (top-level preferred), plus any zone name mirrored in analysis_results
            zone_info = group_content.get("zone_info", {}) or {}
            zone_name = zone_info.get("name") or analysis_results.get("zone_name")
            zone_min = zone_info.get("min_depth", "Unknown")
            zone_max = zone_info.get("max_depth", "Unknown")
            zone_thk = zone_info.get("thickness", "Unknown")
            zone_range = _fmt_range(zone_min, zone_max, unit=depth_unit, ndp=1)
            zone_thk_str = f"{zone_thk:.1f} {depth_unit}" if _is_num(zone_thk) else "Unknown"

            # Formation bounds (optional nicety if present in the group)
            formation_info = group_content.get("formation_info", {}) or {}
            f_min = formation_info.get("min_depth", "Unknown")
            f_max = formation_info.get("max_depth", "Unknown")
            f_range = _fmt_range(f_min, f_max, unit=depth_unit, ndp=1)
            f_thk = formation_info.get("thickness", "Unknown")
            f_thk_str = f"{f_thk:.1f} {depth_unit}" if _is_num(f_thk) else "Unknown"

            # --- Build a richer header line ---
            header_parts = [f"{lithology_type} interval ({interval_range}; {interval_thk_str})"]
            if zone_name:
                header_parts.append(f"Zone {zone_name} ({zone_range}; {zone_thk_str})")
            if formation_info:
                header_parts.append(f"within formation bounds [{f_range}; {f_thk_str}]")

            header_line = " | ".join(header_parts)

            data_lines.append(f"\n--- {header_line.upper()} ---")

            # Dump the complete JSON content with minified whitespace (unchanged)
            minified_content = minify_whitespace(group_content)
            content_json = json.dumps(minified_content)
            data_lines.append(content_json)

        else:
            # Fallback for non-dict content
            data_lines.append(f"  Non-standard data format: {str(group_content)}")

    return data_lines


def generate_jsonl(folder, prompt_batch, batch_idx, is_question: bool = True):
    batch_filename = os.path.join(folder, f"batch_{batch_idx}.jsonl")
    with open(batch_filename, 'w') as f:
        for idx, item in enumerate(prompt_batch):
            if is_question:
                request_id = f"batch_{batch_idx}_{item.get('formation_name', 'formation')}_{item.get('main_category', 'main')}_{item.get('sub_category', 'sub')}_q_{idx}"
                messages = [
                        {"role": "system", "content": item['system_message']},
                        {"role": "user", "content": item["user_prompt"]}
                    ]
                f.write(json.dumps({
                    "custom_id": request_id, 
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "gemini-2.5-pro",
                        "messages": messages
                    }
                }) + "\n")
            else:
                request_id = f"batch_{batch_idx}_{item.get('formation_name', 'formation')}_q_{idx}"
                if 'feature_selection' in item.keys():
                    for key in ['statistics', 'analysis_summary']:
                        request_id = f"{request_id}_feature_selection_{key}"
                        messages = [
                            {"role": "system", "content": item['feature_selection'][key]['system_message']},
                            {"role": "user", "content": item['feature_selection'][key]["user_prompt"]}
                        ]
                        f.write(json.dumps({
                        "custom_id": request_id, 
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": "gemini-2.5-pro",
                            "messages": messages
                        }}) + "\n")
                else:
                    messages = [
                        {"role": "system", "content": item['system_message']},
                        {"role": "user", "content": item["user_prompt"]}
                    ]
                    f.write(json.dumps({
                    "custom_id": request_id, 
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": "gemini-2.5-pro",
                        "messages": messages
                    }}) + "\n")
            
    return batch_filename
