"""
Modified Multi-Well QA Generator with Auto-Discovery and Incremental Saving

This file demonstrates auto-discovery of wells and random selection of multiple
well combinations to generate diverse QA pairs with incremental saving.
"""

import os
os.environ['TIKTOKEN_CACHE_DIR'] = os.path.join(os.path.dirname(__file__), '..', 'assets', 'tiktoken')
import re
import json
import random
import threading
import pandas as pd
import traceback
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
from datetime import datetime
from multi_well.qa_generator import MultiWellQAGenerator
from multi_well.category_map_multiwell import (
    porosity_multi_well_categories, 
    permeability_multi_well_categories, 
    saturation_multi_well_categories,
    numerical_statistical_multi_well_categories, 
    lithology_multi_well_categories,
    hydrocarbon_multi_well_categories
)
import ast
from filelock import FileLock
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor


def setup_environment():
    """Set up environment variables and API configuration."""
    # Set OpenAI API key (replace with your actual key)

    #OPENAI API KEY
    # os.environ["OPENAI_API_ENDPOINT"] = "https://api.openai.com/v1"

    os.environ.setdefault("OPENAI_API_KEY", "abc")
    
    # Set API delays to avoid rate limiting
    os.environ.setdefault("OPENAI_API_DELAY_SECONDS_SHORT", "2.0")
    os.environ.setdefault("OPENAI_API_DELAY_SECONDS_MAIN", "2.0")
    os.environ.setdefault("OPENAI_API_DELAY_SECONDS_RETRY", "2.0")
    
    # os.environ.setdefault("OPENAI_MODEL", "Qwen/Qwen3-Next-80B-A3B-Instruct")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "Qwen/Qwen3-Next-80B-A3B-Instruct")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "Qwen/Qwen3-Next-80B-A3B-Instruct")

    # os.environ.setdefault("OPENAI_MODEL", "meta-llama/Llama-4-Scout-17B-16E-Instruct")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "meta-llama/Llama-4-Scout-17B-16E-Instruct")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "meta-llama/Llama-4-Scout-17B-16E-Instruct")

    # os.environ.setdefault("OPENAI_MODEL", "meta-llama/Llama-3.3-70B-Instruct")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "meta-llama/Llama-3.3-70B-Instruct")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "meta-llama/Llama-3.3-70B-Instruct")

    # os.environ.setdefault("OPENAI_MODEL", "nvidia/Llama-3_3-Nemotron-Super-49B-v1_5")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "nvidia/Llama-3_3-Nemotron-Super-49B-v1_5")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "nvidia/Llama-3_3-Nemotron-Super-49B-v1_5")

    # os.environ.setdefault("OPENAI_MODEL", "LLM360/K2-V2-Instruct")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "LLM360/K2-V2-Instruct")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "LLM360/K2-V2-Instruct")
    
    # os.environ.setdefault("OPENAI_MODEL", "mistralai/Ministral-3-8B-Instruct-2512")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "mistralai/Ministral-3-8B-Instruct-2512")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "mistralai/Ministral-3-8B-Instruct-2512")

    # os.environ.setdefault("OPENAI_MODEL", "Qwen/Qwen3-Next-80B-A3B-Instruct")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "Qwen/Qwen3-Next-80B-A3B-Instruct")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "Qwen/Qwen3-Next-80B-A3B-Instruct")

    # os.environ.setdefault("OPENAI_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "meta-llama/Llama-3.1-8B-Instruct")

    # os.environ.setdefault("OPENAI_MODEL", "Qwen/Qwen3-8B")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "Qwen/Qwen3-8B")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "Qwen/Qwen3-8B")

    # os.environ.setdefault("OPENAI_MODEL", "mistralai/Mistral-Small-3.1-24B-Instruct-2503")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "mistralai/Mistral-Small-3.1-24B-Instruct-2503")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "mistralai/Mistral-Small-3.1-24B-Instruct-2503")

    os.environ.setdefault("OPENAI_MODEL", "Qwen/Qwen3-32B")
    os.environ.setdefault("OPENAI_AUDIT_MODEL", "Qwen/Qwen3-32B")
    os.environ.setdefault("OPENAI_REVISION_MODEL", "Qwen/Qwen3-32B")

    # os.environ.setdefault("OPENAI_MODEL", "openrouter-qwen/qwen3-vl-8b-instruct")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "openrouter-qwen/qwen3-vl-8b-instruct")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "openrouter-qwen/qwen3-vl-8b-instruct")

    # os.environ.setdefault("OPENAI_MODEL", "gpt-5")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "gpt-5")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "gpt-5")

    # os.environ.setdefault("OPENAI_MODEL", "lora-llama3-70b-checkpoint")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "lora-llama3-70b-checkpoint")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "lora-llama3-70b-checkpoint")


    # os.environ.setdefault("OPENAI_MODEL", "gemini-3.5-flash")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "gemini-3.5-flash")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "gemini-3.5-flash")
    
    os.environ.setdefault("MAX_REVISION_ATTEMPTS", "1")


class IncrementalMultiWellQAGenerator:
    """Class to handle incremental saving of multi-well QA pairs with batching and file locking."""

    def __init__(self, output_filename: str, category: str, batch_size: int = 1):
        self.output_filename = output_filename
        self.lock_filename = os.path.splitext(output_filename)[0] + ".lock"
        self.category = category
        self.batch_size = batch_size
        self._qa_buffer = []
        self._state_lock = threading.Lock()
        self._data = {
            "metadata": {
                "category": category,
                "analysis_type": "multi_well",
                "generation_start": datetime.now().isoformat(),
                "total_pairs": 0,
                "successful_combinations": 0,
                "failed_combinations": 0,
                "generation_log": [],
                "well_combinations_analyzed": [],
                "formations_encountered": {},
                "wells_used": set()
            },
            "qa_pairs": []
        }
        os.makedirs(os.path.dirname(output_filename), exist_ok=True)
        self._initialize_output_file()

    def _serialize_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Return a JSON-serializable copy of the in-memory save structure."""
        metadata = dict(data["metadata"])
        wells_used = metadata.get("wells_used", [])
        if isinstance(wells_used, set):
            metadata["wells_used"] = sorted(wells_used)
        return {
            "metadata": metadata,
            "qa_pairs": list(data["qa_pairs"]),
        }

    def _initialize_output_file(self):
        """Initialize the output JSON file with metadata structure."""
        if not os.path.exists(self.output_filename):
            with FileLock(self.lock_filename):
                with open(self.output_filename, 'w') as f:
                    json.dump(self._serialize_data(self._data), f, indent=2)
            print(f"Initialized output file: {self.output_filename}")
        else:
            self._data = self.load_existing_data()

    def load_existing_data(self) -> Dict[str, Any]:
        """Load existing data from the output file."""
        try:
            with open(self.output_filename, 'r') as f:
                data = json.load(f)
                # Convert wells_used back to set for internal processing
                if "wells_used" in data["metadata"]:
                    data["metadata"]["wells_used"] = set(data["metadata"]["wells_used"])
                return data
        except (FileNotFoundError, json.JSONDecodeError):
            metadata_copy = self._data["metadata"].copy()
            metadata_copy["wells_used"] = set()
            return {"metadata": metadata_copy, "qa_pairs": []}

    def _flush(self):
        """Flush buffer to disk."""
        with self._state_lock:
            if not self._qa_buffer:
                return
            qa_batch = list(self._qa_buffer)
            self._qa_buffer.clear()
            metadata_snapshot = {}
            for key in [
                "successful_combinations",
                "failed_combinations",
                "generation_log",
                "well_combinations_analyzed",
                "formations_encountered",
                "wells_used",
                "last_updated",
            ]:
                if key in self._data["metadata"]:
                    metadata_snapshot[key] = self._data["metadata"][key]
        # Load latest persisted data and append exactly this batch once while
        # holding the file lock so concurrent worker flushes cannot overwrite
        # each other.
        with FileLock(self.lock_filename):
            data = self.load_existing_data()
            data["qa_pairs"].extend(qa_batch)
            data["metadata"]["total_pairs"] = len(data["qa_pairs"])
            for key, value in metadata_snapshot.items():
                data["metadata"][key] = value
            data_to_save = self._serialize_data(data)
            with open(self.output_filename, 'w') as f:
                json.dump(data_to_save, f, indent=2)
        print(f"✓ Batch saved {len(qa_batch)} QA pairs. Total: {data['metadata']['total_pairs']}")
        # Update internal _data for next round
        with self._state_lock:
            self._data = data

    def save_qa_pairs(self, new_qa_pairs: List[Dict], well_combination: List[str], success: bool = True):
        """Buffer QA pairs and save in batches."""
        should_flush = False
        with self._state_lock:
            data = self._data
            if new_qa_pairs:
                for qa_pair in new_qa_pairs:
                    qa_pair["source_metadata"] = {
                        "well_combination": well_combination,
                        "generation_timestamp": datetime.now().isoformat(),
                        "analysis_type": "multi_well"
                    }
                    # Track formations encountered
                    formation = qa_pair.get('formation_name_analyzed', 'Unknown')
                    if formation not in data["metadata"]["formations_encountered"]:
                        data["metadata"]["formations_encountered"][formation] = 0
                    data["metadata"]["formations_encountered"][formation] += 1
                    # Track wells used
                    for well in well_combination:
                        data["metadata"]["wells_used"].add(well)
                self._qa_buffer.extend(new_qa_pairs)
            # Update metadata
            if success:
                data["metadata"]["successful_combinations"] += 1
                combination_key = "_".join(sorted(well_combination))
                if combination_key not in data["metadata"]["well_combinations_analyzed"]:
                    data["metadata"]["well_combinations_analyzed"].append(combination_key)
            else:
                data["metadata"]["failed_combinations"] += 1
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "well_combination": well_combination,
                "success": success,
                "qa_pairs_generated": len(new_qa_pairs) if new_qa_pairs else 0,
                "formations_in_qa": list({qa.get('formation_name_analyzed', 'Unknown') for qa in new_qa_pairs}) if new_qa_pairs else []
            }
            data["metadata"]["generation_log"].append(log_entry)
            data["metadata"]["last_updated"] = datetime.now().isoformat()
            self._data = data
            # Flush if buffer is full
            should_flush = len(self._qa_buffer) >= self.batch_size
        if should_flush:
            self._flush()

    def get_current_count(self) -> int:
        """Get current number of QA pairs saved (including buffer)."""
        return len(self.load_existing_data()["qa_pairs"]) + len(self._qa_buffer)

    def finalize(self):
        """Flush any remaining QA pairs and finalize file."""
        self._flush()
        with self._state_lock:
            data = self.load_existing_data()
            data["metadata"]["generation_complete"] = datetime.now().isoformat()
            data["metadata"]["final_total_pairs"] = len(data["qa_pairs"])
        # Generate summary statistics
        combination_stats = {}
        formation_stats = {}
        for qa in data["qa_pairs"]:
            well_combo = qa.get('well_names_analyzed', qa.get('source_metadata', {}).get('well_combination', []))
            if isinstance(well_combo, list):
                combo_key = "_".join(sorted(well_combo))
            else:
                combo_key = str(well_combo)
            formation = qa.get('formation_name_analyzed', 'Unknown')
            combination_stats[combo_key] = combination_stats.get(combo_key, 0) + 1
            formation_stats[formation] = formation_stats.get(formation, 0) + 1
        data["metadata"]["summary_stats"] = {
            "qa_pairs_by_combination": combination_stats,
            "formations_mentioned": formation_stats,
            "unique_combinations": len(combination_stats),
            "unique_formations": len(formation_stats),
            "unique_wells": len(data["metadata"]["wells_used"])
        }
        data_to_save = self._serialize_data(data)
        with FileLock(self.lock_filename):
            with open(self.output_filename, 'w') as f:
                json.dump(data_to_save, f, indent=2)
        print(f"\n✓ Generation complete! Final file: {self.output_filename}")
        print(f"  Total QA pairs: {data['metadata']['final_total_pairs']}")
        print(f"  Successful combinations: {data['metadata']['successful_combinations']}")
        print(f"  Failed combinations: {data['metadata']['failed_combinations']}")
        print(f"  Unique well combinations: {len(combination_stats)}")
        print(f"  Unique wells used: {len(data['metadata']['wells_used'])}")
        print(f"  Unique formations encountered: {len(formation_stats)}")
        if combination_stats:
            top_combinations = sorted(combination_stats.items(), key=lambda x: x[1], reverse=True)[:3]
            print(f"  Top combinations: {[f'{combo}({count})' for combo, count in top_combinations]}")
        if formation_stats:
            top_formations = sorted(formation_stats.items(), key=lambda x: x[1], reverse=True)[:3]
            print(f"  Top formations: {[f'{name}({count})' for name, count in top_formations]}")
        
        # Remove lock file after finalization
        try:
            if os.path.exists(self.lock_filename):
                os.remove(self.lock_filename)
                print(f"Lock file removed: {self.lock_filename}")
        except Exception as e:
            print(f"Warning: Could not remove lock file {self.lock_filename}: {e}")
    
def extract_all_names_danish(formation_str):
    """
    Extracts all formation 'name' values from a multi-formation string.
    Returns a list of names (or an empty list if none found).
    """
    if not isinstance(formation_str, str):
        return []
    
    # Find all occurrences of "name: <something>"
    names = re.findall(r'name:\s*([^,]+)', formation_str)
    return [name.strip() for name in names][0]


def load_multiwell_annotated_data(
    eval_dir: str,
    basin: str,
    category: str,
    incremental_saver: Optional[object] = None,
) -> pd.DataFrame:
    """
    Load and normalize multi-well QA data for a given basin + category.

    Parameters
    ----------
    eval_dir : str
        Base directory that contains `qa_pairs_multi_well/`.
        e.g. ".../aligned_geolink/qa_pairs_eval_geolink_aligned"
    basin : str
        Basin name, e.g. "geolink", "danish", "costa".
        (Currently used only for special handling if needed.)
    category : str
        Category string used in the file name, e.g. "train", "val", "test".
    incremental_saver : object, optional
        Object with a `_data` dict that may contain previously saved QA pairs
        under key "qa_pairs". Used to filter out already-annotated questions.

    Returns
    -------
    pd.DataFrame
        DataFrame with a normalized 'formation_name' column.
    """
    basin_lower = basin.lower()

    # Path is uniform across basins; eval_dir is basin-specific root
    json_path = os.path.join(
        eval_dir,
        "qa_pairs_multi_well",
        f"multiwell_{category}_qa_pairs.json",
    )

    raw_data = pd.DataFrame(json.load(open(json_path)))
    print(f"Total {category} questions available before filtering: {len(raw_data)}")

    # Optional filtering of questions already annotated in incremental_saver
    if incremental_saver is not None:
        try:
            prev_qas = incremental_saver._data.get("qa_pairs", [])
            prev_questions = {
                qa_pair["question"]
                for qa_pair in prev_qas
                if isinstance(qa_pair, dict) and "question" in qa_pair
            }
            if prev_questions:
                raw_data = raw_data[~raw_data["question"].isin(prev_questions)]
        except Exception as e:
            print(f"[WARN] Skipping incremental_saver filtering due to error: {e}")

    print(f"Total {category} questions available after filtering: {len(raw_data)}")

    # Figure out which column holds formation info
    candidate_cols = [
        "formation_info",            # GEOLINK multi-well (and often Danish/Costa)
        "formation/formations_info",
        "formation_name",
    ]
    formation_col = None
    for col in candidate_cols:
        if col in raw_data.columns:
            formation_col = col
            break
    if formation_col is None:
        raise KeyError(
            f"Could not find formation column in columns: {list(raw_data.columns)}"
        )

    annotated_data = raw_data.rename(
        columns={formation_col: "formation_name"},
        inplace=False,
    )

    # Robust name extractor (handles dicts, lists of dicts, and string patterns)
    def extract_name(formation_str):
        s = str(formation_str)
        # Try to parse common Python-like representations such as "[{'name': '...'}]"
        try:
            parsed = ast.literal_eval(s)
            # If it's a list of dicts, take the first dict's name-like keys
            if isinstance(parsed, list) and parsed:
                first = parsed[0]
                if isinstance(first, dict):
                    name = (
                        first.get("name")
                        or first.get("formation_name")
                        or first.get("formation")
                    )
                    if isinstance(name, str) and name:
                        return name.strip()
            # If it's a dict itself, check name-like keys
            if isinstance(parsed, dict):
                name = (
                    parsed.get("name")
                    or parsed.get("formation_name")
                    or parsed.get("formation")
                )
                if isinstance(name, str) and name:
                    return name.strip()
        except Exception:
            # fall through to regex-based extraction if literal_eval fails
            pass

        # Fallback regex to extract "name: '...'" or name: ... patterns
        match = (
            re.search(r"name\s*[:=]\s*['\"]([^'\"]+)['\"]", s)
            or re.search(r"name\s*[:=]\s*([^,}\n]+)", s)
        )
        return match.group(1).strip() if match else formation_str

    # Apply extractor for all basins (works for GEOLINK, Danish, Costa)
    annotated_data["formation_name"] = annotated_data["formation_name"].apply(
        extract_name
    )

    # If you still want custom handling for Danish/Costa, you can hook it here:
    # if basin_lower in {"danish", "costa"}:
    #     annotated_data["formation_name"] = annotated_data["formation_name"].apply(
    #         extract_all_names_danish
    #     )

    return annotated_data


def _resolve_depth_unit(basin: str) -> str:
    if os.environ.get("DEPTH_UNIT"):                 # your own wells (welllogbench wells): their depth unit
        return os.environ["DEPTH_UNIT"]
    basin_lower = basin.lower()
    if basin_lower == "geolink":
        return "m"
    if basin_lower in {"danish", "costa"}:
        return "ft"
    raise ValueError(
        f"Unsupported basin '{basin}'. Expected one of: geolink, danish, costa."
    )


def _resolve_default_formation_plots_dir(basin: str) -> str:
    return str(Path(__file__).resolve().parent / "plots" / basin.lower())


def _build_output_filename(
    save_dir: str,
    category: str,
    use_plots: bool,
    shard_index: int = None,
    num_shards: int = 1,
) -> str:
    plot_suffix = "_with_plots" if use_plots else "_no_plots"
    base_name = f"multiwell_{category.lower()}{plot_suffix}_qa_pairs"
    if num_shards > 1 and shard_index is not None:
        return os.path.join(
            save_dir,
            f"{base_name}.shard_{shard_index:02d}_of_{num_shards:02d}.json",
        )
    return os.path.join(save_dir, f"{base_name}.json")


def _select_rows_for_shard(dataframe, shard_index: int = None, num_shards: int = 1):
    if num_shards <= 1 or shard_index is None:
        return dataframe
    return dataframe.iloc[
        [i for i in range(len(dataframe)) if i % num_shards == shard_index]
    ].copy()


def merge_multi_well_shards(
    save_dir: str,
    category: str,
    use_plots: bool,
    expected_num_shards: int = None,
):
    plot_suffix = "_with_plots" if use_plots else "_no_plots"
    if expected_num_shards is not None:
        shard_glob = (
            f"multiwell_{category.lower()}{plot_suffix}_qa_pairs."
            f"shard_*_of_{expected_num_shards:02d}.json"
        )
    else:
        shard_glob = f"multiwell_{category.lower()}{plot_suffix}_qa_pairs.shard_*_of_*.json"
    shard_files = sorted(Path(save_dir).glob(shard_glob))

    if not shard_files:
        raise FileNotFoundError(
            f"No shard files found for category '{category}' in {save_dir}."
        )
    if expected_num_shards is not None and len(shard_files) < expected_num_shards:
        raise ValueError(
            f"Expected {expected_num_shards} shard files for category '{category}', "
            f"but found {len(shard_files)}."
        )

    merged_output_filename = _build_output_filename(
        save_dir=save_dir,
        category=category,
        use_plots=use_plots,
    )
    source_files = []
    if os.path.exists(merged_output_filename):
        source_files.append(Path(merged_output_filename))
    source_files.extend(shard_files)

    merged_generation_log = []
    merged_qa_pairs = []
    seen_questions = set()
    generation_starts = []
    successful_combinations = 0
    failed_combinations = 0
    well_combinations_analyzed = []
    wells_used = set()
    formations_encountered = {}

    for source_file in source_files:
        with open(source_file, "r") as f:
            shard_data = json.load(f)

        shard_metadata = shard_data.get("metadata", {})
        if shard_metadata.get("generation_start"):
            generation_starts.append(shard_metadata["generation_start"])
        successful_combinations += shard_metadata.get("successful_combinations", 0)
        failed_combinations += shard_metadata.get("failed_combinations", 0)
        merged_generation_log.extend(shard_metadata.get("generation_log", []))
        for combo in shard_metadata.get("well_combinations_analyzed", []):
            if combo not in well_combinations_analyzed:
                well_combinations_analyzed.append(combo)
        wells_used.update(shard_metadata.get("wells_used", []))
        for formation, count in shard_metadata.get("formations_encountered", {}).items():
            formations_encountered[formation] = formations_encountered.get(formation, 0) + count

        for qa_pair in shard_data.get("qa_pairs", []):
            source_metadata = qa_pair.get("source_metadata", {})
            qa_key = (
                qa_pair.get("question"),
                tuple(source_metadata.get("well_combination", [])),
                qa_pair.get("formation_name_analyzed"),
            )
            if qa_key in seen_questions:
                continue
            seen_questions.add(qa_key)
            merged_qa_pairs.append(qa_pair)

    merged_data = {
        "metadata": {
            "category": category,
            "analysis_type": "multi_well",
            "generation_start": min(generation_starts) if generation_starts else None,
            "generation_complete": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "merged_from_shards": [str(path) for path in shard_files],
            "num_shards": len(shard_files),
            "total_pairs": len(merged_qa_pairs),
            "final_total_pairs": len(merged_qa_pairs),
            "successful_combinations": successful_combinations,
            "failed_combinations": failed_combinations,
            "generation_log": merged_generation_log,
            "well_combinations_analyzed": well_combinations_analyzed,
            "formations_encountered": formations_encountered,
            "wells_used": sorted(wells_used),
        },
        "qa_pairs": merged_qa_pairs,
    }

    with open(merged_output_filename, "w") as f:
        json.dump(merged_data, f, indent=2)

    print(
        f"Merged {len(shard_files)} shard file(s) for {category} into "
        f"{merged_output_filename} with {len(merged_qa_pairs)} QA pair(s)."
    )


def run_multi_well_answer_generation(
    category: str,
    prompt_stats_base_dir: str,
    basin: str,
    eval_dir: str,
    formation_plots_dir: str = None,
    use_plots: bool = False,
    save_dir="QA_PAIR_MULTI_WELL",
    do_audit=False,
    select_features=False,
    use_finetuned_model: Optional[bool] = None,
    shard_index: int = None,
    num_shards: int = 1,
):
    """Run multi-well QA generation with incremental saving."""
    
    # Select appropriate category map
    category_maps = {
        "porosity": porosity_multi_well_categories,
        "permeability": permeability_multi_well_categories,
        "saturation": saturation_multi_well_categories,
        "lithology": lithology_multi_well_categories,
        "numerical": numerical_statistical_multi_well_categories,
        "hydrocarbon": hydrocarbon_multi_well_categories
    }
    
    if category not in category_maps:
        print(f"Invalid category: {category}. Valid options: {list(category_maps.keys())}")
        return
    
    category_map = category_maps[category]
    depth_unit = _resolve_depth_unit(basin)
    if use_finetuned_model is None:
        use_finetuned_model = select_features
    
    print(f"="*80)
    print(f"MULTI-COMBINATION MULTI-WELL QA GENERATION - {category.upper()} (INCREMENTAL SAVING)")
    print(f"="*80)
    
    # Create output filename
    os.makedirs(save_dir, exist_ok=True)
    output_filename = _build_output_filename(
        save_dir=save_dir,
        category=category,
        use_plots=use_plots,
        shard_index=shard_index,
        num_shards=num_shards,
    )
    
    # Initialize incremental saver
    incremental_saver = IncrementalMultiWellQAGenerator(output_filename, category)
    annotated_data = load_multiwell_annotated_data(eval_dir, basin, category, None)
    annotated_data = _select_rows_for_shard(
        annotated_data,
        shard_index=shard_index,
        num_shards=num_shards,
    )
    # Keep shard membership stable when resuming partially completed cells.
    seen_questions = {r["question"] for r in incremental_saver._data.get("qa_pairs", [])}
    annotated_data = annotated_data[~annotated_data["question"].isin(seen_questions)]
    
    # # GEOLINK
    # # annotated_data = raw_data.rename(columns={"formation/formations_info": "formation_name", "formation_info": "formation_name"}, inplace=False)
    # def extract_name(formation_str):
    #     s = str(formation_str)
    #     # Try to parse common Python-like representations such as "[{'name': '...'}]"
    #     try:
    #         parsed = ast.literal_eval(s)
    #         # If it's a list of dicts, take the first dict's name-like keys
    #         if isinstance(parsed, list) and parsed:
    #             first = parsed[0]
    #             if isinstance(first, dict):
    #                 name = first.get('name') or first.get('formation_name') or first.get('formation')
    #                 if isinstance(name, str) and name:
    #                     return name.strip()
    #         # If it's a dict itself, check name-like keys
    #         if isinstance(parsed, dict):
    #             name = parsed.get('name') or parsed.get('formation_name') or parsed.get('formation')
    #             if isinstance(name, str) and name:
    #                 return name.strip()
    #     except Exception:
    #         # fall through to regex-based extraction if literal_eval fails
    #         pass
    #     # Fallback regex to extract "name: '...'" or name: ... patterns
    #     match = re.search(r"name\s*[:=]\s*['\"]([^'\"]+)['\"]", s) or re.search(r"name\s*[:=]\s*([^,}\n]+)", s)
    #     return match.group(1).strip() if match else formation_str

    # print(f"Total {category} questions available before filtering: {len(raw_data)}")
    # # Filter questions annotated in previous batch
    # raw_data = raw_data[~raw_data['question'].isin([qa_pair['question'] for qa_pair in incremental_saver._data.get("qa_pairs",[])])]

    # print(f"Total {category} questions available after filtering: {len(raw_data)}")
    # annotated_data = raw_data.rename(columns={"formation_info": "formation_name"}, inplace=False)
    # annotated_data['formation_name'] = annotated_data['formation_name'].apply(extract_name)

    # # # DANISH / COSTA
    # # annotated_data = raw_data.rename(columns={"formation_info": "formation_name"}, inplace=False)
    # # annotated_data['formation_name'] = annotated_data['formation_name'].apply(extract_all_names_danish)

    well_combinations = annotated_data['well_name'].apply(lambda x: ast.literal_eval(x) if x.startswith('[') else x).to_list()
    columns = [
        'question',
        'well_name',
        # 'source_category',
        'formation_name',
        'main_category',
        'sub_category',
    ]
    questions_data = annotated_data[columns].to_dict(orient="records")
    if num_shards > 1 and shard_index is not None:
        print(
            f"Total questions / well combinations on shard "
            f"{shard_index + 1}/{num_shards}: {len(well_combinations)}"
        )
    else:
        print(f"Total questions / well combinations from annotated data: {len(well_combinations)}")

    # print(questions_data[0])
    # exit()

    
    def generate_and_save_qa(question, well_combination, formation_name, main_category, sub_category):
        try:
            # Initialize QA generator for this combination
            qa_generator = MultiWellQAGenerator(
                well_names=well_combination,
                prompt_stats_base_dir=prompt_stats_base_dir,
                question_categories_input=category_map,
                formation_plots_dir=formation_plots_dir,
                use_plots=use_plots,
                category=category,
                do_audit=False,
                depth_unit=depth_unit,
            )
            
            
            # Generate QA pairs
            if select_features:
                if use_finetuned_model:
                    combo_qa_pairs = qa_generator.generate_single_multi_well_finetuned_model_answer_with_feature_selection(
                        question=question,
                        well_names=well_combination,
                        formation_name=formation_name,
                        main_category=main_category,
                        sub_category=sub_category,
                        difficulty="hard" # Doesn't matter here
                    )
                else:
                    combo_qa_pairs = qa_generator.generate_single_multi_well_answer_split_analysis_with_feature_selection(
                        question=question,
                        well_names=well_combination,
                        formation_name=formation_name,
                        main_category=main_category,
                        sub_category=sub_category,
                        difficulty="hard" # Doesn't matter here
                    )
            else:
                combo_qa_pairs = qa_generator.generate_single_multi_well_answer_split_analysis(
                    question=question,
                    well_names=well_combination,
                    formation_name=formation_name,
                    main_category=main_category,
                    sub_category=sub_category,
                    difficulty="hard" # Doesn't matter here
                )

            # Save immediately after generation
            if combo_qa_pairs:
                incremental_saver.save_qa_pairs([combo_qa_pairs], well_combination, success=True)
                print(f"✓ Generated and saved {len([combo_qa_pairs])} QA pairs.")
                
            else:
                incremental_saver.save_qa_pairs([], well_combination, success=False)
                print(f"✗ No QA pairs generated for this combination")
                
        except Exception as e:
            print(f"✗ Error with combination {well_combination}: {e}")
            traceback.print_exc()
            # Still record the failed attempt
            incremental_saver.save_qa_pairs([], well_combination, success=False)

    print(f"Total {category} questions to process: {len(questions_data)}")
    
    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = [
            executor.submit(
                generate_and_save_qa,
                q["question"],
                well_combination,
                q["formation_name"],
                q["main_category"],
                q["sub_category"]
            ) for q, well_combination in zip(questions_data, well_combinations)
        ]
    
        for i, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as e:
                print(f"Error in multi-well QA worker {i}: {e}")
                traceback.print_exc()

    # Finalize the output file
    incremental_saver.finalize()


def process_category(
    category: str,
    formation_plots_dir: str,
    basin: str,
    prompt_stats_dir: str,
    eval_dir: str,
    save_dir: str,
    truncate_features: bool,
    finetuned_model: Optional[bool],
    use_plots: bool,
    shard_index: int = None,
    num_shards: int = 1,
):
    print(f"\n{'='*100}")
    print(f"PROCESSING CATEGORY: {category.upper()}")
    print(f"{'='*100}")
    prompt_stats_base_dir = f"{prompt_stats_dir}/cross_formation/{category}"

    run_multi_well_answer_generation(
        category=category,
        prompt_stats_base_dir=prompt_stats_base_dir,
        basin=basin,
        eval_dir=eval_dir,
        formation_plots_dir=formation_plots_dir,
        use_plots=use_plots,
        save_dir=save_dir,
        do_audit=False,
        select_features=truncate_features,
        use_finetuned_model=finetuned_model,
        shard_index=shard_index,
        num_shards=num_shards,
    )
    print(f"\n✓ Completed category: {category}")

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Generate single formation answers with feature selection.")
    parser.add_argument("--truncate_features", action='store_true', help="Enable feature truncation/selection.")
    finetuned_group = parser.add_mutually_exclusive_group()
    finetuned_group.add_argument(
        "--finetuned-model",
        dest="finetuned_model",
        action="store_true",
        default=None,
        help="Use the finetuned multi-well inference path when feature selection is enabled.",
    )
    finetuned_group.add_argument(
        "--no-finetuned-model",
        dest="finetuned_model",
        action="store_false",
        help="Use the standard multi-well inference path when feature selection is enabled.",
    )
    parser.add_argument("--categories", nargs="+", default=["permeability", "porosity", "lithology", "hydrocarbon", "numerical", "saturation"], help="List of categories to process.")
    parser.add_argument("--save-dir", type=str, default="./evals/model/qa_pairs_single_formation", help="Directory to save generated QA pairs.")
    parser.add_argument("--basin", type=str, default="geolink", help="Basin name for question source (e.g., geolink, danish, costa).")
    parser.add_argument("--prompt-stats-dir", type=str, default="./prompt_stats_geolink", help="Base directory for prompt stats.")
    parser.add_argument("--eval-dir", type=str, default="./evals/qa_json_folder", help="Directory for loading Qs from JSON files.")
    parser.add_argument("--use-plots", action="store_true", help="Enable multimodal analysis using formation plot images.")
    parser.add_argument("--formation-plots-dir", type=str, default=None, help="Directory containing basin-rooted formation plots.")
    parser.add_argument("--max-model-len", type=int, default=None, help="Optional max model length forwarded by eval wrappers.")
    parser.add_argument("--reserved-generation-tokens", type=int, default=None, help="Optional reserved generation tokens forwarded by eval wrappers.")
    parser.add_argument("--shard-index", type=int, default=None, help="0-based shard index for distributed category evaluation.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of shards for distributed category evaluation.")
    parser.add_argument("--merge-shards", action="store_true", help="Merge shard output files for the requested categories.")
    return parser.parse_args()

def main():
    """Main function to run multi-combination examples."""
    # Set up environment
    setup_environment()
    
    # categories = [
    #     'saturation', 
    #     'porosity', 
    #     'permeability', 
    #     'lithology', 
    #     'hydrocarbon', 
    #     'numerical'
    # ]


    args = parse_args()
    truncate_features = args.truncate_features
    finetuned_model = args.finetuned_model
    save_dir = args.save_dir
    basin = args.basin
    prompt_stats_dir = args.prompt_stats_dir
    eval_dir = args.eval_dir
    use_plots = args.use_plots
    formation_plots_dir = (
        args.formation_plots_dir
        or _resolve_default_formation_plots_dir(basin)
    )
    categories = args.categories
    if args.num_shards < 1:
        raise ValueError("--num-shards must be at least 1.")
    if args.shard_index is not None and not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must be in [0, --num-shards).")
    if args.max_model_len is not None:
        os.environ["MAX_MODEL_LEN"] = str(args.max_model_len)
    if args.reserved_generation_tokens is not None:
        os.environ["RESERVED_GENERATION_TOKENS"] = str(args.reserved_generation_tokens)

    if args.merge_shards:
        for category in categories:
            merge_multi_well_shards(
                save_dir=save_dir,
                category=category,
                use_plots=use_plots,
                expected_num_shards=args.num_shards if args.num_shards > 1 else None,
            )
        return

    with ProcessPoolExecutor(max_workers=6) as executor:
        futures = [
            executor.submit(
                process_category,
                category,
                formation_plots_dir,
                basin,
                prompt_stats_dir,
                eval_dir,
                save_dir,
                truncate_features,
                finetuned_model,
                use_plots,
                args.shard_index,
                args.num_shards,
            ) for category in categories
        ]
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"Error in processing category: {e}")


if __name__ == "__main__":
    # Run main examples
    main()
