"""
Cross-Formation QA Generator with Auto-Discovery and Incremental Saving

This file demonstrates auto-discovery of wells and random selection for
cross-formation QA generation with incremental saving of QA pairs.
"""

import os
os.environ['TIKTOKEN_CACHE_DIR'] = os.path.join(os.path.dirname(__file__), '..', 'assets', 'tiktoken')
import json
import random
import ast
import traceback
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from cross_formation.qa_generator import CrossFormationQAGenerator
from cross_formation.category_map_cross import (
    porosity_cross_form_categories, 
    permeability_cross_form_categories,
    saturation_cross_form_categories,
    numerical_statistical_cross_form_categories,
    lithology_cross_form_categories,
    hydrocarbon_cross_form_categories
)
from filelock import FileLock
import pandas as pd
import re
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor


def setup_environment():
    """Set up environment variables and API configuration."""
    # Set OpenAI API key (replace with your actual key)
    os.environ.setdefault("OPENAI_API_KEY", "abc")

    #OPENAI API KEY
    # os.environ["OPENAI_API_ENDPOINT"] = "https://api.openai.com/v1"
    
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

    # os.environ.setdefault("OPENAI_MODEL", "openai/gpt-oss-120b")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "openai/gpt-oss-120b")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "openai/gpt-oss-120b")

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

    # os.environ.setdefault("OPENAI_MODEL", "Qwen/Qwen3-32B")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "Qwen/Qwen3-32B")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "Qwen/Qwen3-32B")



    # os.environ.setdefault("OPENAI_MODEL", "openrouter-qwen/qwen3-vl-235b-a22b-instruct")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "openrouter-qwen/qwen3-vl-235b-a22b-instruct")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "openrouter-qwen/qwen3-vl-235b-a22b-instruct")

    # os.environ.setdefault("OPENAI_MODEL", "gpt-5")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "gpt-5")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "gpt-5")

    # os.environ.setdefault("OPENAI_MODEL", "LLM360/K2-V2-Instruct")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "LLM360/K2-V2-Instruct")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "LLM360/K2-V2-Instruct")

    os.environ.setdefault("OPENAI_MODEL", "lora-llama3-70b-checkpoint")
    os.environ.setdefault("OPENAI_AUDIT_MODEL", "lora-llama3-70b-checkpoint")
    os.environ.setdefault("OPENAI_REVISION_MODEL", "lora-llama3-70b-checkpoint")

    os.environ.setdefault("MAX_REVISION_ATTEMPTS", "1")


class IncrementalCrossFormationQAGenerator:
    """Efficient incremental saver for cross-formation QA pairs with batching and locking."""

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
                "analysis_type": "cross_formation",
                "generation_start": datetime.now().isoformat(),
                "total_pairs": 0,
                "successful_wells": 0,
                "failed_wells": 0,
                "generation_log": [],
                "wells_analyzed": [],
                "formations_encountered": {}
            },
            "qa_pairs": []
        }
        os.makedirs(os.path.dirname(output_filename), exist_ok=True)
        self._initialize_output_file()

    def _initialize_output_file(self):
        """Initialize the output JSON file with metadata structure."""
        if not os.path.exists(self.output_filename):
            with FileLock(self.lock_filename):
                with open(self.output_filename, 'w') as f:
                    json.dump(self._data, f, indent=2)
            print(f"Initialized output file: {self.output_filename}")
        else:
            self._data = self.load_existing_data()

    def load_existing_data(self):
        """Load existing data from the output file."""
        try:
            with open(self.output_filename, 'r') as f:
                return json.load(f)
        except Exception:
            return self._data

    def _flush(self):
        """Flush buffer to disk."""
        with self._state_lock:
            if not self._qa_buffer:
                return
            qa_batch = list(self._qa_buffer)
            self._qa_buffer.clear()
            self._data["qa_pairs"].extend(qa_batch)
            self._data["metadata"]["total_pairs"] = len(self._data["qa_pairs"])
            total_pairs = self._data["metadata"]["total_pairs"]
        with FileLock(self.lock_filename):
            with open(self.output_filename, 'w') as f:
                json.dump(self._data, f, indent=2)
        print(f"✓ Batch saved {len(qa_batch)} QA pairs. Total: {total_pairs}")

    def save_qa_pairs(self, new_qa_pairs, well_name, success=True):
        """Buffer QA pairs and save in batches."""
        should_flush = False
        with self._state_lock:
            if new_qa_pairs:
                for qa_pair in new_qa_pairs:
                    qa_pair["source_metadata"] = {
                        "well_name": well_name,
                        "generation_timestamp": datetime.now().isoformat(),
                        "analysis_type": "cross_formation"
                    }
                    # Track formations encountered
                    formations = qa_pair.get('formations_analyzed', [])
                    for formation in formations:
                        self._data["metadata"]["formations_encountered"].setdefault(formation, 0)
                        self._data["metadata"]["formations_encountered"][formation] += 1
                self._qa_buffer.extend(new_qa_pairs)
            # Update metadata
            if success:
                self._data["metadata"]["successful_wells"] += 1
                if well_name not in self._data["metadata"]["wells_analyzed"]:
                    self._data["metadata"]["wells_analyzed"].append(well_name)
            else:
                self._data["metadata"]["failed_wells"] += 1
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "well_name": well_name,
                "success": success,
                "qa_pairs_generated": len(new_qa_pairs) if new_qa_pairs else 0,
                "formations_in_qa": []
            }
            if new_qa_pairs:
                all_formations = []
                for qa_pair in new_qa_pairs:
                    all_formations.extend(qa_pair.get('formations_analyzed', []))
                log_entry["formations_in_qa"] = list(set(all_formations))
            self._data["metadata"]["generation_log"].append(log_entry)
            self._data["metadata"]["last_updated"] = datetime.now().isoformat()
            should_flush = len(self._qa_buffer) >= self.batch_size
        # Flush if buffer is full
        if should_flush:
            self._flush()

    def get_current_count(self):
        """Get current number of QA pairs saved."""
        return len(self._data["qa_pairs"]) + len(self._qa_buffer)

    def finalize(self):
        """Flush any remaining QA pairs and finalize file."""
        self._flush()
        with self._state_lock:
            self._data["metadata"]["generation_complete"] = datetime.now().isoformat()
            self._data["metadata"]["final_total_pairs"] = len(self._data["qa_pairs"])
        # Generate summary statistics
        well_stats = {}
        formation_stats = {}
        for qa in self._data["qa_pairs"]:
            well_name = qa.get('well_name_analyzed', qa.get('source_metadata', {}).get('well_name', 'Unknown'))
            formations = qa.get('formations_analyzed', [])
            well_stats[well_name] = well_stats.get(well_name, 0) + 1
            for formation in formations:
                formation_stats[formation] = formation_stats.get(formation, 0) + 1
        self._data["metadata"]["summary_stats"] = {
            "qa_pairs_by_well": well_stats,
            "formations_mentioned": formation_stats,
            "unique_wells": len(well_stats),
            "unique_formations": len(formation_stats)
        }
        with FileLock(self.lock_filename):
            with open(self.output_filename, 'w') as f:
                json.dump(self._data, f, indent=2)
        print(f"\n✓ Generation complete! Final file: {self.output_filename}")
        print(f"  Total QA pairs: {self._data['metadata']['final_total_pairs']}")
        print(f"  Successful wells: {self._data['metadata']['successful_wells']}")
        print(f"  Failed wells: {self._data['metadata']['failed_wells']}")
        print(f"  Unique wells analyzed: {len(well_stats)}")
        print(f"  Unique formations encountered: {len(formation_stats)}")
        if formation_stats:
            top_formations = sorted(formation_stats.items(), key=lambda x: x[1], reverse=True)[:5]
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
    return [name.strip() for name in names]

def load_crossformation_annotated_data(
    eval_dir: str,
    basin: str,
    category: str,
    incremental_saver: Optional[object] = None,
) -> pd.DataFrame:
    """
    Load and normalize cross-formation QA data for a given basin + category.

    Parameters
    ----------
    eval_dir : str
        Base directory containing `qa_pairs_cross_formation/`.
        Example: ".../aligned_geolink/qa_pairs_eval_geolink_aligned"
    basin : str
        Basin name, e.g. "geolink", "danish", "costa".
    category : str
        Dataset split, e.g. "train", "val", "test".
    incremental_saver : object, optional
        Object holding previously saved QA pairs in `_data["qa_pairs"]`
        (used to filter already-annotated questions).

    Returns
    -------
    pd.DataFrame
        Cleaned and normalized dataframe with 'formation_name' column
        containing a list of extracted formation names.
    """
    basin_lower = basin.lower()

    # Build correct file path
    json_path = os.path.join(
        eval_dir,
        "qa_pairs_cross_formation",
        f"cross_form_{category}_qa_pairs.json",
    )

    # Load raw data
    raw_data = pd.DataFrame(json.load(open(json_path)))
    print(f"Total {category} questions available before filtering: {len(raw_data)}")

    # Optional incremental filter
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

    # Normalize formation column
    candidate_cols = ["formation_info", "formation/formations_info", "valid_formations"]
    formation_col = next((c for c in candidate_cols if c in raw_data.columns), None)
    if formation_col is None:
        raise KeyError(
            f"Could not find formation column in columns: {list(raw_data.columns)}"
        )
    annotated_data = raw_data.rename(columns={formation_col: "formation_name"}, inplace=False)

    # --- Robust extractor for cross-formation names ---
    def extract_name(formation_field):
        """Extract one or more formation names from arbitrary formats."""
        def _extract_from_obj(obj):
            if obj is None:
                return []

            # dict
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if str(k).lower() == "name":
                        return [str(v).strip()] if v else []
                names = []
                for v in obj.values():
                    names += _extract_from_obj(v)
                return names

            # list
            if isinstance(obj, list):
                names = []
                for item in obj:
                    names += _extract_from_obj(item)
                return names

            # string
            if isinstance(obj, str):
                s = obj.strip()
                if not s:
                    return []

                # try literal eval if dict/list-like
                if s.startswith("[") or s.startswith("{"):
                    try:
                        parsed = ast.literal_eval(s)
                        return _extract_from_obj(parsed)
                    except Exception:
                        pass

                # regex patterns
                pattern = re.compile(
                    r"""(?:"name"|'name'|\bname)\s*[:=]\s*["']?([^"',\]\}]+)["']?""",
                    flags=re.IGNORECASE,
                )
                matches = pattern.findall(s)
                if matches:
                    return [m.strip() for m in matches if m.strip()]

                matches2 = re.findall(r"name\s*:\s*([^,]+)", s, flags=re.IGNORECASE)
                if matches2:
                    return [m.strip() for m in matches2 if m.strip()]

                # fallback: treat as a simple name string
                if ":" not in s and "{" not in s and "[" not in s:
                    return [s]

            # other types
            return [str(obj).strip()] if obj else []

        names = _extract_from_obj(formation_field)
        # Deduplicate preserving order
        seen, result = set(), []
        for n in names:
            n = str(n).strip()
            if n and n not in seen:
                seen.add(n)
                result.append(n)
        return result

    annotated_data["formation_name"] = annotated_data["formation_name"].apply(extract_name)

    # Optional Danish/Costa customization
    # if basin_lower in {"danish", "costa"}:
    #     annotated_data["formation_name"] = annotated_data["formation_name"].apply(extract_all_names_danish)

    # Example: filter rows where source_category == category if applicable
    if "source_category" in annotated_data.columns:
        annotated_data = annotated_data[
            annotated_data["source_category"] == category
        ].copy()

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
    base_name = f"cross_form_{category.lower()}{plot_suffix}_qa_pairs"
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


def merge_cross_formation_shards(
    save_dir: str,
    category: str,
    use_plots: bool,
    expected_num_shards: int = None,
):
    plot_suffix = "_with_plots" if use_plots else "_no_plots"
    if expected_num_shards is not None:
        shard_glob = (
            f"cross_form_{category.lower()}{plot_suffix}_qa_pairs."
            f"shard_*_of_{expected_num_shards:02d}.json"
        )
    else:
        shard_glob = f"cross_form_{category.lower()}{plot_suffix}_qa_pairs.shard_*_of_*.json"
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
    successful_wells = 0
    failed_wells = 0
    wells_analyzed = []
    formations_encountered = {}

    for source_file in source_files:
        with open(source_file, "r") as f:
            shard_data = json.load(f)

        shard_metadata = shard_data.get("metadata", {})
        if shard_metadata.get("generation_start"):
            generation_starts.append(shard_metadata["generation_start"])
        successful_wells += shard_metadata.get("successful_wells", 0)
        failed_wells += shard_metadata.get("failed_wells", 0)
        merged_generation_log.extend(shard_metadata.get("generation_log", []))
        for well in shard_metadata.get("wells_analyzed", []):
            if well not in wells_analyzed:
                wells_analyzed.append(well)
        for formation, count in shard_metadata.get("formations_encountered", {}).items():
            formations_encountered[formation] = formations_encountered.get(formation, 0) + count

        for qa_pair in shard_data.get("qa_pairs", []):
            source_metadata = qa_pair.get("source_metadata", {})
            qa_key = (
                qa_pair.get("question"),
                source_metadata.get("well_name"),
                tuple(qa_pair.get("formations_analyzed", [])),
            )
            if qa_key in seen_questions:
                continue
            seen_questions.add(qa_key)
            merged_qa_pairs.append(qa_pair)

    merged_data = {
        "metadata": {
            "category": category,
            "analysis_type": "cross_formation",
            "generation_start": min(generation_starts) if generation_starts else None,
            "generation_complete": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "merged_from_shards": [str(path) for path in shard_files],
            "num_shards": len(shard_files),
            "total_pairs": len(merged_qa_pairs),
            "final_total_pairs": len(merged_qa_pairs),
            "successful_wells": successful_wells,
            "failed_wells": failed_wells,
            "generation_log": merged_generation_log,
            "wells_analyzed": wells_analyzed,
            "formations_encountered": formations_encountered,
        },
        "qa_pairs": merged_qa_pairs,
    }

    with open(merged_output_filename, "w") as f:
        json.dump(merged_data, f, indent=2)

    print(
        f"Merged {len(shard_files)} shard file(s) for {category} into "
        f"{merged_output_filename} with {len(merged_qa_pairs)} QA pair(s)."
    )


def run_multi_well_cross_formation_generator(
    category: str,
    prompt_stats_base_dir: str,
    eval_dir: str,
    basin: str,
    formation_plots_dir: str = None,
    use_plots: bool = False,
    save_dir="QA_PAIR_CROSS_FORMATION",
    do_audit=False,
    select_features: bool = False,
    use_finetuned_model: Optional[bool] = None,
    shard_index: int = None,
    num_shards: int = 1,
):
    """Run cross-formation QA generation with incremental saving."""
    
    # Select appropriate category map
    category_maps = {
        "porosity": porosity_cross_form_categories,
        "permeability": permeability_cross_form_categories,
        "saturation": saturation_cross_form_categories,
        "lithology": lithology_cross_form_categories,
        "numerical": numerical_statistical_cross_form_categories,
        "hydrocarbon": hydrocarbon_cross_form_categories
    }
    
    if category not in category_maps:
        print(f"Invalid category: {category}. Valid options: {list(category_maps.keys())}")
        return
    
    category_map = category_maps[category]
    depth_unit = _resolve_depth_unit(basin)
    if use_finetuned_model is None:
        use_finetuned_model = select_features
    
    print(f"="*80)
    print(f"MULTI-WELL CROSS-FORMATION QA GENERATION - {category.upper()} (INCREMENTAL SAVING)")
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
    incremental_saver = IncrementalCrossFormationQAGenerator(output_filename, category)

    annotated_data = load_crossformation_annotated_data(eval_dir, basin, category, None)
    annotated_data = _select_rows_for_shard(
        annotated_data,
        shard_index=shard_index,
        num_shards=num_shards,
    )
    # Keep shard membership stable when resuming partially completed cells.
    seen_questions = {r["question"] for r in incremental_saver._data.get("qa_pairs", [])}
    annotated_data = annotated_data[~annotated_data["question"].isin(seen_questions)]

    # # # GEOLINK

    # # annotated_data = raw_data.rename(columns={"formation/formations_info": "formation_name", "formation_info": "formation_name"}, inplace=False)
    # def extract_name(formation_field):
    #     """
    #     Robust extractor for the 'formation_info' field. Handles:
    #     - python list/dict objects
    #     - stringified python literals (eval via ast.literal_eval)
    #     - free-form strings like "name: FOO, min_depth: 123"
    #     - JSON-style '"name": "FOO"'
    #     Always returns a list of extracted names (possibly empty).
    #     """
    #     def _extract_from_obj(obj):
    #         if obj is None:
    #             return []
    #         # dict -> look for a 'name' key (case-insensitive), else recurse values
    #         if isinstance(obj, dict):
    #             # try direct name keys (case-insensitive)
    #             for k, v in obj.items():
    #                 if str(k).lower() == "name":
    #                     return [str(v).strip()] if v is not None else []
    #             # recurse into values to find first names
    #             names = []
    #             for v in obj.values():
    #                 names += _extract_from_obj(v)
    #             return names

    #         # list -> aggregate results from items
    #         if isinstance(obj, list):
    #             names = []
    #             for item in obj:
    #                 names += _extract_from_obj(item)
    #             return names

    #         # string -> try to parse literal, then regex extraction
    #         if isinstance(obj, str):
    #             s = obj.strip()
    #             if not s:
    #                 return []

    #             # try to parse python literal (list/dict) if string looks like one
    #             if (s.startswith("[") or s.startswith("{")):
    #                 try:
    #                     parsed = ast.literal_eval(s)
    #                     return _extract_from_obj(parsed)
    #                 except Exception:
    #                     pass

    #             # JSON / dict style: "name": "VALUE" or 'name': 'VALUE' or name: VALUE
    #             pattern = re.compile(r"""(?:"name"|'name'|\bname)\s*[:=]\s*["']?([^"',\]\}]+)["']?""", flags=re.IGNORECASE)
    #             matches = pattern.findall(s)
    #             if matches:
    #                 return [m.strip() for m in matches if m and m.strip()]

    #             # fallback simple "name: VALUE" (covers unquoted)
    #             matches2 = re.findall(r"name\s*:\s*([^,]+)", s, flags=re.IGNORECASE)
    #             if matches2:
    #                 return [m.strip() for m in matches2 if m and m.strip()]

    #             # final fallback: if the string looks like a single name (no colon/braces), return it
    #             if ":" not in s and "{" not in s and "[" not in s:
    #                 return [s]

    #         # other types -> convert to string
    #         return [str(obj).strip()] if obj is not None else []

    #     names = _extract_from_obj(formation_field) or []
    #     # normalize and deduplicate while preserving order
    #     seen = set()
    #     result = []
    #     for n in names:
    #         if not isinstance(n, str):
    #             n = str(n)
    #         n = n.strip()
    #         if n and n not in seen:
    #             seen.add(n)
    #             result.append(n)
    #     return result
    
    # # annotated_data['formation_name'] = annotated_data['formation_name'].apply(extract_formation_names_aligned).apply(_first_formation_name)

    # print(f"Total {category} questions available before filtering: {len(raw_data)}")
    # # Filter questions annotated in previous batch
    # raw_data = raw_data[~raw_data['question'].isin([qa_pair['question'] for qa_pair in incremental_saver._data.get("qa_pairs",[])])]

    # print(f"Total {category} questions available after filtering: {len(raw_data)}")
    # annotated_data = raw_data.rename(columns={"formation_info": "formation_name"}, inplace=False)
    # # print(annotated_data['formation_name'].head())
    # annotated_data['formation_name'] = annotated_data['formation_name'].apply(extract_name)


    # # DANISH
    # annotated_data = raw_data.rename(columns={"formation_info": "formation_name"}, inplace=False)
    # annotated_data['formation_name'] = annotated_data['formation_name'].apply(extract_all_names_danish)
    
    
    # # raw_data = raw_data.rename(columns={'valid_formations': 'formation_name'})
    # annotated_data = annotated_data[annotated_data["source_category"] == category].copy()

    
    # Step 4: Determine the parent directory for constructing paths
    base_path = Path(prompt_stats_base_dir) / "cross_formation" / category
    if base_path.exists() and list(base_path.glob("*.json")):
        well_parent_dir = base_path.parent
    else:
        well_parent_dir = base_path

    columns = [
        'question',
        'well_name',
        # 'source_category',
        'formation_name',
        'main_category',
        'sub_category',
    ]

    questions_data = annotated_data[columns].to_dict(orient='records')
    if num_shards > 1 and shard_index is not None:
        print(
            f"Total {category} questions to process on shard "
            f"{shard_index + 1}/{num_shards}: {len(questions_data)}"
        )

    # Step 5: Generate QA pairs with incremental saving
    print(f"\nStep 3: Generating QA pairs with incremental saving")

    def generate_and_save_qa(question, formation_names, main_category, sub_category, well_name):
        well_specific_dir = well_parent_dir / well_name
        try:
            qa_generator = CrossFormationQAGenerator(
                well_name=well_name,
                prompt_stats_base_dir=str(well_specific_dir),
                question_categories_input=category_map,
                formation_plots_dir=formation_plots_dir,
                use_plots=use_plots,
                category=category,
                do_audit=do_audit,
                depth_unit=depth_unit,
            )

            if select_features:
                if use_finetuned_model:
                    qa_pairs = qa_generator.generate_finetuned_model_single_cross_formation_answer_split_analysis_with_feature_selection(
                        question=question,
                        formation_names=formation_names,
                        main_category=main_category,
                        sub_category=sub_category
                    )
                else:
                    qa_pairs = qa_generator.generate_single_cross_formation_answer_split_analysis_with_feature_selection(
                        question=question,
                        formation_names=formation_names,
                        main_category=main_category,
                        sub_category=sub_category
                    )
            else:
                qa_pairs = qa_generator.generate_single_cross_formation_answer_split_analysis(
                    question=question,
                    formation_names=formation_names,
                    main_category=main_category,
                    sub_category=sub_category
                )

            if qa_pairs:
                incremental_saver.save_qa_pairs([qa_pairs], well_name, success=True)
                print(f"✓ Generated and saved {len([qa_pairs])} QA pairs for well {well_name}")
            else:
                incremental_saver.save_qa_pairs([], well_name, success=False)
                print(f"✗ No QA pairs generated for well {well_name}")
        except Exception as e:
            print(f"✗ Error with well {well_name}: {e}")
            traceback.print_exc()
            incremental_saver.save_qa_pairs([], well_name, success=False)

    print(f"Total {category} questions to process: {len(questions_data)}")

    with ThreadPoolExecutor(max_workers=16) as executor:
        futures = [
            executor.submit(
                generate_and_save_qa,
                q["question"],
                q["formation_name"],
                q["main_category"],
                q["sub_category"],
                q["well_name"]
            ) for q in questions_data
        ]

        for i, future in enumerate(as_completed(futures), 1):
            pass
    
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
    """Process a single category for cross-formation QA generation."""
    run_multi_well_cross_formation_generator(
        category=category,
        prompt_stats_base_dir=prompt_stats_dir,
        formation_plots_dir=formation_plots_dir,
        eval_dir=eval_dir,
        basin=basin,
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
        help="Use the finetuned cross-formation inference path when feature selection is enabled.",
    )
    finetuned_group.add_argument(
        "--no-finetuned-model",
        dest="finetuned_model",
        action="store_false",
        help="Use the standard cross-formation inference path when feature selection is enabled.",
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
    """Main function to run cross-formation examples."""
    # Set up environment
    setup_environment()

    # categories = [
    #     # 'saturation', 
    #     # 'porosity', 
    #     # 'permeability', 
    #     # 'lithology', 
    #     # 'hydrocarbon', 
    #     # 'numerical'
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
            merge_cross_formation_shards(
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
