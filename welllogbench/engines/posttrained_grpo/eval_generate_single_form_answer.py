#!/usr/bin/env python3
"""
This file contains code to generate answers for questions pertaining to single formations with feature selection/truncation.
Use this script to generate and save answers for evaluations.

Author: Sandesh Bharadwaj 
Date: September 2025
"""

import json
import os
from datetime import datetime
import traceback
from pathlib import Path
import time
import ast 
import re
import threading
# Third-party libraries
import pandas as pd
from single_formation.qa_generator import SingleFormationQAGenerator
from single_formation.category_map import (
    porosity_categories, 
    permeability_categories,
    saturation_categories,
    numerical_statistical_categories,
    lithology_advanced_categories,
    hydrocarbon_categories
)
from concurrent.futures import ThreadPoolExecutor, as_completed, ProcessPoolExecutor
from filelock import FileLock

def setup_environment():
    """Set up environment variables and API configuration."""
    # Set OpenAI API key (replace with your actual key)
    # os.environ["OPENAI_API_ENDPOINT"] = "https://api.openai.com/v1/"
    os.environ.setdefault("OPENAI_API_KEY", "abc")
    # Set API delays to avoid rate limiting
    os.environ.setdefault("OPENAI_API_DELAY_SECONDS_SHORT", "2.0")
    os.environ.setdefault("OPENAI_API_DELAY_SECONDS_MAIN", "2.0")
    os.environ.setdefault("OPENAI_API_DELAY_SECONDS_RETRY", "2.0")

    #OPENAI API KEY
    # os.environ["OPENAI_API_ENDPOINT"] = "https://api.openai.com/v1"

    # os.environ.setdefault("OPENAI_MODEL", "openrouter-qwen/qwen3-vl-235b-a22b-instruct")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "openrouter-qwen/qwen3-vl-235b-a22b-instruct")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "openrouter-qwen/qwen3-vl-235b-a22b-instruct")

    # os.environ.setdefault("OPENAI_MODEL", "lora-llama3-70b-checkpoint")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "lora-llama3-70b-checkpoint")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "lora-llama3-70b-checkpoint")



    # os.environ.setdefault("OPENAI_MODEL", "gemini-3.5-flash")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "gemini-3.5-flash")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "gemini-3.5-flash")

    os.environ.setdefault("OPENAI_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507")
    os.environ.setdefault("OPENAI_AUDIT_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507")
    os.environ.setdefault("OPENAI_REVISION_MODEL", "Qwen/Qwen3-235B-A22B-Instruct-2507")

    # os.environ.setdefault("OPENAI_MODEL", "openrouter-moonshotai/kimi-k2.6")
    # os.environ.setdefault("OPENAI_AUDIT_MODEL", "openrouter-moonshotai/kimi-k2.6")
    # os.environ.setdefault("OPENAI_REVISION_MODEL", "openrouter-moonshotai/kimi-k2.6")

    os.environ.setdefault("MAX_REVISION_ATTEMPTS", "1")

class IncrementalQAGenerator:
    """Efficient incremental saver for QA pairs with batching."""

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
                "generation_start": datetime.now().isoformat(),
                "total_pairs": 0,
                "successful_combinations": 0,
                "failed_combinations": 0,
                "generation_log": []
            },
            "qa_pairs": []
        }
        os.makedirs(os.path.dirname(output_filename), exist_ok=True)
        self._initialize_output_file()

    def _initialize_output_file(self):
        if not os.path.exists(self.output_filename):
            with FileLock(self.lock_filename):
                with open(self.output_filename, 'w') as f:
                    json.dump(self._data, f, indent=2)
            print(f"Initialized output file: {self.output_filename}")
        else:
            self._data = self.load_existing_data()

    def load_existing_data(self):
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
            # Snapshot and clear under lock so each QA is flushed exactly once.
            qa_batch = list(self._qa_buffer)
            self._qa_buffer.clear()
            self._data["qa_pairs"].extend(qa_batch)
            self._data["metadata"]["total_pairs"] = len(self._data["qa_pairs"])
            total_pairs = self._data["metadata"]["total_pairs"]
        with FileLock(self.lock_filename):
            with open(self.output_filename, 'w') as f:
                json.dump(self._data, f, indent=2)
        print(f"✓ Batch saved {len(qa_batch)} QA pairs. Total: {total_pairs}")

    def save_qa_pairs(self, new_qa_pairs, well_name, formation_name, success=True):
        """Buffer QA pairs and save in batches."""
        should_flush = False
        with self._state_lock:
            if new_qa_pairs:
                for qa_pair in new_qa_pairs:
                    qa_pair["source_metadata"] = {
                        "well_name": well_name,
                        "formation_name": formation_name,
                        "generation_timestamp": datetime.now().isoformat()
                    }
                self._qa_buffer.extend(new_qa_pairs)
            # Update metadata
            if success:
                self._data["metadata"]["successful_combinations"] += 1
            else:
                self._data["metadata"]["failed_combinations"] += 1
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "well_name": well_name,
                "formation_name": formation_name,
                "success": success,
                "qa_pairs_generated": len(new_qa_pairs) if new_qa_pairs else 0
            }
            self._data["metadata"]["generation_log"].append(log_entry)
            self._data["metadata"]["last_updated"] = datetime.now().isoformat()
            # Flush if buffer is full
            should_flush = len(self._qa_buffer) >= self.batch_size
        if should_flush:
            self._flush()

    def finalize(self):
        """Flush any remaining QA pairs and finalize file."""
        self._flush()
        with self._state_lock:
            self._data["metadata"]["generation_complete"] = datetime.now().isoformat()
            self._data["metadata"]["final_total_pairs"] = len(self._data["qa_pairs"])
        with FileLock(self.lock_filename):
            with open(self.output_filename, 'w') as f:
                json.dump(self._data, f, indent=2)
        print(f"\n✓ Generation complete! Final file: {self.output_filename}")
        print(f"  Total QA pairs: {self._data['metadata']['final_total_pairs']}")
        print(f"  Successful combinations: {self._data['metadata']['successful_combinations']}")
        print(f"  Failed combinations: {self._data['metadata']['failed_combinations']}")

        # Remove lock file after finalization
        try:
            if os.path.exists(self.lock_filename):
                os.remove(self.lock_filename)
                print(f"Lock file removed: {self.lock_filename}")
        except Exception as e:
            print(f"Warning: Could not remove lock file {self.lock_filename}: {e}")

def load_annotated_data(eval_dir: str, basin: str, category: str) -> pd.DataFrame:
    """
    Load and normalize annotated QA data for a given basin + category.

    Parameters
    ----------
    eval_dir : str
        Base directory that contains `qa_pairs_single_formation/`.
        e.g. ".../aligned_geolink/qa_pairs_eval_geolink_aligned"
    basin : str
        Basin name, e.g. "geolink", "danish", "costa".
    category : str
        Category string used in the file name, e.g. "train", "val", "test".

    Returns
    -------
    pd.DataFrame
        DataFrame with a normalized 'formation_name' column.
    """
    basin_lower = basin.lower()

    # File name + source column differ slightly by basin
    if basin_lower == "geolink":
        filename = f"single_formation_{category}_qa_pairs.json"
        formation_col = "formation/formations_info"
    elif basin_lower in {"danish", "costa"} or os.environ.get("DEPTH_UNIT"):    # your own wells: this naming
        filename = f"single_form_{category}_qa_pairs.json"
        formation_col = "formation_info"
    else:
        raise ValueError(f"Unsupported basin '{basin}'. Expected one of: geolink, danish, costa.")

    json_path = os.path.join(eval_dir, "qa_pairs_single_formation", filename)

    with open(json_path) as f:
        raw_data = pd.DataFrame(json.load(f))

    # Normalize formation column name
    annotated_data = raw_data.rename(columns={formation_col: "formation_name"}, inplace=False)

    # Step 1: regex-based extraction from "name: X, ..." style strings
    def extract_name(formation_str):
        match = re.search(r"name:\s*([^,]+)", str(formation_str))
        return match.group(1).strip() if match else formation_str

    annotated_data["formation_name"] = annotated_data["formation_name"].apply(extract_name)

    # Step 2: handle stringified dicts like "{'name': 'X', ...}"
    def maybe_parse_dict(x):
        if isinstance(x, str) and x.strip().startswith("{"):
            try:
                parsed = ast.literal_eval(x)
                return parsed.get("name", x)
            except (ValueError, SyntaxError):
                return x
        return x

    annotated_data["formation_name"] = annotated_data["formation_name"].apply(maybe_parse_dict)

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
    plot_suffix = "_with_plots" if use_plots else ""
    base_name = f"single_formation_{category.lower()}{plot_suffix}_qa_pairs"
    if num_shards > 1 and shard_index is not None:
        return os.path.join(
            save_dir,
            f"{base_name}.shard_{shard_index:02d}_of_{num_shards:02d}.json",
        )
    return os.path.join(save_dir, f"{base_name}.json")


def _select_questions_for_shard(
    questions_data,
    shard_index: int = None,
    num_shards: int = 1,
):
    if num_shards <= 1 or shard_index is None:
        return questions_data
    return [
        question_data
        for i, question_data in enumerate(questions_data)
        if i % num_shards == shard_index
    ]


def merge_single_formation_shards(
    save_dir: str,
    category: str,
    use_plots: bool,
    expected_num_shards: int = None,
):
    plot_suffix = "_with_plots" if use_plots else ""
    if expected_num_shards is not None:
        shard_glob = (
            f"single_formation_{category.lower()}{plot_suffix}_qa_pairs."
            f"shard_*_of_{expected_num_shards:02d}.json"
        )
    else:
        shard_glob = (
            f"single_formation_{category.lower()}{plot_suffix}_qa_pairs.shard_*_of_*.json"
        )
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

    for source_file in source_files:
        with open(source_file, "r") as f:
            shard_data = json.load(f)

        shard_metadata = shard_data.get("metadata", {})
        shard_generation_start = shard_metadata.get("generation_start")
        if shard_generation_start:
            generation_starts.append(shard_generation_start)

        successful_combinations += shard_metadata.get("successful_combinations", 0)
        failed_combinations += shard_metadata.get("failed_combinations", 0)
        merged_generation_log.extend(shard_metadata.get("generation_log", []))

        for qa_pair in shard_data.get("qa_pairs", []):
            source_metadata = qa_pair.get("source_metadata", {})
            qa_key = (
                qa_pair.get("question"),
                source_metadata.get("well_name"),
                source_metadata.get("formation_name"),
            )
            if qa_key in seen_questions:
                continue
            seen_questions.add(qa_key)
            merged_qa_pairs.append(qa_pair)

    merged_data = {
        "metadata": {
            "category": category,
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
        },
        "qa_pairs": merged_qa_pairs,
    }

    with open(merged_output_filename, "w") as f:
        json.dump(merged_data, f, indent=2)

    print(
        f"Merged {len(shard_files)} shard file(s) for {category} into "
        f"{merged_output_filename} with {len(merged_qa_pairs)} QA pair(s)."
    )


def run_single_formation_feature_selection_answer_generation(
    category: str,
    formation_plots_dir: str,
    basin: str,
    prompt_stats_dir: str,
    eval_dir: str,
    use_plots: bool,
    save_dir: str,
    do_audit: bool,
    zone_analysis: bool,
    select_features: bool = True,
    use_finetuned_model: bool = False,
    shard_index: int = None,
    num_shards: int = 1,
):
    """Run the single formation answer generation with feature selection."""

    # Select appropriate category map
    category_maps = {
        "porosity": porosity_categories,
        "permeability": permeability_categories,
        "saturation": saturation_categories,
        "lithology": lithology_advanced_categories,
        "numerical": numerical_statistical_categories,
        "hydrocarbon": hydrocarbon_categories
    }
    
    if category not in category_maps:
        print(f"Invalid category: {category}. Valid options: {list(category_maps.keys())}")
        return
    
    category_map = category_maps[category]
    depth_unit = _resolve_depth_unit(basin)

    prompt_stats_base_dir = f"{prompt_stats_dir}/single_formation/{category}"

    print(f"="*80)
    print(f"SINGLE-FORMATION ANSWER GENERATION THROUGH FEATURE SELECTION - {category.upper()} (INCREMENTAL SAVING)")
    print(f"="*80)
    print(
        "Inference mode: "
        f"{'finetuned single-formation generator' if use_finetuned_model else 'standard single-formation generator'}"
    )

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
    incremental_saver = IncrementalQAGenerator(output_filename, category)
    if num_shards > 1 and shard_index is not None:
        incremental_saver._data["metadata"]["shard_index"] = shard_index
        incremental_saver._data["metadata"]["num_shards"] = num_shards

    # Load annotated data
    annotated_data = load_annotated_data(eval_dir, basin, category)

    columns = [
        'question',
        'well_name',
        'formation_name',
        'main_category',
        'sub_category',
    ]

    questions_data = annotated_data[columns].to_dict(orient='records')

    # Determine the parent directory for constructing paths
    well_base_path = Path(prompt_stats_base_dir)
    if well_base_path.exists() and list(well_base_path.glob("*.json")):
        well_parent_dir = well_base_path.parent
    else:
        well_parent_dir = well_base_path
    
    available_wells = os.listdir(well_parent_dir)
    questions_data = [q for q in questions_data if q['well_name'] in available_wells]

    # Distributed residual runs must exclude answers already present in the
    # canonical category output before dividing the remaining questions.
    if num_shards > 1 and shard_index is not None:
        canonical_output_filename = _build_output_filename(
            save_dir=save_dir,
            category=category,
            use_plots=use_plots,
        )
        canonical_completed_questions = set()
        if os.path.exists(canonical_output_filename):
            try:
                with open(canonical_output_filename, "r") as f:
                    canonical_data = json.load(f)
                canonical_completed_questions = {
                    qa_pair.get("question")
                    for qa_pair in canonical_data.get("qa_pairs", [])
                    if qa_pair.get("question")
                }
            except (OSError, json.JSONDecodeError) as exc:
                print(
                    f"Warning: could not load canonical output "
                    f"{canonical_output_filename}: {exc}"
                )
        questions_data = [
            question_data
            for question_data in questions_data
            if question_data["question"] not in canonical_completed_questions
        ]

    questions_data = _select_questions_for_shard(
        questions_data,
        shard_index=shard_index,
        num_shards=num_shards,
    )
    completed_questions = {
        qa_pair.get("question")
        for qa_pair in incremental_saver._data.get("qa_pairs", [])
    }
    questions_data = [
        question_data
        for question_data in questions_data
        if question_data["question"] not in completed_questions
    ]

    def generate_and_save_qa(question, well_name, formation_name, main_category, sub_category, select_features: bool):
        # Construct the well-specific directory path
        well_specific_dir = Path(well_parent_dir) / well_name / formation_name
        try:
            qa_generator = SingleFormationQAGenerator(
                well_name=well_name,
                prompt_stats_base_dir=str(well_specific_dir),
                question_categories_input=category_map,
                formation_plots_dir=formation_plots_dir,
                use_plots=use_plots,
                category=category,
                do_audit=do_audit,
                zone_analysis=zone_analysis,
                depth_unit=depth_unit,
            )
            qa_for_this_combination = 1
            print(f"Targeting {qa_for_this_combination} QA pair for {well_name} - {formation_name}")
            if use_finetuned_model:
                combination_qa_pairs = qa_generator.generate_single_formation_finetuned_model_answer_with_feature_selection(
                    question=question,
                    formation_name=formation_name,
                    main_category=main_category,
                    sub_category=sub_category,
                    select_features=select_features
                )
            else:
                combination_qa_pairs = qa_generator.generate_single_formation_answer_with_feature_selection(
                    question=question,
                    formation_name=formation_name,
                    main_category=main_category,
                    sub_category=sub_category,
                    select_features=select_features
                )
            if combination_qa_pairs:
                incremental_saver.save_qa_pairs([combination_qa_pairs], well_name, formation_name, success=True)
                print(f"✓ Generated and saved {len([combination_qa_pairs])} QA pairs for {well_name} - {formation_name}.")
            else:
                incremental_saver.save_qa_pairs([], well_name, formation_name, success=False)
                print(f"✗ No QA pairs generated for {well_name} - {formation_name}")
        except Exception as e:
            print(f"✗ Error with {well_name} - {formation_name}: {e}")
            traceback.print_exc()
            incremental_saver.save_qa_pairs([], well_name, formation_name, success=False)
    
    if num_shards > 1 and shard_index is not None:
        print(
            f"Total {category} questions to process on shard "
            f"{shard_index + 1}/{num_shards}: {len(questions_data)}"
        )
    else:
        print(f"Total {category} questions to process: {len(questions_data)}")

    with ThreadPoolExecutor(max_workers=24) as executor:
        futures = [
            executor.submit(
                generate_and_save_qa,
                q["question"],
                q["well_name"],
                q["formation_name"],
                q["main_category"],
                q["sub_category"],
                select_features
            ) for q in questions_data
        ]
        
        for i, future in enumerate(as_completed(futures), 1):
            # Optionally print progress or handle results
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
    finetuned_model: bool,
    use_plots: bool,
    shard_index: int = None,
    num_shards: int = 1,
):
    """Process a single category to answer questions with feature selection."""
    print(f"\n{'='*100}")
    print(f"PROCESSING CATEGORY: {category.upper()}")
    print(f"{'='*100}")
    
    run_single_formation_feature_selection_answer_generation(
        category = category,
        formation_plots_dir = formation_plots_dir,
        basin = basin,
        prompt_stats_dir = prompt_stats_dir,
        eval_dir = eval_dir,
        use_plots = use_plots,
        save_dir = save_dir,
        do_audit = False,
        zone_analysis = False,
        select_features = truncate_features,
        use_finetuned_model = finetuned_model,
        shard_index = shard_index,
        num_shards = num_shards,
    )

    print(f"\n✓ Completed category: {category}")

def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Generate single formation answers with feature selection.")
    parser.add_argument("--truncate_features", action='store_true', help="Enable feature truncation/selection.")
    parser.add_argument("--finetuned-model", action='store_true', help="Use the finetuned single-formation inference path.")
    parser.add_argument("--categories", nargs="+", default=["permeability", "porosity", "lithology", "hydrocarbon", "numerical", "saturation"], help="List of categories to process.")
    parser.add_argument("--save-dir", type=str, default="./evals/model/qa_pairs_single_formation", help="Directory to save generated QA pairs.")
    parser.add_argument("--basin", type=str, default="geolink", help="Basin name for question source (e.g., geolink, danish, costa).")
    parser.add_argument("--prompt-stats-dir", type=str, default="./prompt_stats_geolink", help="Base directory for prompt stats.")
    parser.add_argument("--eval-dir", type=str, default="./evals/qa_json_folder", help="Directory for loading Qs from JSON files.")
    parser.add_argument("--use-plots", action="store_true", help="Enable multimodal analysis using formation plot images.")
    parser.add_argument("--formation-plots-dir", type=str, default=None, help="Directory containing basin-rooted formation plots.")
    parser.add_argument("--max-model-len", type=int, default=None, help="Maximum context length used by the vLLM server.")
    parser.add_argument("--reserved-generation-tokens", type=int, default=None, help="Token budget reserved for model thinking/reasoning and answer generation.")
    parser.add_argument("--shard-index", type=int, default=None, help="0-based shard index for distributed category evaluation.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total number of shards for distributed category evaluation.")
    parser.add_argument("--merge-shards", action="store_true", help="Merge shard output files for the requested categories.")
    return parser.parse_args()

def main():
    start_time = time.time()
    args = parse_args()
    if args.num_shards < 1:
        raise ValueError("--num-shards must be at least 1.")
    if args.shard_index is not None and not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must be in [0, --num-shards).")

    if args.merge_shards:
        for category in args.categories:
            merge_single_formation_shards(
                save_dir=args.save_dir,
                category=category,
                use_plots=args.use_plots,
                expected_num_shards=args.num_shards if args.num_shards > 1 else None,
            )
        end_time = time.time()
        print(
            f"Time taken to merge shard outputs across {len(args.categories)} categories: "
            f"{end_time - start_time:.2f} seconds"
        )
        return

    setup_environment()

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
    if args.max_model_len:
        os.environ["MAX_MODEL_LEN"] = str(args.max_model_len)
    if args.reserved_generation_tokens:
        os.environ["RESERVED_GENERATION_TOKENS"] = str(args.reserved_generation_tokens)

    categories = args.categories

    if len(categories) == 1:
        process_category(
            categories[0],
            formation_plots_dir,
            basin,
            prompt_stats_dir,
            eval_dir,
            save_dir,
            truncate_features,
            finetuned_model,
            use_plots,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
        )
    else:
        with ProcessPoolExecutor(max_workers=min(6, len(categories))) as executor:
            futures = []
            for category in categories:
                futures.append(executor.submit(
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
                ))

            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    print(f"Error in processing: {e}")
    
    end_time = time.time()
    print(f"Time taken to process all questions across {len(categories)} categories: {end_time - start_time:.2f} seconds")

if __name__ == "__main__":
    main()
