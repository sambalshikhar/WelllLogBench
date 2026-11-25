"""
Base class for cross-formation well log QA generators.

This module provides the base functionality that is shared across
different types of QA generators (porosity, permeability, etc.).
"""

import os

def _k2cot_stop_ids(model_name):
    """Model-gated stop tokens: k2-qwen35cot uses qwen im_end (250019) which is NOT in its
    generation_config eos (only 1) -> without this, generation runs past the answer forever."""
    import os
    if "k2-qwen35cot" in str(model_name) or model_name == "k2think-grpo320-fp32" or os.environ.get("FORCE_STOP_TOKEN_IDS"):
        ids = os.environ.get("FORCE_STOP_TOKEN_IDS") or "250019,1"  # set-but-EMPTY env must fall back (2026-08-01: launcher exports '')
        return {"stop_token_ids": [int(x) for x in ids.split(",")]}
    return {}

import json
import time
import random
import traceback
import numpy as np
from typing import Dict, List, Any, Union, Optional
from openai import OpenAI
import re
import config
from pathlib import Path
from itertools import combinations

from .utils import (
    minify_whitespace, encode_image_to_base64, custom_serializer, 
    clean_nans_in_dict_final_pass, validate_formation_data_structure,
    normalize_log_name, save_context_data
)


class BaseCrossFormationQAGenerator:
    """
    Base class for generating QA pairs that analyze characteristics across multiple formations 
    within a single well using pre-computed formation statistics and optionally formation plot images.
    """
    
    # Constants for raw trace handling - to be overridden by subclasses
    RAW_TRACE_INTERVAL_THRESHOLD_M = 100000
    MAX_RAW_POINTS_PER_LOG_TRACE = 200
    KEY_LOGS_FOR_RAW_TRACE = []  # To be defined by subclasses

    @staticmethod
    def _safe_int(value: Any) -> Optional[int]:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return None
        return parsed if parsed > 0 else None

    @staticmethod
    def _is_reasoning_model(model_name: str) -> bool:
        model_name = (model_name or "").lower()
        explicit_reasoning_markers = (
            "deepseek-r1",
            "gpt-oss",
            "reasoning",
            "thinking",
        )
        non_reasoning_markers = (
            "instruct",
            "gemma",
            "llama",
        )
        if any(marker in model_name for marker in explicit_reasoning_markers):
            return True
        if any(marker in model_name for marker in non_reasoning_markers):
            return False
        if any(marker in model_name for marker in ("qwen3", "k2")):
            return True
        return False

    def _resolve_reserved_generation_tokens(self) -> int:
        env_reserved = self._safe_int(os.environ.get("RESERVED_GENERATION_TOKENS"))
        if env_reserved:
            return env_reserved
        return 8192 if self._is_reasoning_model(self.openai_model_name) else 4096
    
    def __init__(self, well_name: str, prompt_stats_base_dir: str, 
                 question_categories_input: Dict = None, api_key: str = None,
                 formation_plots_dir: str = None, use_plots: bool = False,
                 analysis_type: str = "generic", depth_unit: str = "m"):
        """
        Initialize the Cross-Formation QA Generator.
        
        Args:
            well_name: Name of the well
            prompt_stats_base_dir: Directory containing formation statistics
            question_categories_input: Question categories configuration
            api_key: OpenAI API key (optional if set as environment variable)
            formation_plots_dir: Directory containing formation plot images
            use_plots: Whether to use plot images for enhanced generation
            analysis_type: Type of analysis (e.g., "porosity", "permeability")
        """
        self.well_name = well_name
        self.prompt_stats_base_dir = Path(prompt_stats_base_dir)
        self.well_stats_dir = self.prompt_stats_base_dir
        self.analysis_type = analysis_type
        self.depth_unit = depth_unit
        
        # Plot configuration
        self.use_plots = use_plots
        self.formation_plots_dir = Path(formation_plots_dir) / self.well_name if formation_plots_dir else None
        self.available_formation_plots = {}
        
        # Load formation data for this well
        self.formation_data = self._load_formation_data()
        
        # Load available plot images if using plots
        if self.use_plots and self.formation_plots_dir:
            self._load_available_formation_plots()
        
        # OpenAI setup
        openai_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not openai_key:
            raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
        
        local_api_endpoint = os.environ.get(
            "OPENAI_API_ENDPOINT",
            config.OPENAI_API_ENDPOINT,
        )
        if "gemini" in os.environ.get("OPENAI_MODEL"):
            self.client = OpenAI(api_key=openai_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
        elif any(x in os.environ.get("OPENAI_MODEL", "").lower() for x in ["llama", "llm360", "gpt-oss-120b", "qwen"]):
            self.client = OpenAI(api_key=openai_key, base_url=local_api_endpoint, timeout=42000)
            self.client = __import__('_empty_retry').wrap(self.client)  # env-gated EMPTY_RESPONSE_RETRIES (2026-09-18)
        else:
            self.client = OpenAI(api_key=openai_key, base_url=local_api_endpoint, timeout=42000)
            self.client = __import__('_empty_retry').wrap(self.client)  # env-gated EMPTY_RESPONSE_RETRIES (2026-09-18)
        self.openai_model_name = os.environ.get("OPENAI_MODEL", "gpt-4o")
        if "openrouter" in self.openai_model_name:
            self.openai_model_name = self.openai_model_name.replace("openrouter-", "")
        print("GENERATING USING: ", self.openai_model_name)
        self.prompt_tokenizer_model_name = (
            os.environ.get("TOKENIZER_MODEL_PATH")
            or os.environ.get("HF_TOKENIZER_PATH")
            or os.environ.get("MODEL_PATH")
            or self.openai_model_name
        )
        self.max_model_len = self._safe_int(os.environ.get("MAX_MODEL_LEN"))
        self.reserved_generation_tokens = self._resolve_reserved_generation_tokens()
        if self.max_model_len:
            print(
                "PROMPT BUDGET: "
                f"max_model_len={self.max_model_len}, "
                f"reserved_generation_tokens={self.reserved_generation_tokens}"
            )
            try:
                from .qa_prompt_generator_litho import _get_prompt_tokenizer

                tokenizer_type, _, tokenizer_id = _get_prompt_tokenizer(
                    self.prompt_tokenizer_model_name
                )
                print(
                    "PROMPT TOKENIZER: "
                    f"type={tokenizer_type}, id={tokenizer_id}"
                )
            except Exception as exc:
                print(
                    "Warning: prompt tokenizer warm-up failed for "
                    f"{self.prompt_tokenizer_model_name}: {exc}"
                )
        
        # Auditor setup - to be initialized by subclasses
        self.auditor = None
        self.MAX_REVISION_ATTEMPTS = int(os.environ.get("MAX_REVISION_ATTEMPTS", "1"))
        
        # Question categories setup
        self.question_categories = question_categories_input or {}
        
        # Generated QA pairs storage
        self.qa_pairs = []
        
        # Print initialization summary
        print(f"Initialized {self.__class__.__name__} for well {self.well_name}")
        print(f"Found {len(self.formation_data)} formations: {list(self.formation_data.keys())}")
        print(f"Using plots: {self.use_plots}")
        if self.use_plots:
            print(f"Available formation plots: {len(self.available_formation_plots)}")
        print(f"Using {len(self.question_categories)} main question categories")
    
    def _load_formation_data(self) -> Dict[str, Dict]:
        """Load all formation statistics for the well."""
        formation_data = {}
        
        if not self.well_stats_dir.exists():
            print(f"Warning: No statistics directory found for well {self.well_name} at {self.well_stats_dir}")
            return formation_data
        
        for json_file in self.well_stats_dir.glob("*.json"):
            formation_name = json_file.stem
            try:
                with open(json_file, 'r') as f:
                    data = json.load(f)
                
                data = minify_whitespace(data)
                    
                # if not validate_formation_data_structure(data):
                #     print(f"Warning: {json_file} doesn't match expected structure. Skipping.")
                #     continue
                
                formation_data[formation_name] = data
                print(f"Loaded data for formation: {formation_name}")
                
                # Print key stats for verification
                if "analysis_results" in data and "statistics" in data["analysis_results"]:
                    stats = data["analysis_results"]["statistics"]
                    available_logs = len([k for k, v in stats.items() if isinstance(v, dict) and v.get('count', 0) > 0])
                    print(f"  - Available statistics: {available_logs}")
                    
            except Exception as e:
                print(f"Error loading {json_file}: {e}")
        
        return formation_data

    @staticmethod
    def _normalize_formation_plot_name(name: str) -> str:
        """Normalize formation names and plot stems for simple filename matching."""
        normalized = re.sub(r"[^a-z0-9]+", "_", str(name).lower())
        return re.sub(r"_+", "_", normalized).strip("_")

    def _get_formation_plot_name_variants(self, name: str) -> List[str]:
        """Build comparable name variants for plot stems and formation names."""
        variants = set()
        pending = [self._normalize_formation_plot_name(name)]

        while pending:
            current = pending.pop()
            if not current or current in variants:
                continue
            variants.add(current)

            stripped_suffix = re.sub(r"_(top|base|bottom|processed)$", "", current)
            if stripped_suffix != current:
                pending.append(stripped_suffix)

            stripped_index = re.sub(r"_\d+$", "", current)
            if stripped_index != current:
                pending.append(stripped_index)

        return sorted(variants, key=len, reverse=True)

    def _match_plot_stem_to_formation(self, plot_stem: str) -> Optional[str]:
        """Match a simplified plot filename stem to the best known formation name."""
        plot_variants = self._get_formation_plot_name_variants(plot_stem)
        best_match = None
        best_score = -1

        for formation_name in self.formation_data.keys():
            formation_variants = self._get_formation_plot_name_variants(formation_name)
            for formation_variant in formation_variants:
                for plot_variant in plot_variants:
                    if not formation_variant or not plot_variant:
                        continue
                    if formation_variant == plot_variant:
                        score = 1000 + len(formation_variant)
                    elif (
                        formation_variant in plot_variant
                        or plot_variant in formation_variant
                    ):
                        score = min(len(formation_variant), len(plot_variant))
                    else:
                        continue

                    if score > best_score:
                        best_score = score
                        best_match = formation_name

        return best_match
    
    def _load_available_formation_plots(self):
        """Load available formation plot images."""
        if not self.formation_plots_dir or not self.formation_plots_dir.exists():
            print(f"Warning: Formation plots directory not found: {self.formation_plots_dir}")
            return
        
        image_extensions = ['.png', '.jpg', '.jpeg']
        
        for image_file in self.formation_plots_dir.rglob("*"):
            if image_file.suffix.lower() in image_extensions:
                formation_name = self._match_plot_stem_to_formation(image_file.stem)
                if formation_name:
                    if formation_name not in self.available_formation_plots:
                        self.available_formation_plots[formation_name] = []
                    self.available_formation_plots[formation_name].append(str(image_file))
                    print(
                        f"Found plot for formation {formation_name}: {image_file.name} "
                        f"(stem '{image_file.stem}')"
                    )
                else:
                    plot_variants = self._get_formation_plot_name_variants(
                        image_file.stem
                    )
                    print(
                        f"Could not map plot stem '{image_file.stem}' "
                        f"(normalized: {plot_variants})"
                    )
    
    def _get_formation_plot_images(self, formation_names: List[str]) -> Dict[str, List[str]]:
        """Get available plot images for specified formations."""
        formation_plots = {}
        for formation_name in formation_names:
            if formation_name in self.available_formation_plots:
                formation_plots[formation_name] = self.available_formation_plots[formation_name]
        return formation_plots
    
    def _get_formation_combinations(self, min_formations: int = 2, max_formations: int =10, 
                               max_distance_m: float = 1000.0) -> List[List[str]]:
        """
        Generate combinations of formations for cross-formation analysis.
        Only includes formations that are within max_distance_m of each other.
        
        Args:
            min_formations: Minimum number of formations in a combination
            max_formations: Maximum number of formations in a combination  
            max_distance_m: Maximum distance between formations in meters
            
        Returns:
            List of formation name combinations that meet distance criteria
        """
        available_formations = list(self.formation_data.keys())
        
        if len(available_formations) < min_formations:
            print(f"Warning: Only {len(available_formations)} formations available, need at least {min_formations}")
            return []
        
        # Extract depth information for each formation
        formation_depths = {}
        for formation_name in available_formations:
            formation_data = self.formation_data[formation_name][0] #take the first lithology group for formation info
            if "formation_info" in formation_data:
                min_depth = float(formation_data["formation_info"]["min_depth"])
                max_depth = float(formation_data["formation_info"]["max_depth"])
                center_depth = (min_depth + max_depth) / 2
                formation_depths[formation_name] = {
                    'min_depth': min_depth,
                    'max_depth': max_depth,
                    'center_depth': center_depth,
                    'thickness': formation_data["formation_info"]["thickness"]
                }
            else:
                print(f"Warning: No formation_info found for {formation_name}, excluding from combinations")
        
        # Filter out formations without depth info
        valid_formations = list(formation_depths.keys())
        
        if len(valid_formations) < min_formations:
            print(f"Warning: Only {len(valid_formations)} formations have depth info, need at least {min_formations}")
            return []
        
        print(f"Formation depth summary:")
        for name, depths in formation_depths.items():
            print(f"  {name}: {depths['min_depth']:.1f}-{depths['max_depth']:.1f}m (center: {depths['center_depth']:.1f}m)")
        
        def formations_within_distance(formation_list: List[str]) -> bool:
            """Check if all formations in the list are within max_distance_m of each other."""
            if len(formation_list) < 2:
                return True
                
            # Get depth ranges for all formations in the combination
            depth_ranges = [formation_depths[f] for f in formation_list]
            
            # Method 1: Check center-to-center distances
            center_depths = [d['center_depth'] for d in depth_ranges]
            min_center = min(center_depths)
            max_center = max(center_depths)
            center_span = max_center - min_center
            
            # Method 2: Check actual overlap/separation distances
            # Sort formations by depth
            sorted_ranges = sorted(depth_ranges, key=lambda x: x['min_depth'])
            
            # Check gaps between adjacent formations
            max_gap = 0
            for i in range(len(sorted_ranges) - 1):
                current_max = sorted_ranges[i]['max_depth']
                next_min = sorted_ranges[i + 1]['min_depth']
                
                # If there's a gap (no overlap)
                if next_min > current_max:
                    gap = next_min - current_max
                    max_gap = max(max_gap, gap)
            
            # Use the more restrictive criterion
            within_distance = center_span <= max_distance_m and max_gap <= max_distance_m
            
            if not within_distance:
                formation_names_str = ", ".join(formation_list)
                # print(f"    Excluding combination [{formation_names_str}]: center span={center_span:.1f}m, max gap={max_gap:.1f}m (limit: {max_distance_m}m)")
            
            return within_distance
        combinations_list = []
        
        for num_formations in range(min_formations, min(max_formations + 1, len(available_formations) + 1)):
            for combo in combinations(available_formations, num_formations):
                combinations_list.append(list(combo))
        
        random.shuffle(combinations_list)
        return combinations_list
    
    def _prepare_cross_formation_context(self, formation_names: List[str], 
                                       main_category: str, sub_category: str) -> Dict[str, Any]:
        """Prepare context data for cross-formation analysis."""
        context = {
            "well_name": self.well_name,
            "formation_names": formation_names,
            "formations_data": {},
            "cross_formation_summary": {},
            "available_logs_across_formations": set(),
            "formation_depth_ranges": {},
            "depth_unit": self.depth_unit,
            "use_plots": self.use_plots,
            "formation_plots": {} if self.use_plots else None
        }
        
        # Get formation plots if using plots
        if self.use_plots:
            context["formation_plots"] = self._get_formation_plot_images(formation_names)
        
        # print(formation_names, self.formation_data)
        # print("******************************")
        # Collect data for each formation
        for formation_name in formation_names:
            if formation_name in self.formation_data:
                formation_data = self.formation_data[formation_name]
                context["formations_data"][formation_name] = formation_data
                
                # Extract key information from formation_info
                if "formation_info" in formation_data:
                    context["formation_depth_ranges"][formation_name] = {
                        "start": formation_data["formation_info"]["min_depth"],
                        "end": formation_data["formation_info"]["max_depth"],
                        "thickness": formation_data["formation_info"]["thickness"],
                        "name": formation_data["formation_info"]["name"]
                    }
                
                # Collect available logs from data_completeness
                if "analysis_results" in formation_data:
                    data_completeness = formation_data["analysis_results"].get("data_completeness", {})
                    available_logs = data_completeness.get("available_primary_logs", [])
                    context["available_logs_across_formations"].update(available_logs)
        
        # Convert set to list for JSON serialization
        context["available_logs_across_formations"] = list(context["available_logs_across_formations"])
        
        # Analyze cross-formation patterns
        context["cross_formation_summary"] = self._analyze_cross_formation_patterns(formation_names, main_category, sub_category)
        
        return context
    
    def _analyze_cross_formation_patterns(self, formation_names: List[str], 
                                        main_category: str, sub_category: str) -> Dict[str, Any]:
        """Analyze patterns across formations using ALL available data from JSON."""
        summary = {
            "formation_count": len(formation_names),
            "depth_span": {"min": float('inf'), "max": float('-inf')},
            "thickness_stats": [],
            "log_availability_comparison": {},
            "all_formation_statistics": {},
            "all_formation_analysis_summaries": {},
            "data_quality_summary": {}
        }
        
        # Analyze each formation using everything from JSON
        for formation_name in formation_names:
            if formation_name not in self.formation_data:
                continue
                
            formation_data = self.formation_data[formation_name]
            
            # Depth information from formation_info
            if "formation_info" in formation_data:
                start_depth = formation_data["formation_info"]["min_depth"]
                end_depth = formation_data["formation_info"]["max_depth"]
                thickness = formation_data["formation_info"]["thickness"]
                
                summary["depth_span"]["min"] = min(summary["depth_span"]["min"], start_depth)
                summary["depth_span"]["max"] = max(summary["depth_span"]["max"], end_depth)
                summary["thickness_stats"].append({
                    "formation": formation_name,
                    "thickness": thickness,
                    "depth_range": f"{start_depth:.1f}-{end_depth:.1f}{self.depth_unit}"
                })
            
            # Use ALL data from analysis_results without filtering
            if "analysis_results" in formation_data:
                analysis_results = formation_data["analysis_results"]
                
                # Data completeness - use everything
                data_completeness = analysis_results.get("data_completeness", {})
                summary["log_availability_comparison"][formation_name] = data_completeness
                
                # Data quality indicators - use everything
                quality_indicators = {}
                for key, value in analysis_results.items():
                    if key.endswith("_present") or "quality" in key.lower():
                        quality_indicators[key] = value
                summary["data_quality_summary"][formation_name] = quality_indicators
                
                # Extract ALL statistics without filtering
                statistics = analysis_results.get("statistics", {})
                all_valid_stats = {}
                for stat_key, stat_data in statistics.items():
                    if isinstance(stat_data, dict) and stat_data.get('count', 0) > 0:
                        all_valid_stats[stat_key] = stat_data
                summary["all_formation_statistics"][formation_name] = all_valid_stats
                
                # Extract ALL analysis summaries
                all_summaries = {}
                for key, value in analysis_results.items():
                    if key not in ["statistics", "data_completeness"] and isinstance(value, dict):
                        all_summaries[key] = value
                    elif key == "analysis_summary":
                        all_summaries[key] = value
                summary["all_formation_analysis_summaries"][formation_name] = all_summaries
        
        return summary
    
    def save_qa_pairs(self, filename: str = None):
        """Save all generated QA pairs to a JSON file."""
        full_filename = filename
        
        export_data = {
            "well_name_associated_with_generator": self.well_name,
            "generation_timestamp_of_this_file": time.strftime("%Y-%m-%d %H:%M:%S"),
            "generation_type": f"Cross-Formation {self.analysis_type.title()} Based",
            "openai_qna_model_used_for_generation": self.openai_model_name,
            "openai_audit_model_used_for_generation": getattr(self.auditor, 'model_name', 'Unknown'),
            "max_revision_attempts_setting": self.MAX_REVISION_ATTEMPTS,
            "use_plots": self.use_plots,
            "formation_plots_directory": str(self.formation_plots_dir) if self.formation_plots_dir else None,
            "available_formation_plots": self.available_formation_plots if self.use_plots else {},
            "total_qa_pairs_in_this_file": len(self.qa_pairs),
            "formations_available_for_well": list(self.formation_data.keys()),
            "qa_pairs": self.qa_pairs
        }
        
        try:
            with open(full_filename, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False, default=custom_serializer)
            print(f"Saved {len(self.qa_pairs)} cross-formation QA pairs to {full_filename}")
        except Exception as e:
            print(f"Error saving QA pairs to {full_filename}: {e}")
    
    # Abstract methods to be implemented by subclasses
    def _generate_cross_formation_question(self, formation_names: List[str], 
                                         main_category: str, sub_category: str,
                                         context_data: Dict[str, Any]) -> Union[str, None]:
        """Generate a cross-formation question. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _generate_cross_formation_question")
    
    def _generate_cross_formation_answer(self, question: str, formation_names: List[str],
                                       main_category: str, sub_category: str,
                                       context_data: Dict[str, Any],
                                       difficulty: str = "hard",
                                       revision_instructions: str = None) -> Union[Dict[str, str], None]:
        """Generate answer for cross-formation question. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _generate_cross_formation_answer")
    
    def generate_diverse_cross_formation_qa_set(self, total_questions: int = 5, 
                                               difficulty: str = "hard",max_distance_m=1000.0) -> List[Dict[str, Any]]:
        """Generate a diverse set of cross-formation QA pairs ensuring all categories are used at least once."""
        print(f"\nGenerating diverse set of {total_questions} '{difficulty}' cross-formation QA pairs for {self.analysis_type.upper()}...")
        print(f"Using plots: {self.use_plots}")
        
        all_new_pairs = []
        
        if len(self.formation_data) < 2:
            print(f"Error: Need at least 2 formations for cross-formation analysis. Found {len(self.formation_data)}")
            return []
        
        # Get formation combinations
        formation_combinations = self._get_formation_combinations(min_formations=2, max_formations=5,max_distance_m=max_distance_m)
        
        if not formation_combinations:
            print("No suitable formation combinations found")
            return []
        
        # Get available categories
        available_categories = []
        for main_cat, cat_data in self.question_categories.items():
            if "subcategories" in cat_data:
                for sub_cat in cat_data["subcategories"]:
                    available_categories.append((main_cat, sub_cat))
        
        if not available_categories:
            print("No available question categories")
            return []
        
        print(f"Available formation combinations: {len(formation_combinations)}")
        print(f"Available category combinations: {len(available_categories)}")
        
        # Create diverse options (formation combinations + categories)
        qa_options = []
        for combo in formation_combinations[:20]:  # Limit combinations to avoid explosion
            for main_cat, sub_cat in available_categories:
                qa_options.append((combo, main_cat, sub_cat))
        
        print(f"Total possible QA options: {len(qa_options)}")
        
        # Create a queue that ensures diversity across both formation combinations and categories
        # If total_questions > available options, shuffle and repeat
        qa_queue = qa_options.copy()
        random.shuffle(qa_queue)
        
        # If we need more questions than available options, add shuffled repeats
        while len(qa_queue) < total_questions:
            remaining_options = qa_options.copy()
            random.shuffle(remaining_options)
            qa_queue.extend(remaining_options)
        
        # Trim to exact number needed
        qa_queue = qa_queue[:total_questions]
        
        print(f"QA option selection order (first {min(5, len(qa_queue))} shown):")
        for i, (combo, main_cat, sub_cat) in enumerate(qa_queue[:5]):
            print(f"  {i+1}. Formations: {combo}, Category: {main_cat}/{sub_cat}")
        if len(qa_queue) > 5:
            print(f"  ... and {len(qa_queue) - 5} more")
        
        generated_count = 0
        attempts = 0
        max_attempts = total_questions * 3  # Allow multiple attempts
        option_index = 0
        
        while generated_count < total_questions and attempts < max_attempts:
            attempts += 1
            
            # Select option from queue to ensure diversity
            if option_index < len(qa_queue):
                combo, main_cat, sub_cat = qa_queue[option_index]
                print(f"  Using option {option_index + 1}/{len(qa_queue)}: Formations {combo}, Category '{main_cat}/{sub_cat}'")
            else:
                # Fallback to random selection if queue is exhausted (shouldn't happen)
                combo, main_cat, sub_cat = random.choice(qa_options)
                print(f"  Fallback random option: Formations {combo}, Category '{main_cat}/{sub_cat}'")
            
            print(f"Diverse Set - Target {generated_count+1}/{total_questions}: Formations {combo}, Category '{main_cat}/{sub_cat}'")
            
            try:
                pair = self.generate_single_cross_formation_qa_pair(
                    combo, main_cat, sub_cat, difficulty
                )
                
                if pair:
                    all_new_pairs.append(pair)
                    generated_count += 1
                    option_index += 1  # Move to next option only on success
                    print(f"  Progress: {generated_count}/{total_questions} QA pairs generated")
                else:
                    print(f"  Failed to generate QA for formations {combo}, category {main_cat}/{sub_cat}")
                    # Don't increment option_index, try the same option again
                
                # Small delay between generations
                if generated_count < total_questions:
                    time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_MAIN", "0.5")))
                    
            except Exception as e:
                print(f"  Error generating QA pair {attempts}: {e}")
                # Don't increment option_index on error, try the same option again
        
        # Report on diversity achieved
        used_formation_combos = set()
        used_categories = set()
        used_options = set()
        
        for qa_pair in all_new_pairs:
            if 'metadata' in qa_pair:
                # Extract formation combinations if available
                formations = qa_pair['metadata'].get('formations', [])
                if formations:
                    used_formation_combos.add(tuple(sorted(formations)))
                
                # Extract categories if available
                if 'category' in qa_pair['metadata']:
                    main_cat = qa_pair['metadata']['category'].get('main', 'unknown')
                    sub_cat = qa_pair['metadata']['category'].get('sub', 'unknown')
                    used_categories.add((main_cat, sub_cat))
                    used_options.add((tuple(sorted(formations)), main_cat, sub_cat))
        
        print(f"\nDiversity analysis:")
        print(f"  Formation combinations used: {len(used_formation_combos)} unique")
        print(f"  Categories used: {len(used_categories)} unique out of {len(available_categories)} available")
        print(f"  Total unique QA options used: {len(used_options)} out of {len(qa_options)} possible")
        print(f"  Categories used: {sorted(list(used_categories))}")
        
        print(f"Generated {len(all_new_pairs)} new cross-formation QA pairs for well {self.well_name}. Total in instance: {len(self.qa_pairs)}.")
        return all_new_pairs
    
    def generate_training_data_diverse_cross_formation_qa_set(self, total_questions: int = 5, 
                                               difficulty: str = "hard") -> List[Dict[str, Any]]:
        """Generate a diverse set of cross-formation QA pairs ensuring all categories are used at least once."""
        print(f"\nGenerating diverse set of {total_questions} '{difficulty}' cross-formation QA pairs for {self.analysis_type.upper()}...")
        print(f"Using plots: {self.use_plots}")
        
        all_new_pairs = []
        
        if len(self.formation_data) < 2:
            print(f"Error: Need at least 2 formations for cross-formation analysis. Found {len(self.formation_data)}")
            return []
        
        # Get formation combinations
        formation_combinations = self._get_formation_combinations(min_formations=2, max_formations=5)
        
        if not formation_combinations:
            print("No suitable formation combinations found")
            return []
        
        # Get available categories
        available_categories = []
        for main_cat, cat_data in self.question_categories.items():
            if "subcategories" in cat_data:
                for sub_cat in cat_data["subcategories"]:
                    available_categories.append((main_cat, sub_cat))
        
        if not available_categories:
            print("No available question categories")
            return []
        
        print(f"Available formation combinations: {len(formation_combinations)}")
        print(f"Available category combinations: {len(available_categories)}")
        
        # Create diverse options (formation combinations + categories)
        qa_options = []
        for combo in formation_combinations[:20]:  # Limit combinations to avoid explosion
            for main_cat, sub_cat in available_categories:
                qa_options.append((combo, main_cat, sub_cat))
        
        print(f"Total possible QA options: {len(qa_options)}")
        
        # Create a queue that ensures diversity across both formation combinations and categories
        # If total_questions > available options, shuffle and repeat
        qa_queue = qa_options.copy()
        random.shuffle(qa_queue)
        
        # If we need more questions than available options, add shuffled repeats
        while len(qa_queue) < total_questions:
            remaining_options = qa_options.copy()
            random.shuffle(remaining_options)
            qa_queue.extend(remaining_options)
        
        # Trim to exact number needed
        qa_queue = qa_queue[:total_questions]
        
        print(f"QA option selection order (first {min(5, len(qa_queue))} shown):")
        for i, (combo, main_cat, sub_cat) in enumerate(qa_queue[:5]):
            print(f"  {i+1}. Formations: {combo}, Category: {main_cat}/{sub_cat}")
        if len(qa_queue) > 5:
            print(f"  ... and {len(qa_queue) - 5} more")
        
        generated_count = 0
        attempts = 0
        max_attempts = total_questions * 3  # Allow multiple attempts
        option_index = 0
        
        while generated_count < total_questions and attempts < max_attempts:
            attempts += 1
            
            # Select option from queue to ensure diversity
            if option_index < len(qa_queue):
                combo, main_cat, sub_cat = qa_queue[option_index]
                print(f"  Using option {option_index + 1}/{len(qa_queue)}: Formations {combo}, Category '{main_cat}/{sub_cat}'")
            else:
                # Fallback to random selection if queue is exhausted (shouldn't happen)
                combo, main_cat, sub_cat = random.choice(qa_options)
                print(f"  Fallback random option: Formations {combo}, Category '{main_cat}/{sub_cat}'")
            
            print(f"Diverse Set - Target {generated_count+1}/{total_questions}: Formations {combo}, Category '{main_cat}/{sub_cat}'")
            
            try:
                pair = self.generate_training_data_single_cross_formation_qa_pair(
                    combo, main_cat, sub_cat, difficulty
                )
                
                if pair:
                    all_new_pairs.append(pair)
                    generated_count += 1
                    option_index += 1  # Move to next option only on success
                    print(f"  Progress: {generated_count}/{total_questions} QA pairs generated")
                else:
                    print(f"  Failed to generate QA for formations {combo}, category {main_cat}/{sub_cat}")
                    # Don't increment option_index, try the same option again
                
                # Small delay between generations
                if generated_count < total_questions:
                    time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_MAIN", "0.5")))
                    
            except Exception as e:
                print(f"  Error generating QA pair {attempts}: {e}")
                # Don't increment option_index on error, try the same option again
        
        # Report on diversity achieved
        used_formation_combos = set()
        used_categories = set()
        used_options = set()
        
        for qa_pair in all_new_pairs:
            if 'metadata' in qa_pair:
                # Extract formation combinations if available
                formations = qa_pair['metadata'].get('formations', [])
                if formations:
                    used_formation_combos.add(tuple(sorted(formations)))
                
                # Extract categories if available
                if 'category' in qa_pair['metadata']:
                    main_cat = qa_pair['metadata']['category'].get('main', 'unknown')
                    sub_cat = qa_pair['metadata']['category'].get('sub', 'unknown')
                    used_categories.add((main_cat, sub_cat))
                    used_options.add((tuple(sorted(formations)), main_cat, sub_cat))
        
        print(f"\nDiversity analysis:")
        print(f"  Formation combinations used: {len(used_formation_combos)} unique")
        print(f"  Categories used: {len(used_categories)} unique out of {len(available_categories)} available")
        print(f"  Total unique QA options used: {len(used_options)} out of {len(qa_options)} possible")
        print(f"  Categories used: {sorted(list(used_categories))}")
        
        print(f"Generated {len(all_new_pairs)} new cross-formation QA pairs for well {self.well_name}. Total in instance: {len(self.qa_pairs)}.")
        return all_new_pairs
    
    def _call_llm_for_question_generation(self, system_message: str, user_prompt: str, 
                                    formations_with_plots: List[str], formation_names: List[str],
                                    context_data: Dict[str, Any], display_category_for_qgen: str,
                                    formation_list_str: str,analysis_config) -> Union[str, None]:
        """Call LLM to generate the cross-formation question."""
        try:
            # Prepare messages for API call
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_prompt}
            ]
            
            # Add plot images if using plots (for enhanced understanding only - not mentioned in question)
            if self.use_plots and context_data.get("formation_plots") and formations_with_plots:
                formation_plots = context_data["formation_plots"]
                plot_content = []
                
                # Get analysis-specific configuration for plot guidance
                analysis_focus = analysis_config.get("analysis_focus", "petrophysical")
                
                for formation_name in formation_names:
                    if formation_name in formation_plots and formation_plots[formation_name]:
                        # Use the first available plot for each formation
                        plot_path = formation_plots[formation_name][0]
                        encoded_image = encode_image_to_base64(plot_path)
                        if encoded_image:
                            plot_content.append({
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{encoded_image}",
                                    "detail": "high"
                                }
                            })
                            plot_content.append({
                                "type": "text",
                                "text": f"[INTERNAL USE ONLY: Formation {formation_name} Well Log Plot - Use this to understand {analysis_focus} log patterns and generate more sophisticated questions about {analysis_focus} data analysis, but NEVER mention visual aspects or reveal any analysis insights in your question]"
                            })
                
                if plot_content:
                    # Modify the user message to include images for enhanced understanding
                    messages[1] = {
                        "role": "user",
                        "content": [{"type": "text", "text": user_prompt}] + plot_content
                    }
            # model_name="gemini-2.5-flash"
            model_name=self.openai_model_name
            response = self.client.chat.completions.create(
                model=model_name,
                messages=messages,
            )
            raw_content = response.choices[0].message.content
            if not isinstance(raw_content, str) or not raw_content.strip():
                finish_reason = getattr(response.choices[0], "finish_reason", "unknown")
                print(f"  LLM/API Error (Q-Gen): empty response content; finish_reason={finish_reason}")
                return None
            content = raw_content.strip()
            
            if content.startswith("Q:") and len(content) > 10:
                return content[len("Q:"):].strip()
            else:
                print(f"  Q-Gen Parse Error for {display_category_for_qgen} (Formations: {formation_list_str})")
                return None
                
        except Exception as e:
            print(f"  LLM/API Error (Q-Gen) for {display_category_for_qgen}: {e}")
            traceback.print_exc()
            return None
    
    from _mc_contract import retry_stage1

    @retry_stage1
    def _call_llm_for_answer_generation(self,client, system_message: str, user_prompt: str, 
                                  formations_with_plots: List[str], formation_names: List[str],
                                  context_data: Dict[str, Any], openai_model_name: str,
                                  question: str, formation_list_str: str,
                                  use_plots: bool = False,
                                  revision_instructions: str = None,analysis_config=None) -> Union[str, None]:
        """Call LLM to generate the answer."""
        try:
            print(f"  Generating Cross-Formation Answer for Q: '{question[:70]}...' for formations {formation_list_str} using OpenAI model {openai_model_name}...")
            
            # Select model based on whether this is a revision
            ans_gen_model = os.environ.get("OPENAI_ANSWER_MODEL", openai_model_name)
            if revision_instructions:
                ans_gen_model = os.environ.get("OPENAI_REVISION_MODEL", "gpt-4o")
            
            # Prepare messages for API call
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_prompt}
            ]
            
            analysis_focus = analysis_config.get("analysis_focus", "petrophysical")

            # Add plot images if using plots (for enhanced understanding only - not mentioned in output)
            if use_plots and context_data.get("formation_plots") and formations_with_plots:
                formation_plots = context_data["formation_plots"]
                plot_content = []
                
                for formation_name in formation_names:
                    if formation_name in formation_plots and formation_plots[formation_name]:
                        # Use the first available plot for each formation
                        plot_path = formation_plots[formation_name][0]
                        encoded_image = encode_image_to_base64(plot_path)
                        if encoded_image:
                            plot_content.append({
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{encoded_image}",
                                    "detail": "high"
                                }
                            })
                            plot_content.append({
                                "type": "text",
                                "text": f"[INTERNAL USE ONLY: Formation {formation_name} Well Log Plot - Use this to understand {analysis_focus} log patterns and make more accurate comparative statements, but DO NOT mention plots or visual analysis in your final answer]"
                            })
                
                if plot_content:
                    # Modify the user message to include images for enhanced understanding
                    messages[1] = {
                        "role": "user",
                        "content": [{"type": "text", "text": user_prompt}] + plot_content
                    }
            
            if "Qwen3-30B" in ans_gen_model:
                response = client.chat.completions.create(
                    model=ans_gen_model,
                    messages=messages,
                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": False
                        }
                    }
                )
            elif "openrouter" in os.environ.get("OPENAI_MODEL", ""):
                response = client.chat.completions.create(
                    model=ans_gen_model,
                    messages=messages,
                    extra_body={
                        "provider": {
                            "order": ["parasail"],
                            "allow_fallbacks": False,
                        },
                        "reasoning": {"enabled": True}
                    },
                )
            else:
                response = client.chat.completions.create(
                    model=ans_gen_model,
                    messages=messages,
                    extra_body={
                        "chat_template_kwargs": {
                            "reasoning_effort": __import__("os").environ.get("REASONING_EFFORT_OVERRIDE", "high")
                        },
                        **_k2cot_stop_ids(ans_gen_model),
                    }
                )
            if '**YOUR TASK:**' in user_prompt and 'DATA AVAILABLE (' in user_prompt:
                from _mc_contract import validate_response
                return validate_response(system_message, user_prompt, response)
            raw_content = response.choices[0].message.content
            finish_reason = getattr(response.choices[0], "finish_reason", "unknown")
            if not isinstance(raw_content, str) or not raw_content.strip():
                print(f"  LLM/API Error (Ans-Gen): empty response content; finish_reason={finish_reason}")
                return None
            # REGEN finish_reason gate: reject truncated generations so callers retry
            import os as _os
            if _os.environ.get("REQUIRE_FINISH_STOP", "0") == "1" and finish_reason not in ("stop", "unknown"):
                print(f"  LLM/API Error (Ans-Gen): finish_reason={finish_reason} (not stop) — rejecting")
                return None
            content = raw_content.strip()
            # Unclosed-CoT gate (2026-08-04): see multi_well/base_generator.py — validate the
            # serve-side reasoning split; in-place retry instead of storing truncated reasoning.
            if (("dpo250fr" in str(ans_gen_model)) or ("k2-qwen35cot" in str(ans_gen_model)) or ("k2v2-mix10k" in str(ans_gen_model))) and not _os.environ.get("DISABLE_UNCLOSED_GATE") and "JSON dataset to determine which keys" not in str(user_prompt)[:400]:  # 2026-09-01: gate must SKIP feature-selection calls (array outputs have no ## -> gate rejected 71% of mc FS -> keyword-default starvation)
                import sys as _sys
                if __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))) not in _sys.path:
                    _sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
                import _answer_sanitize as _SAN
                _clean = _SAN.clean_think(content)
                _bad_struct = bool(re.match(r"\s*(The user (wants|is asking)|Let me |We need |I need |I'll |First,? I )", _clean)) or ("##" not in _clean)
                if _SAN.looks_like_unclosed_cot(_clean) or _bad_struct:
                    _att = int(os.environ.get("_UNCLOSED_ATT", "0"))
                    if _att < 2:
                        print(f"  [unclosed-CoT gate] truncated reasoning — in-place retry {_att+1}/2")
                        os.environ["_UNCLOSED_ATT"] = str(_att + 1)
                        try:
                            return self._call_llm_for_answer_generation(client, system_message, user_prompt,
                                formations_with_plots, formation_names, context_data, openai_model_name,
                                question, formation_list_str, use_plots, revision_instructions, analysis_config)
                        finally:
                            os.environ["_UNCLOSED_ATT"] = "0"
                    print("  [unclosed-CoT gate] still truncated after retries — rejecting")
                    os.environ["_UNCLOSED_ATT"] = "0"
                    return None
            return content
            
        except Exception as e:
            print(f"  LLM/API Error (Ans-Gen) for Q on Formations {formation_list_str} '{question[:70]}...': {e}")
            traceback.print_exc()
            return None
