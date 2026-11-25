"""
Base class for multi-well QA generators - Corrected Version

This module provides the base functionality that is shared across
different types of QA generators (porosity, permeability, etc.) for multi-well analysis.
Fixed to handle the proper directory structure for formation plots.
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


class BaseMultiWellQAGenerator:
    """
    Base class for generating QA pairs that analyze characteristics across multiple wells 
    for a common formation using pre-computed formation statistics and optionally formation plot images.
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
    
    def __init__(self, well_names: List[str], prompt_stats_base_dir: str, 
                 question_categories_input: Dict = None, api_key: str = None,
                 formation_plots_dir: str = None, use_plots: bool = False,
                 analysis_type: str = "generic", depth_unit: str = "m"):
        """
        Initialize the Multi-Well QA Generator.
        
        Args:
            well_names: List of well names to analyze
            prompt_stats_base_dir: Directory containing formation statistics for all wells
            question_categories_input: Question categories configuration
            api_key: OpenAI API key (optional if set as environment variable)
            formation_plots_dir: Directory containing formation plot images
            use_plots: Whether to use plot images for enhanced generation
            analysis_type: Type of analysis (e.g., "porosity", "permeability")
        """
        self.well_names = well_names
        self.prompt_stats_base_dir = Path(prompt_stats_base_dir)
        self.analysis_type = analysis_type
        self.depth_unit = depth_unit
        
        # Plot configuration
        self.use_plots = use_plots
        self.formation_plots_dir = Path(formation_plots_dir) if formation_plots_dir else None
        self.available_formation_plots = {}
        
        # Load formation data for all wells
        self.wells_formation_data = self._load_wells_formation_data()
        self.common_formations = self._find_common_formations()
        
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
        print(f"Initialized {self.__class__.__name__} for wells {self.well_names}")
        print(f"Found common formations: {self.common_formations}")
        print(f"Using plots: {self.use_plots}")
        if self.use_plots:
            print(f"Available formation plots: {len(self.available_formation_plots)}")
        print(f"Using {len(self.question_categories)} main question categories")
    
    def _load_wells_formation_data(self) -> Dict[str, Dict[str, Dict]]:
        """Load formation statistics for all wells."""
        wells_data = {}
        
        for well_name in self.well_names:
            well_stats_dir = self.prompt_stats_base_dir / well_name
            formation_data = {}
            
            if not well_stats_dir.exists():
                print(f"Warning: No statistics directory found for well {well_name} at {well_stats_dir}")
                wells_data[well_name] = formation_data
                continue
            
            for json_file in well_stats_dir.glob("*.json"):
                formation_name = json_file.stem
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                    
                    data = minify_whitespace(data)
                        
                    # if not validate_formation_data_structure(data):
                    #     print(f"Warning: {json_file} doesn't match expected structure. Skipping.")
                    #     continue
                        
                    formation_data[formation_name] = data
                    print(f"Loaded data for well {well_name}, formation: {formation_name}")
                    
                    # Print key stats for verification
                    if "analysis_results" in data and "statistics" in data["analysis_results"]:
                        stats = data["analysis_results"]["statistics"]
                        available_logs = len([k for k, v in stats.items() if isinstance(v, dict) and v.get('count', 0) > 0])
                        print(f"  - Available statistics: {available_logs}")
                        
                except Exception as e:
                    print(f"Error loading {json_file}: {e}")
            
            wells_data[well_name] = formation_data
        
        return wells_data
    
    def _find_common_formations(self) -> List[str]:
        """Find formations that exist across all wells."""
        if not self.wells_formation_data:
            return []
        
        # Get formations from first well
        first_well = list(self.wells_formation_data.keys())[0]
        common_formations = set(self.wells_formation_data[first_well].keys())
        
        # Find intersection with other wells
        for well_name in self.well_names[1:]:
            if well_name in self.wells_formation_data:
                well_formations = set(self.wells_formation_data[well_name].keys())
                common_formations = common_formations.intersection(well_formations)
        
        return sorted(list(common_formations))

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

    def _match_plot_stem_to_formation(
        self, plot_stem: str, formation_names: List[str]
    ) -> Optional[str]:
        """Match a simplified plot filename stem to the best known formation name."""
        plot_variants = self._get_formation_plot_name_variants(plot_stem)
        best_match = None
        best_score = -1

        for formation_name in formation_names:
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
        """
        Load available formation plot images for all wells.
        Updated to handle the proper directory structure: formation_plots/well_name/formation_files
        """
        if not self.formation_plots_dir or not self.formation_plots_dir.exists():
            print(f"Warning: Formation plots directory not found: {self.formation_plots_dir}")
            return
        
        image_extensions = ['.png', '.jpg', '.jpeg']
        self.available_formation_plots = {}
        
        print(f"Loading formation plots from: {self.formation_plots_dir}")
        
        # Look for plots organized by well (e.g., formation_plots/6_3-2/, formation_plots/15_9-13/)
        for well_name in self.well_names:
            # Try different well name formats that might be used in directory names
            possible_well_dirs = [
                self.formation_plots_dir / well_name,
                self.formation_plots_dir / well_name.replace('-', '_'),
                self.formation_plots_dir / well_name.replace('_', '-'),
            ]
            
            well_plot_dir = None
            for possible_dir in possible_well_dirs:
                if possible_dir.exists():
                    well_plot_dir = possible_dir
                    break
            
            if not well_plot_dir:
                print(f"Warning: No plot directory found for well {well_name}")
                continue
            
            print(f"Found plot directory for well {well_name}: {well_plot_dir}")
            
            # Look for formation plot files in the well directory
            for image_file in well_plot_dir.rglob("*"):
                if image_file.suffix.lower() in image_extensions:
                    filename = image_file.name
                    print(f"  Found image file: {filename}")

                    formation_name = self._match_plot_stem_to_formation(
                        image_file.stem, self.common_formations
                    )

                    if formation_name:
                        if well_name not in self.available_formation_plots:
                            self.available_formation_plots[well_name] = {}
                        if formation_name not in self.available_formation_plots[well_name]:
                            self.available_formation_plots[well_name][formation_name] = []

                        self.available_formation_plots[well_name][formation_name].append(str(image_file))
                        print(
                            f"    Mapped plot stem '{image_file.stem}' to formation: "
                            f"{formation_name}"
                        )
                    else:
                        plot_variants = self._get_formation_plot_name_variants(
                            image_file.stem
                        )
                        print(
                            f"    Could not map plot stem '{image_file.stem}' "
                            f"(normalized: {plot_variants})"
                        )
        
        # Print summary
        total_plots = sum(len(plots) for well_plots in self.available_formation_plots.values() 
                         for plots in well_plots.values())
        print(f"Loaded {total_plots} formation plots across {len(self.available_formation_plots)} wells")
    
    def _get_well_plot_images(self, well_names: List[str], formation_name: str) -> Dict[str, List[str]]:
        """Get available plot images for specified wells and formation."""
        well_plots = {}
        for well_name in well_names:
            if (well_name in self.available_formation_plots and 
                formation_name in self.available_formation_plots[well_name]):
                well_plots[well_name] = self.available_formation_plots[well_name][formation_name]
        return well_plots
    
    def _get_well_combinations(self, min_wells: int = 2, max_wells: int = 4) -> List[List[str]]:
        """Generate combinations of wells for multi-well analysis."""
        available_wells = self.well_names
        
        if len(available_wells) < min_wells:
            print(f"Warning: Only {len(available_wells)} wells available, need at least {min_wells}")
            return []
        
        combinations_list = []
        
        for num_wells in range(min_wells, min(max_wells + 1, len(available_wells) + 1)):
            for combo in combinations(available_wells, num_wells):
                combinations_list.append(list(combo))
        
        random.shuffle(combinations_list)
        return combinations_list
    
    def _prepare_multi_well_context(self, well_names: List[str], formation_name: str,
                                   main_category: str, sub_category: str) -> Dict[str, Any]:
        """Prepare context data for multi-well analysis."""
        context = {
            "well_names": well_names,
            "formation_name": formation_name,
            "wells_data": {},
            "multi_well_summary": {},
            "available_logs_across_wells": set(),
            "well_depth_ranges": {},
            "depth_unit": self.depth_unit,
            "use_plots": self.use_plots,
            "well_plots": {} if self.use_plots else None
        }
        
        # Get well plots if using plots
        if self.use_plots:
            context["well_plots"] = self._get_well_plot_images(well_names, formation_name)
        
        # Collect data for each well
        for well_name in well_names:
            if (well_name in self.wells_formation_data and 
                formation_name in self.wells_formation_data[well_name]):
                well_formation_data = self.wells_formation_data[well_name][formation_name]
                context["wells_data"][well_name] = well_formation_data
                
                # Extract key information from formation_info
                if "formation_info" in well_formation_data:
                    context["well_depth_ranges"][well_name] = {
                        "start": well_formation_data["formation_info"]["min_depth"],
                        "end": well_formation_data["formation_info"]["max_depth"],
                        "thickness": well_formation_data["formation_info"]["thickness"],
                        "name": well_formation_data["formation_info"]["name"]
                    }
                
                # Collect available logs from data_completeness
                if "analysis_results" in well_formation_data:
                    data_completeness = well_formation_data["analysis_results"].get("data_completeness", {})
                    available_logs = data_completeness.get("available_primary_logs", [])
                    context["available_logs_across_wells"].update(available_logs)
        
        # Convert set to list for JSON serialization
        context["available_logs_across_wells"] = list(context["available_logs_across_wells"])
        
        # Analyze multi-well patterns
        context["multi_well_summary"] = self._analyze_multi_well_patterns(well_names, formation_name, main_category, sub_category)
        
        return context
    
    def _analyze_multi_well_patterns(self, well_names: List[str], formation_name: str,
                                   main_category: str, sub_category: str) -> Dict[str, Any]:
        """Analyze patterns across wells using ALL available data from JSON."""
        summary = {
            "well_count": len(well_names),
            "formation_analyzed": formation_name,
            "depth_span_across_wells": {"min": float('inf'), "max": float('-inf')},
            "thickness_stats_by_well": [],
            "log_availability_comparison": {},
            "all_wells_statistics": {},
            "all_wells_analysis_summaries": {},
            "data_quality_summary": {}
        }
        
        # Analyze each well using everything from JSON
        for well_name in well_names:
            if (well_name not in self.wells_formation_data or 
                formation_name not in self.wells_formation_data[well_name]):
                continue
                
            well_formation_data = self.wells_formation_data[well_name][formation_name]
            
            # Depth information from formation_info
            if "formation_info" in well_formation_data:
                start_depth = well_formation_data["formation_info"]["min_depth"]
                end_depth = well_formation_data["formation_info"]["max_depth"]
                thickness = well_formation_data["formation_info"]["thickness"]
                
                summary["depth_span_across_wells"]["min"] = min(summary["depth_span_across_wells"]["min"], start_depth)
                summary["depth_span_across_wells"]["max"] = max(summary["depth_span_across_wells"]["max"], end_depth)
                summary["thickness_stats_by_well"].append({
                    "well": well_name,
                    "thickness": thickness,
                    "depth_range": f"{start_depth:.1f}-{end_depth:.1f}{self.depth_unit}"
                })
            
            # Use ALL data from analysis_results without filtering
            if "analysis_results" in well_formation_data:
                analysis_results = well_formation_data["analysis_results"]
                
                # Data completeness - use everything
                data_completeness = analysis_results.get("data_completeness", {})
                summary["log_availability_comparison"][well_name] = data_completeness
                
                # Data quality indicators - use everything
                quality_indicators = {}
                for key, value in analysis_results.items():
                    if key.endswith("_present") or "quality" in key.lower():
                        quality_indicators[key] = value
                summary["data_quality_summary"][well_name] = quality_indicators
                
                # Extract ALL statistics without filtering
                statistics = analysis_results.get("statistics", {})
                all_valid_stats = {}
                for stat_key, stat_data in statistics.items():
                    if isinstance(stat_data, dict) and stat_data.get('count', 0) > 0:
                        all_valid_stats[stat_key] = stat_data
                summary["all_wells_statistics"][well_name] = all_valid_stats
                
                # Extract ALL analysis summaries
                all_summaries = {}
                for key, value in analysis_results.items():
                    if key not in ["statistics", "data_completeness"] and isinstance(value, dict):
                        all_summaries[key] = value
                    elif key == "analysis_summary":
                        all_summaries[key] = value
                summary["all_wells_analysis_summaries"][well_name] = all_summaries
        
        return summary
    
    def save_qa_pairs(self, filename: str = None):
        """Save all generated QA pairs to a JSON file."""            
        full_filename = filename
        
        export_data = {
            "wells_associated_with_generator": self.well_names,
            "common_formations_analyzed": self.common_formations,
            "generation_timestamp_of_this_file": time.strftime("%Y-%m-%d %H:%M:%S"),
            "generation_type": f"Multi-Well {self.analysis_type.title()} Based",
            "openai_qna_model_used_for_generation": self.openai_model_name,
            "openai_audit_model_used_for_generation": getattr(self.auditor, 'model_name', 'Unknown'),
            "max_revision_attempts_setting": self.MAX_REVISION_ATTEMPTS,
            "use_plots": self.use_plots,
            "formation_plots_directory": str(self.formation_plots_dir) if self.formation_plots_dir else None,
            "available_formation_plots": self.available_formation_plots if self.use_plots else {},
            "total_qa_pairs_in_this_file": len(self.qa_pairs),
            "qa_pairs": self.qa_pairs
        }
        
        try:
            with open(full_filename, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False, default=custom_serializer)
            print(f"Saved {len(self.qa_pairs)} multi-well QA pairs to {full_filename}")
        except Exception as e:
            print(f"Error saving QA pairs to {full_filename}: {e}")
    
    # Abstract methods to be implemented by subclasses
    def _generate_multi_well_question(self, well_names: List[str], formation_name: str,
                                     main_category: str, sub_category: str,
                                     context_data: Dict[str, Any]) -> Union[str, None]:
        """Generate a multi-well question. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _generate_multi_well_question")
    
    def _generate_multi_well_answer(self, question: str, well_names: List[str], formation_name: str,
                                   main_category: str, sub_category: str,
                                   context_data: Dict[str, Any],
                                   difficulty: str = "hard",
                                   revision_instructions: str = None) -> Union[Dict[str, str], None]:
        """Generate answer for multi-well question. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _generate_multi_well_answer")
    
    def generate_single_multi_well_qa_pair(self, well_names: List[str], formation_name: str,
                                          main_category: str, sub_category: str,
                                          difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single multi-well QA pair with audit-revision loop. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement generate_single_multi_well_qa_pair")
    
    def generate_diverse_multi_well_qa_set(self, total_questions: int = 5, 
                                        difficulty: str = "hard") -> List[Dict[str, Any]]:
        """Generate a diverse set of multi-well QA pairs ensuring all categories are used at least once."""
        print(f"\nGenerating diverse set of {total_questions} '{difficulty}' multi-well QA pairs for {self.analysis_type.upper()}...")
        print(f"Using plots: {self.use_plots}")
        
        all_new_pairs = []
        
        if len(self.well_names) < 2:
            print(f"Error: Need at least 2 wells for multi-well analysis. Found {len(self.well_names)}")
            return []
        
        if len(self.common_formations) < 1:
            print(f"Error: Need at least 1 common formation. Found {len(self.common_formations)}")
            return []
        
        # Get well combinations
        well_combinations = self._get_well_combinations(min_wells=2, max_wells=4)
        
        if not well_combinations:
            print("No suitable well combinations found")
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
        
        print(f"Available well combinations: {len(well_combinations)}")
        print(f"Available formations: {len(self.common_formations)}")
        print(f"Available category combinations: {len(available_categories)}")
        
        # Create diverse options (well combinations + formations + categories)
        qa_options = []
        for combo in well_combinations[:10]:  # Limit combinations to avoid explosion
            for formation in self.common_formations:
                for main_cat, sub_cat in available_categories:
                    qa_options.append((combo, formation, main_cat, sub_cat))
        
        print(f"Total possible QA options: {len(qa_options)}")
        
        # Create a queue that ensures diversity across wells, formations, and categories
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
        for i, (combo, formation, main_cat, sub_cat) in enumerate(qa_queue[:5]):
            print(f"  {i+1}. Wells: {combo}, Formation: {formation}, Category: {main_cat}/{sub_cat}")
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
                combo, formation, main_cat, sub_cat = qa_queue[option_index]
                print(f"  Using option {option_index + 1}/{len(qa_queue)}: Wells {combo}, Formation {formation}, Category '{main_cat}/{sub_cat}'")
            else:
                # Fallback to random selection if queue is exhausted (shouldn't happen)
                combo, formation, main_cat, sub_cat = random.choice(qa_options)
                print(f"  Fallback random option: Wells {combo}, Formation {formation}, Category '{main_cat}/{sub_cat}'")
            
            print(f"Diverse Set - Target {generated_count+1}/{total_questions}: Wells {combo}, Formation {formation}, Category '{main_cat}/{sub_cat}'")
            
            try:
                pair = self.generate_single_multi_well_qa_pair(
                    combo, formation, main_cat, sub_cat, difficulty
                )
                
                if pair:
                    all_new_pairs.append(pair)
                    generated_count += 1
                    option_index += 1  # Move to next option only on success
                    print(f"  Progress: {generated_count}/{total_questions} QA pairs generated")
                else:
                    print(f"  Failed to generate QA for wells {combo}, formation {formation}, category {main_cat}/{sub_cat}")
                    # Don't increment option_index, try the same option again
                
                # Small delay between generations
                if generated_count < total_questions:
                    time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_MAIN", "0.5")))
                    
            except Exception as e:
                print(f"  Error generating QA pair {attempts}: {e}")
                # Don't increment option_index on error, try the same option again
        
        # Report on diversity achieved
        used_well_combos = set()
        used_formations = set()
        used_categories = set()
        used_options = set()
        
        for qa_pair in all_new_pairs:
            if 'metadata' in qa_pair:
                # Extract well combinations if available
                wells = qa_pair['metadata'].get('wells', [])
                if wells:
                    used_well_combos.add(tuple(sorted(wells)))
                
                # Extract formations if available
                formation = qa_pair['metadata'].get('formation', None)
                if formation:
                    used_formations.add(formation)
                
                # Extract categories if available
                if 'category' in qa_pair['metadata']:
                    main_cat = qa_pair['metadata']['category'].get('main', 'unknown')
                    sub_cat = qa_pair['metadata']['category'].get('sub', 'unknown')
                    used_categories.add((main_cat, sub_cat))
                    used_options.add((tuple(sorted(wells)), formation, main_cat, sub_cat))
        
        print(f"\nDiversity analysis:")
        print(f"  Well combinations used: {len(used_well_combos)} unique")
        print(f"  Formations used: {len(used_formations)} unique out of {len(self.common_formations)} available")
        print(f"  Categories used: {len(used_categories)} unique out of {len(available_categories)} available")
        print(f"  Total unique QA options used: {len(used_options)} out of {len(qa_options)} possible")
        print(f"  Formations used: {sorted(list(used_formations))}")
        print(f"  Categories used: {sorted(list(used_categories))}")
        
        print(f"Generated {len(all_new_pairs)} new multi-well QA pairs. Total in instance: {len(self.qa_pairs)}.")
        return all_new_pairs
    
    def _call_llm_for_question_generation(self, system_message: str, user_prompt: str, 
                                         wells_with_plots: List[str], well_names: List[str],
                                         context_data: Dict[str, Any], display_category_for_qgen: str,
                                         well_list_str: str, analysis_config) -> Union[str, None]:
        """Call LLM to generate the multi-well question."""
        try:
            # Prepare messages for API call
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_prompt}
            ]
            
            # Add plot images if using plots (for enhanced understanding only - not mentioned in question)
            if self.use_plots and context_data.get("well_plots") and wells_with_plots:
                well_plots = context_data["well_plots"]
                plot_content = []
                
                # Get analysis-specific configuration for plot guidance
                analysis_focus = analysis_config.get("analysis_focus", "petrophysical")
                
                for well_name in well_names:
                    if well_name in well_plots and well_plots[well_name]:
                        # Use the first available plot for each well
                        plot_path = well_plots[well_name][0]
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
                                "text": f"[INTERNAL USE ONLY: Well {well_name} Formation Plot - Use this to understand {analysis_focus} log patterns and generate more sophisticated questions about {analysis_focus} data analysis, but NEVER mention visual aspects or reveal any analysis insights in your question]"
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
                print(f"  Q-Gen Parse Error for {display_category_for_qgen} (Wells: {well_list_str})")
                return None
                
        except Exception as e:
            print(f"  LLM/API Error (Q-Gen) for {display_category_for_qgen}: {e}")
            traceback.print_exc()
            return None
    
    from _mc_contract import retry_stage1

    @retry_stage1
    def _call_llm_for_answer_generation(self, client, system_message: str, user_prompt: str, 
                                       wells_with_plots: List[str], well_names: List[str],
                                       context_data: Dict[str, Any], openai_model_name: str,
                                       question: str, well_list_str: str,
                                       use_plots: bool = False,
                                       revision_instructions: str = None, analysis_config=None) -> Union[str, None]:
        """Call LLM to generate the answer."""
        try:
            print(f"  Generating Multi-Well Answer for Q: '{question[:70]}...' for wells {well_list_str} using OpenAI model {openai_model_name}...")
            
            # Select model based on whether this is a revision
            ans_gen_model = os.environ.get("OPENAI_ANSWER_MODEL", openai_model_name)
            if revision_instructions:
                ans_gen_model = os.environ.get("OPENAI_REVISION_MODEL", "gpt-4o")
            
            # Prepare messages for API call
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_prompt}
            ]
            
            # Add plot images if using plots (for enhanced understanding only - not mentioned in output)
            if use_plots and context_data.get("well_plots") and wells_with_plots:
                analysis_focus = analysis_config.get("analysis_focus", "petrophysical")
                well_plots = context_data["well_plots"]
                plot_content = []
                
                for well_name in well_names:
                    if well_name in well_plots and well_plots[well_name]:
                        # Use the first available plot for each well
                        plot_path = well_plots[well_name][0]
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
                                "text": f"[INTERNAL USE ONLY: Well {well_name} Formation Plot - Use this to understand {analysis_focus} log patterns and make more accurate comparative statements, but DO NOT mention plots or visual analysis in your final answer]"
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
            # Unclosed-CoT gate (2026-08-04): the k2 DPO model in fr-prompt mode emits EOS inside
            # its reasoning block ~25% of the time; the reasoning parser then yields a truncated
            # planning monologue as content. Validate HERE (pipeline-input-sanitation rule: never
            # trust the serve-side reasoning split) and retry in place instead of storing garbage.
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
                        print(f"  [unclosed-CoT gate] truncated reasoning detected — in-place retry {_att+1}/2")
                        os.environ["_UNCLOSED_ATT"] = str(_att + 1)
                        try:
                            return self._call_llm_for_answer_generation(client, system_message, user_prompt,
                                wells_with_plots, well_names, context_data, openai_model_name,
                                question, well_list_str, use_plots, revision_instructions, analysis_config)
                        finally:
                            os.environ["_UNCLOSED_ATT"] = "0"
                    print("  [unclosed-CoT gate] still truncated after retries — rejecting (row stays missing)")
                    os.environ["_UNCLOSED_ATT"] = "0"
                    return None
            return content

        except Exception as e:
            print(f"  LLM/API Error (Ans-Gen) for Q on Wells {well_list_str} '{question[:70]}...': {e}")
            traceback.print_exc()
            return None
