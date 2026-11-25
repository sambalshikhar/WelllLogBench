"""
Cross-Formation Porosity QA Generator

This module generates QA pairs
across multiple formations within a single well.
"""

import os
import json
import time
import random
import traceback
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Tuple, Union
import re

from .base_generator import BaseCrossFormationQAGenerator
from .utils import encode_image_to_base64, save_context_data, custom_serializer, _key_exists_in_data, get_json_keys_structure, _clean_selected_keys, extract_relevant_data_from_context
from .unified_auditor import UnifiedCrossFormationAuditor
from .qa_prompt_generator_litho import (
    _build_answer_generation_prompt,
    _build_cross_formation_synthesis_inference_prompt,
    _build_cross_formation_synthesis_prompt,
    _build_feature_selection_prompt,
    _build_finetuned_model_cross_formation_synthesis_prompt,
    _build_finetuned_model_individual_formation_analysis_prompt,
    _build_individual_formation_analysis_prompt,
    _build_question_generation_prompt,
    parse_synth_answer,
)


def _fixed_feature_schema(category):
    """2026-10-07 MC_FIXED_SCHEMA: the complete per-category feature-selection menu (unique statistics curve keys and unique
    analysis_summary paths at every depth, union over every context the generator produced). Unset -> None (first-unit menu)."""
    import json as _json, os as _os
    path = _os.environ.get("MC_FIXED_SCHEMA")
    if not path:
        return None
    schema = _json.load(open(path))
    assert category in schema, f"MC_FIXED_SCHEMA has no category {category!r}"
    return schema[category]


def _mc_select_all():
    """2026-10-08 MC_SELECT_ALL=1: bypass the model's feature-selection call (diagnostic)."""
    import os as _os
    return _os.environ.get("MC_SELECT_ALL") == "1"


def _minimal_paths(paths):
    paths = list(dict.fromkeys(paths))
    return [p for p in paths if not any(q != p and p.startswith(q + ".") for q in paths)]


def _inject_s1_rules(user_prompt):
    """2026-10-08 S1_RULES_FILE: insert a rules block before the per-unit task block (diagnostic)."""
    import os as _os
    path = _os.environ.get("S1_RULES_FILE")
    if not path:
        return user_prompt
    marker = "**YOUR TASK:**"
    assert user_prompt.count(marker) == 1, "S1_RULES_FILE: task marker not found exactly once"
    block = open(path).read().strip()
    i = user_prompt.index(marker)
    return user_prompt[:i] + block + "\n\n" + user_prompt[i:]


def _mc_menu_union():
    import os as _os
    return _os.environ.get("MC_MENU_UNION") == "1"


def _union_menu(context_data, units_field, summary_depth):
    """2026-10-08 MC_MENU_UNION: menu over every unit and every lithology group of the question."""
    stats, summ = [], []
    for _unit, groups in (context_data.get(units_field) or {}).items():
        for g in groups or []:
            ar = (g or {}).get("analysis_results") or {}
            if isinstance(ar.get("statistics"), dict):
                stats += get_json_keys_structure(ar["statistics"], "statistics", max_depth=1)
            if isinstance(ar.get("analysis_summary"), dict):
                summ += get_json_keys_structure(ar["analysis_summary"], "analysis_summary", max_depth=summary_depth)
    return {"statistics": list(dict.fromkeys(stats)), "analysis_summary": list(dict.fromkeys(summ))}


def _mc_selection_prompt(default_builder, question, section_name, available_keys):
    """2026-10-08 MC_SELPROMPT=singles: use the singles feature-selection prompt."""
    import os as _os
    if _os.environ.get("MC_SELPROMPT") == "singles":
        from _singles_selection_prompt import _build_single_formation_feature_selection_prompt_lithology_basis as _b
        return _b(question, section_name, available_keys)
    return default_builder(question, section_name, available_keys)


def _mc_selection_audit(question, analysis_results, available_stats_keys, available_analysis_keys, statistics_keys, analysis_summary_keys):
    import os as _os, json as _json
    if not (_os.environ.get("MC_SELPROMPT") or _os.environ.get("MC_MENU_UNION")) or not _os.environ.get("MC_AUDIT_ROOT"):
        return
    st = analysis_results.get("statistics")
    rec = dict(question=question, prompt=_os.environ.get("MC_SELPROMPT") or "default", menu_union=_mc_menu_union(),
               n_menu_first_group=len(get_json_keys_structure(st, "statistics", max_depth=1)) if isinstance(st, dict) else 0,
               n_menu=len(available_stats_keys), n_menu_summary=len(available_analysis_keys),
               statistics_keys=list(statistics_keys or []), analysis_summary_keys=list(analysis_summary_keys or []))
    _os.makedirs(_os.environ["MC_AUDIT_ROOT"], exist_ok=True)
    with open(_os.path.join(_os.environ["MC_AUDIT_ROOT"], "selection_audit.jsonl"), "a") as fh:
        fh.write(_json.dumps(rec) + "\n")

class CrossFormationQAGenerator(BaseCrossFormationQAGenerator):
    """
    Generates QA pairs that analyze system characteristics across multiple formations 
    within a single well using pre-computed formation statistics and optionally formation plot images.
    """

    def __init__(self, well_name: str, prompt_stats_base_dir: str, 
                 question_categories_input: Dict = None, api_key: str = None,
                 formation_plots_dir: str = None, use_plots: bool = False,category="porosity",do_audit=True,
                 depth_unit: str = "m"):
        """Initialize the Cross-Formation Porosity QA Generator."""
        
        # Import default categories if not provided
        if question_categories_input is None:
            try:
                from category_map_cross import porosity_cross_form_categories
                question_categories_input = porosity_cross_form_categories
            except ImportError:
                raise ValueError("No question categories provided and could not import cross_form_categories")
        
        super().__init__(
            well_name=well_name,
            prompt_stats_base_dir=prompt_stats_base_dir,
            question_categories_input=question_categories_input,
            api_key=api_key,
            formation_plots_dir=formation_plots_dir,
            use_plots=use_plots,
            analysis_type=category,
            depth_unit=depth_unit,
        )
        
        self.question_categories_input=question_categories_input
        self.use_plots=use_plots
        self.category=category
        self.do_audit=do_audit
        # Initialize auditor
        audit_model_name = os.environ.get("OPENAI_AUDIT_MODEL", "gpt-4o-mini")

        self.auditor = UnifiedCrossFormationAuditor(
            self.client,
            model_name=audit_model_name,
            use_plots=self.use_plots,
            analysis_type=category,
            depth_unit=self.depth_unit,
        )
        self.ANALYSIS_CONFIGS=self.auditor.ANALYSIS_CONFIGS[category]

    @staticmethod
    def _resolve_analysis_max_workers(task_count: int) -> int:
        """Resolve the bounded inner parallelism used for analysis fan-out."""
        default_workers = 4
        try:
            configured_workers = int(
                os.environ.get("OPENAI_ANALYSIS_MAX_WORKERS", str(default_workers))
            )
        except (TypeError, ValueError):
            configured_workers = default_workers
        configured_workers = max(1, configured_workers)
        return max(1, min(task_count, configured_workers))

    def _get_prompt_budget_kwargs(self) -> Dict[str, Any]:
        """Shared prompt-budget arguments for tokenizer-aware context trimming."""
        return {
            "max_model_len": self.max_model_len,
            "reserved_generation_tokens": self.reserved_generation_tokens,
            "model_name": self.prompt_tokenizer_model_name,
        }

    def _run_ordered_parallel_tasks(
        self,
        tasks: List[Tuple[str, Callable[[], Any]]],
        description: str,
    ) -> List[Any]:
        """Run independent tasks in parallel while preserving input order."""
        if not tasks:
            return []

        max_workers = self._resolve_analysis_max_workers(len(tasks))
        if len(tasks) == 1 or max_workers == 1:
            return [task_fn() for _, task_fn in tasks]

        print(
            f"  Parallelizing {description}: "
            f"{len(tasks)} task(s), {max_workers} worker(s)"
        )
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                (task_name, executor.submit(task_fn))
                for task_name, task_fn in tasks
            ]
            results: List[Any] = []
            for task_name, future in futures:
                try:
                    results.append(future.result())
                except Exception as exc:
                    raise RuntimeError(
                        f"{description} task '{task_name}' failed"
                    ) from exc
        return results

    def _select_cross_formation_feature_keys(
        self,
        question: str,
        formation_names: List[str],
        context_data: Dict[str, Any],
        sub_dict: Dict[str, Any],
        base_keys: List[str],
        revision_instructions: str = None,
    ) -> Tuple[Dict[str, Any], Any, List[str], Any, List[str]]:
        """Select relevant feature keys for split-analysis answer generation."""
        formation_names_str = ", ".join(formation_names)
        analysis_results = sub_dict["analysis_results"]

        available_stats_keys: List[str] = []
        available_analysis_keys: List[str] = []
        feature_tasks: List[Tuple[str, Callable[[], Any]]] = []

        print(f"=" * 80)
        _fixed = _fixed_feature_schema(self.category)
        if not _fixed and _mc_menu_union():
            _fixed = _union_menu(context_data, "formations_data", 3 if self.category == "lithology" else 2)   # MC_MENU_UNION
        if "statistics" in analysis_results or _fixed:
            available_stats_keys = list(_fixed["statistics"]) if _fixed else get_json_keys_structure(
                analysis_results["statistics"],
                "statistics",
                max_depth=1,
            )
            system_message, user_prompt = _mc_selection_prompt(_build_feature_selection_prompt, 
                question,
                "statistics",
                available_stats_keys,
            )
            feature_tasks.append(
                (
                    "statistics",
                    lambda system_message=system_message, user_prompt=user_prompt: self._call_llm_for_answer_generation(
                        self.client,
                        system_message,
                        user_prompt,
                        [],
                        formation_names,
                        context_data,
                        self.openai_model_name,
                        question,
                        formation_names_str,
                        self.use_plots,
                        revision_instructions,
                        self.ANALYSIS_CONFIGS,
                    ),
                )
            )

        if "analysis_summary" in analysis_results or _fixed:
            available_analysis_keys = list(_fixed["analysis_summary"]) if _fixed else get_json_keys_structure(
                analysis_results["analysis_summary"],
                "analysis_summary",
                max_depth=3 if self.category == "lithology" else 2,
            )
            system_message, user_prompt = _mc_selection_prompt(_build_feature_selection_prompt, 
                question,
                "analysis_summary",
                available_analysis_keys,
            )
            feature_tasks.append(
                (
                    "analysis_summary",
                    lambda system_message=system_message, user_prompt=user_prompt: self._call_llm_for_answer_generation(
                        self.client,
                        system_message,
                        user_prompt,
                        [],
                        formation_names,
                        context_data,
                        self.openai_model_name,
                        question,
                        formation_names_str,
                        self.use_plots,
                        revision_instructions,
                        self.ANALYSIS_CONFIGS,
                    ),
                )
            )

        if _mc_select_all():
            feature_tasks = []   # MC_SELECT_ALL: no selection call
        feature_results = dict(
            zip(
                [task_name for task_name, _ in feature_tasks],
                self._run_ordered_parallel_tasks(
                    feature_tasks,
                    "cross-formation feature selection",
                ),
            )
        )

        statistics_keys = feature_results.get("statistics", "")
        if "statistics" in feature_results:
            print(f"Selected statistics keys from LLM: {statistics_keys}")

        analysis_summary_keys = feature_results.get("analysis_summary", "")
        if "analysis_summary" in feature_results:
            print(
                f"Selected analysis summary keys from LLM: {analysis_summary_keys}"
            )

        statistics_keys = _clean_selected_keys(
            question,
            "statistics",
            statistics_keys,
            available_stats_keys,
        )
        print(f"Statistics keys: {statistics_keys}")
        analysis_summary_keys = _clean_selected_keys(
            question,
            "analysis_summary",
            analysis_summary_keys,
            available_analysis_keys,
        )
        print(f"Analysis summary keys: {analysis_summary_keys}")
        print(f"=" * 80)

        _mc_selection_audit(question, analysis_results, available_stats_keys, available_analysis_keys, statistics_keys, analysis_summary_keys)
        if _mc_select_all():
            statistics_keys = list(available_stats_keys)
            analysis_summary_keys = _minimal_paths(available_analysis_keys)
            print(f"[MC_SELECT_ALL] statistics {len(statistics_keys)} keys, analysis_summary {len(analysis_summary_keys)} subtrees")
        relevant_context_data = extract_relevant_data_from_context(
            context_data,
            base_keys,
            statistics_keys,
            analysis_summary_keys,
        )
        return (
            relevant_context_data,
            statistics_keys,
            available_stats_keys,
            analysis_summary_keys,
            available_analysis_keys,
        )

    def _generate_parallel_formation_analyses(
        self,
        question: str,
        formation_names: List[str],
        main_category: str,
        sub_category: str,
        context_data: Dict[str, Any],
        difficulty: str,
        revision_instructions: str,
        prompt_builder: Callable[..., Tuple[str, str, List[str]]],
        clear_system_message: bool = False,
    ) -> List[Any]:
        """Generate one analysis per formation in parallel while preserving order."""
        formation_list_str = ", ".join(formation_names)
        analysis_tasks: List[Tuple[str, Callable[[], Any]]] = []

        for index, formation_name in enumerate(formation_names):
            analysis_tasks.append(
                (
                    formation_name,
                    lambda index=index: self._generate_single_formation_analysis(
                        question,
                        formation_names,
                        index,
                        main_category,
                        sub_category,
                        context_data,
                        difficulty,
                        revision_instructions,
                        prompt_builder,
                        formation_list_str,
                        clear_system_message,
                    ),
                )
            )

        return self._run_ordered_parallel_tasks(
            analysis_tasks,
            "cross-formation individual analyses",
        )

    def _generate_single_formation_analysis(
        self,
        question: str,
        formation_names: List[str],
        index: int,
        main_category: str,
        sub_category: str,
        context_data: Dict[str, Any],
        difficulty: str,
        revision_instructions: str,
        prompt_builder: Callable[..., Tuple[str, str, List[str]]],
        formation_list_str: str,
        clear_system_message: bool = False,
    ) -> Any:
        """Generate one formation-level analysis used before synthesis."""
        system_message, user_prompt, formations_with_plots = prompt_builder(
            question,
            formation_names,
            index,
            self.question_categories,
            main_category,
            sub_category,
            context_data,
            difficulty,
            revision_instructions,
            self.use_plots,
            self.ANALYSIS_CONFIGS,
            **self._get_prompt_budget_kwargs(),
        )
        user_prompt = _inject_s1_rules(user_prompt)   # S1_RULES_FILE (unset = no-op)
        if clear_system_message and not os.environ.get("TD3_GS480_ALIGN"):
            system_message = ""
        return self._call_llm_for_answer_generation(
            self.client,
            system_message,
            user_prompt,
            formations_with_plots,
            formation_names,
            context_data,
            self.openai_model_name,
            question,
            formation_list_str,
            self.use_plots,
            revision_instructions,
            self.ANALYSIS_CONFIGS,
        )

    @staticmethod
    def _normalize_provided_formation_analyses(
        formation_names: List[str],
        formation_analyses: Union[Dict[str, Any], List[Any]],
    ) -> Union[List[str], None]:
        """Normalize externally provided stage-1 formation analyses into input order."""
        if isinstance(formation_analyses, dict):
            ordered_values = [
                formation_analyses.get(formation_name)
                for formation_name in formation_names
            ]
        elif isinstance(formation_analyses, list):
            if len(formation_analyses) != len(formation_names):
                print(
                    "Provided formation analyses length mismatch: "
                    f"expected {len(formation_names)}, got {len(formation_analyses)}"
                )
                return None
            ordered_values = list(formation_analyses)
        else:
            print(
                "Provided formation analyses must be a dict keyed by formation "
                "name or a list ordered like formation_names."
            )
            return None

        normalized_analyses: List[str] = []
        for index, value in enumerate(ordered_values):
            text = value.strip() if isinstance(value, str) else str(value).strip() if value is not None else ""
            if not text:
                print(
                    "Missing or empty stage-1 analysis for formation "
                    f"{formation_names[index]}"
                )
                return None
            normalized_analyses.append(text)
        return normalized_analyses

    @staticmethod
    def _attach_stage2_synthesis_metadata(
        final_qa_data: Dict[str, Any],
        answer_bundle: Dict[str, Any],
        analyses_field_name: str,
        analyses_value: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Persist stage-2 synthesis prompt metadata alongside finalized QA."""
        final_qa_data[analyses_field_name] = analyses_value
        final_qa_data["generation_stage"] = "stage2_synthesis"
        final_qa_data["stage1_analyses_provided"] = True
        if answer_bundle.get("synthesis_system_message"):
            final_qa_data["stage2_synthesis_system_message"] = answer_bundle[
                "synthesis_system_message"
            ]
        if answer_bundle.get("synthesis_user_prompt"):
            final_qa_data["stage2_synthesis_user_prompt"] = answer_bundle[
                "synthesis_user_prompt"
            ]
        if answer_bundle.get("raw_model_response"):
            final_qa_data["stage2_raw_model_response"] = answer_bundle[
                "raw_model_response"
            ]
        return final_qa_data

    
    def _generate_cross_formation_question(self, formation_names: List[str], 
                                     main_category: str, sub_category: str,
                                     context_data: Dict[str, Any]) -> Union[str, None]:
        """Generate a cross-formation question based on the context and category using full context data."""
        try:
            # Build the prompt components
            system_message, user_prompt, formations_with_plots = _build_question_generation_prompt(
               self.well_name,formation_names,self.question_categories_input,main_category, sub_category, context_data,self.ANALYSIS_CONFIGS,self.use_plots
            )
            
            # Generate display strings for error handling
            display_main_category_name = main_category.replace("_", " ").title()
            display_sub_category_name = sub_category.replace("_", " ").title()
            display_category_for_qgen = f"{display_main_category_name} (Focus: {display_sub_category_name})"
            formation_list_str = ", ".join(formation_names) if len(formation_names) > 2 else " and ".join(formation_names)
            
            # Call LLM to generate the question
            return self._call_llm_for_question_generation(
                system_message, user_prompt, formations_with_plots, formation_names,
                context_data, display_category_for_qgen, formation_list_str,self.ANALYSIS_CONFIGS
            )
            
        except ValueError as e:
            print(f"Prompt generation error: {e}")
            return None
        except Exception as e:
            print(f"Question generation error: {e}")
            traceback.print_exc()
        return None
    
    def _generate_cross_formation_answer_with_feature_selection(self, question: str, formation_names: List[str],
                                   main_category: str, sub_category: str,
                                   context_data: Dict[str, Any],
                                   difficulty: str = "hard",
                                   revision_instructions: str = None) -> Union[Dict[str, str], None]:
        """Generate answer for cross-formation question using feature selection approach."""
        try:
            first_key = next(iter(context_data['formations_data']))
            sub_dict = context_data['formations_data'][first_key][0]

            base_keys = []
            basic_info_keys = [
                'formation_info',
                'analysis_results.well_name',
                'analysis_results.formation_name',
            ]
            for key in basic_info_keys:
                if _key_exists_in_data(sub_dict, key):
                    base_keys.append(key)
            formation_names_str = ", ".join(formation_names)
            
            # Get statistics keys
            statistics_keys = ""
            available_stats_keys = []
            print(f"="*80)
            if 'statistics' in sub_dict['analysis_results']:
                available_stats_keys = get_json_keys_structure(
                    sub_dict['analysis_results']['statistics'],
                    'statistics',
                    max_depth=1
                )
                system_message, user_prompt = _build_feature_selection_prompt(question, 'statistics', available_stats_keys)
                print("System message for stats: ",system_message)
                print("User prompt for stats: ",user_prompt)

                statistics_keys = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, [], formation_names,
                    context_data,  self.openai_model_name, question, formation_names_str, 
                    self.use_plots, revision_instructions,self.ANALYSIS_CONFIGS
                )

                print(f"Selected statistics keys from LLM: {statistics_keys}")
            
            # Get analysis summary keys
            analysis_summary_keys = ""
            available_analysis_keys = []
            if 'analysis_summary' in sub_dict['analysis_results']:
                available_analysis_keys = get_json_keys_structure(
                    sub_dict['analysis_results']['analysis_summary'],
                    'analysis_summary',
                    max_depth=3 if self.category == "lithology" else 2
                )
                system_message, user_prompt = _build_feature_selection_prompt(question, 'analysis_summary', available_analysis_keys)
                print("System message for analysis summary: ",system_message)
                print("User prompt for analysis summary: ",user_prompt)

                analysis_summary_keys = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, [], formation_names,
                    context_data,  self.openai_model_name, question, formation_names_str, 
                    self.use_plots, revision_instructions,self.ANALYSIS_CONFIGS
                )

                print(f"Selected analysis summary keys from LLM: {analysis_summary_keys}")
            
            # Clean selected keys response from LLM
            statistics_keys = _clean_selected_keys(question, 'statistics', statistics_keys, available_stats_keys)
            print(f"Statistics keys: {statistics_keys}")
            analysis_summary_keys = _clean_selected_keys(question, 'analysis_summary', analysis_summary_keys, available_analysis_keys)
            print(f"Analysis summary keys: {analysis_summary_keys}")
            print(f"="*80)
            
            # Extract relevant lithology group features based on selected keys
            relevant_context_data = extract_relevant_data_from_context(
                context_data, base_keys, statistics_keys, analysis_summary_keys
            )

            system_message, user_prompt, formations_with_plots = _build_answer_generation_prompt(
                question, formation_names, self.question_categories, main_category, sub_category,
                relevant_context_data, difficulty, revision_instructions, self.use_plots, 
                self.ANALYSIS_CONFIGS, **self._get_prompt_budget_kwargs()
            )

            # Call LLM to generate the answer
            content = self._call_llm_for_answer_generation(
                self.client, system_message, user_prompt, formations_with_plots, 
                formation_names, relevant_context_data, self.openai_model_name, question, 
                formation_names_str, self.use_plots, revision_instructions,self.ANALYSIS_CONFIGS
            )

            if not content:
                return None

            # Parse the response
            return self._parse_answer_response(content, formation_names_str), (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys)

        except ValueError as e:
            print(f"  Ans-Gen Error: {e}")
            return None
        except Exception as e:
            print(f"  Ans-Gen Error for formations {formation_names}: {e}")
            traceback.print_exc()
            return None
    
    def _generate_finetuned_model_cross_formation_answer_split_analysis_with_feature_selection(self, question: str, formation_names: List[str],
                                   main_category: str, sub_category: str,
                                   context_data: Dict[str, Any],
                                   difficulty: str = "hard",
                                   revision_instructions: str = None) -> Union[Dict[str, str], None]:
        """Generate answer for cross-formation question using detailed template structure."""

        # Build prompt for each formation
        try:
            first_key = next(iter(context_data['formations_data']))
            sub_dict = context_data['formations_data'][first_key][0]

            base_keys = []
            basic_info_keys = [
                'formation_info',
                'analysis_results.well_name',
                'analysis_results.formation_name',
            ]
            for key in basic_info_keys:
                if _key_exists_in_data(sub_dict, key):
                    base_keys.append(key)
            formation_names_str = ", ".join(formation_names)
            (
                relevant_context_data,
                statistics_keys,
                available_stats_keys,
                analysis_summary_keys,
                available_analysis_keys,
            ) = self._select_cross_formation_feature_keys(
                question,
                formation_names,
                context_data,
                sub_dict,
                base_keys,
                revision_instructions,
            )

            formation_analyses = self._generate_parallel_formation_analyses(
                question,
                formation_names,
                main_category,
                sub_category,
                relevant_context_data,
                difficulty,
                revision_instructions,
                _build_finetuned_model_individual_formation_analysis_prompt,
                clear_system_message=True,
            )

            # REGEN none-unit gate

            import os as _os

            if _os.environ.get('REQUIRE_FINISH_STOP', '0') == '1' and any(not (isinstance(_a, str) and _a.strip()) for _a in formation_analyses):

                print('  REGEN gate: missing/empty unit analysis — failing QA for retry')

                return None
            
            system_message, user_prompt, formations_with_plots = _build_cross_formation_synthesis_prompt(
                question, formation_names, self.question_categories, main_category, sub_category,
                formation_analyses, relevant_context_data, difficulty, revision_instructions, self.use_plots, 
                self.ANALYSIS_CONFIGS, **self._get_prompt_budget_kwargs()
            )

            formation_list_str = ", ".join(formation_names)
            
            system_message = ""
            # Call LLM to generate the answer
            # SKIP_INLINE_S2 (env-gated 2026-08-12): inline synthesis is discarded by the
            # locked-v2 resynthesis flow; skip to save ~25-35% wall time. Stage-1 unchanged.
            import os as _skip_os
            if _skip_os.environ.get("SKIP_INLINE_S2"):
                content = ("[INLINE_STAGE2_SKIPPED] " * 12).strip()
            else:
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, formations_with_plots, 
                    formation_names, relevant_context_data, self.openai_model_name, question, 
                    formation_list_str, self.use_plots, revision_instructions,self.ANALYSIS_CONFIGS
                )
            if not content:
                return None
            
            formation_analyses_to_save = {
                formation_names[i]: formation_analyses[i]
                for i in range(len(formation_names))
            }
            return {
                "answer": content.strip(),
                "data_support_facts": content.strip(),
                "formation_analyses": formation_analyses_to_save,
            }, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys)
        except ValueError as e:
            print(f"  Ans-Gen Error: {e}")
            return None
        except Exception as e:
            print(f"  Ans-Gen Error for formations {formation_names}: {e}")
            traceback.print_exc()
            return None

    def _generate_cross_formation_answer_split_analysis_with_feature_selection(self, question: str, formation_names: List[str],
                                   main_category: str, sub_category: str,
                                   context_data: Dict[str, Any],
                                   difficulty: str = "hard",
                                   revision_instructions: str = None) -> Union[Dict[str, str], None]:
        """Generate answer for cross-formation question using detailed template structure."""

        # Build prompt for each formation
        try:
            first_key = next(iter(context_data['formations_data']))
            sub_dict = context_data['formations_data'][first_key][0]

            base_keys = []
            basic_info_keys = [
                'formation_info',
                'analysis_results.well_name',
                'analysis_results.formation_name',
            ]
            for key in basic_info_keys:
                if _key_exists_in_data(sub_dict, key):
                    base_keys.append(key)
            formation_names_str = ", ".join(formation_names)
            (
                relevant_context_data,
                statistics_keys,
                available_stats_keys,
                analysis_summary_keys,
                available_analysis_keys,
            ) = self._select_cross_formation_feature_keys(
                question,
                formation_names,
                context_data,
                sub_dict,
                base_keys,
                revision_instructions,
            )

            formation_analyses = self._generate_parallel_formation_analyses(
                question,
                formation_names,
                main_category,
                sub_category,
                relevant_context_data,
                difficulty,
                revision_instructions,
                _build_individual_formation_analysis_prompt,
            )

            # REGEN none-unit gate

            import os as _os

            if _os.environ.get('REQUIRE_FINISH_STOP', '0') == '1' and any(not (isinstance(_a, str) and _a.strip()) for _a in formation_analyses):

                print('  REGEN gate: missing/empty unit analysis — failing QA for retry')

                return None
            
            system_message, user_prompt, formations_with_plots = _build_cross_formation_synthesis_prompt(
                question, formation_names, self.question_categories, main_category, sub_category,
                formation_analyses, relevant_context_data, difficulty, revision_instructions, self.use_plots, 
                self.ANALYSIS_CONFIGS, **self._get_prompt_budget_kwargs()
            )

            formation_list_str = ", ".join(formation_names)
            
            # Call LLM to generate the answer
            # SKIP_INLINE_S2 (env-gated 2026-08-12): inline synthesis is discarded by the
            # locked-v2 resynthesis flow; skip to save ~25-35% wall time. Stage-1 unchanged.
            import os as _skip_os
            if _skip_os.environ.get("SKIP_INLINE_S2"):
                content = ("[INLINE_STAGE2_SKIPPED] " * 12).strip()
            else:
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, formations_with_plots, 
                    formation_names, relevant_context_data, self.openai_model_name, question, 
                    formation_list_str, self.use_plots, revision_instructions,self.ANALYSIS_CONFIGS
                )
            if not content:
                return None
            
            parsed_answer_response = self._parse_answer_response(content, formation_list_str)
            if not parsed_answer_response:
                return None

            formation_analyses_to_save = {
                formation_names[i]: formation_analyses[i]
                for i in range(len(formation_names))
            }
            parsed_answer_response["formation_analyses"] = formation_analyses_to_save
            return parsed_answer_response, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys)
        except ValueError as e:
            print(f"  Ans-Gen Error: {e}")
            return None
        except Exception as e:
            print(f"  Ans-Gen Error for formations {formation_names}: {e}")
            traceback.print_exc()
            return None
        
    def _generate_training_data_cross_formation_answer_split_analysis_with_feature_selection(self, question: str, formation_names: List[str],
                                   main_category: str, sub_category: str,
                                   context_data: Dict[str, Any],
                                   difficulty: str = "hard",
                                   revision_instructions: str = None) -> Union[Dict[str, str], None]:
        """Generate answer for cross-formation question using detailed template structure."""

        # Build prompt for each formation
        try:
            first_key = next(iter(context_data['formations_data']))
            sub_dict = context_data['formations_data'][first_key][0]

            base_keys = []
            basic_info_keys = [
                'formation_info',
                'analysis_results.well_name',
                'analysis_results.formation_name',
            ]
            for key in basic_info_keys:
                if _key_exists_in_data(sub_dict, key):
                    base_keys.append(key)
            formation_names_str = ", ".join(formation_names)
            (
                relevant_context_data,
                statistics_keys,
                available_stats_keys,
                analysis_summary_keys,
                available_analysis_keys,
            ) = self._select_cross_formation_feature_keys(
                question,
                formation_names,
                context_data,
                sub_dict,
                base_keys,
                revision_instructions,
            )

            formation_analyses = self._generate_parallel_formation_analyses(
                question,
                formation_names,
                main_category,
                sub_category,
                relevant_context_data,
                difficulty,
                revision_instructions,
                _build_individual_formation_analysis_prompt,
            )

            # REGEN none-unit gate

            import os as _os

            if _os.environ.get('REQUIRE_FINISH_STOP', '0') == '1' and any(not (isinstance(_a, str) and _a.strip()) for _a in formation_analyses):

                print('  REGEN gate: missing/empty unit analysis — failing QA for retry')

                return None
            
            system_message, user_prompt, formations_with_plots = _build_cross_formation_synthesis_prompt(
                question, formation_names, self.question_categories, main_category, sub_category,
                formation_analyses, relevant_context_data, difficulty, revision_instructions, self.use_plots, 
                self.ANALYSIS_CONFIGS, **self._get_prompt_budget_kwargs()
            )

            formation_list_str = ", ".join(formation_names)
            
            # Call LLM to generate the answer
            # SKIP_INLINE_S2 (env-gated 2026-08-12): inline synthesis is discarded by the
            # locked-v2 resynthesis flow; skip to save ~25-35% wall time. Stage-1 unchanged.
            import os as _skip_os
            if _skip_os.environ.get("SKIP_INLINE_S2"):
                content = ("[INLINE_STAGE2_SKIPPED] " * 12).strip()
            else:
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, formations_with_plots, 
                    formation_names, relevant_context_data, self.openai_model_name, question, 
                    formation_list_str, self.use_plots, revision_instructions,self.ANALYSIS_CONFIGS
                )
            if not content:
                return None
            
            formation_analyses_to_save = {
                formation_names[i]: formation_analyses[i] for i in range(len(formation_names))
            }
            
            # Parse the response
            # return self._parse_answer_response(content, formation_list_str), (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys)
            return {"answer": content.strip(),"data_support_facts": content.strip(), "formation_analyses": formation_analyses_to_save}, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys)
        except ValueError as e:
            print(f"  Ans-Gen Error: {e}")
            return None
        except Exception as e:
            print(f"  Ans-Gen Error for formations {formation_names}: {e}")
            traceback.print_exc()
            return None
    
    def _generate_cross_formation_answer_split_analysis(self, question: str, formation_names: List[str],
                                   main_category: str, sub_category: str,
                                   context_data: Dict[str, Any],
                                   difficulty: str = "hard",
                                   revision_instructions: str = None) -> Union[Dict[str, str], None]:
        """Generate answer for cross-formation question using detailed template structure."""

        # Build prompt for each formation
        try:
            formation_analyses = self._generate_parallel_formation_analyses(
                question,
                formation_names,
                main_category,
                sub_category,
                context_data,
                difficulty,
                revision_instructions,
                _build_individual_formation_analysis_prompt,
            )
            # REGEN none-unit gate
            import os as _os
            if _os.environ.get('REQUIRE_FINISH_STOP', '0') == '1' and any(not (isinstance(_a, str) and _a.strip()) for _a in formation_analyses):
                print('  REGEN gate: missing/empty unit analysis — failing QA for retry')
                return None
            
            system_message, user_prompt, formations_with_plots = _build_cross_formation_synthesis_prompt(
                question, formation_names, self.question_categories, main_category, sub_category,
                formation_analyses, context_data, difficulty, revision_instructions, self.use_plots,
                self.ANALYSIS_CONFIGS, **self._get_prompt_budget_kwargs()
            )

            formation_list_str = ", ".join(formation_names)
            
            # Call LLM to generate the answer
            # SKIP_INLINE_S2 (env-gated 2026-08-12): inline synthesis is discarded by the
            # locked-v2 resynthesis flow; skip to save ~25-35% wall time. Stage-1 unchanged.
            import os as _skip_os
            if _skip_os.environ.get("SKIP_INLINE_S2"):
                content = ("[INLINE_STAGE2_SKIPPED] " * 12).strip()
            else:
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, formations_with_plots, 
                    formation_names, context_data, self.openai_model_name, question, 
                    formation_list_str, self.use_plots, revision_instructions,self.ANALYSIS_CONFIGS
                )
            if not content:
                return None
            
            formation_analyses_to_save = {
                formation_names[i]: formation_analyses[i]
                for i in range(len(formation_names))
            }
            if "ministral-3-8b" in self.openai_model_name.lower():
                return {
                    "answer": content.strip(),
                    "data_support_facts": content.strip(),
                    "formation_analyses": formation_analyses_to_save,
                }
            return {
                "answer": content.strip(),
                "data_support_facts": content.strip(),
                "formation_analyses": formation_analyses_to_save,
            }
        except ValueError as e:
            print(f"  Ans-Gen Error: {e}")
            return None
        except Exception as e:
            print(f"  Ans-Gen Error for formations {formation_names}: {e}")
            traceback.print_exc()
            return None

    def _generate_cross_formation_stage2_answer_from_analyses(
        self,
        question: str,
        formation_names: List[str],
        context_data: Dict[str, Any],
        formation_analyses: Union[Dict[str, Any], List[Any]],
        difficulty: str = "hard",
        revision_instructions: str = None,
    ) -> Union[Dict[str, Any], None]:
        """Generate a stage-2 answer using precomputed stage-1 formation analyses."""
        try:
            ordered_formation_analyses = self._normalize_provided_formation_analyses(
                formation_names,
                formation_analyses,
            )
            if not ordered_formation_analyses:
                return None

            system_message, user_prompt, formations_with_plots = (
                _build_cross_formation_synthesis_inference_prompt(
                    question=question,
                    formation_names=formation_names,
                    formation_analyses=ordered_formation_analyses,
                    well_name=self.well_name,
                    revision_instructions=revision_instructions,
                    depth_unit=self.depth_unit,
                    **self._get_prompt_budget_kwargs(),
                )
            )

            formation_list_str = ", ".join(formation_names)
            # SKIP_INLINE_S2 (env-gated 2026-08-12): inline synthesis is discarded by the
            # locked-v2 resynthesis flow; skip to save ~25-35% wall time. Stage-1 unchanged.
            import os as _skip_os
            if _skip_os.environ.get("SKIP_INLINE_S2"):
                content = ("[INLINE_STAGE2_SKIPPED] " * 12).strip()
            else:
                content = self._call_llm_for_answer_generation(
                    self.client,
                    system_message,
                    user_prompt,
                    formations_with_plots,
                    formation_names,
                    context_data,
                    self.openai_model_name,
                    question,
                    formation_list_str,
                    False,
                    revision_instructions,
                    self.ANALYSIS_CONFIGS,
                )
            if not content:
                return None

            parsed_answer = parse_synth_answer(content)
            if not parsed_answer:
                print(
                    "  Stage-2 synth parse error for formations "
                    f"{formation_names} in well {self.well_name}."
                )
                return None

            formation_analyses_to_save = {
                formation_names[i]: ordered_formation_analyses[i]
                for i in range(len(formation_names))
            }
            return {
                "answer": parsed_answer,
                "data_support_facts": parsed_answer,
                "formation_analyses": formation_analyses_to_save,
                "synthesis_system_message": system_message,
                "synthesis_user_prompt": user_prompt,
                "raw_model_response": content.strip(),
            }
        except ValueError as e:
            print(f"  Ans-Gen Error: {e}")
            return None
        except Exception as e:
            print(f"  Ans-Gen Error for formations {formation_names}: {e}")
            traceback.print_exc()
            return None

    def _generate_cross_formation_answer(self, question: str, formation_names: List[str],
                                   main_category: str, sub_category: str,
                                   context_data: Dict[str, Any],
                                   difficulty: str = "hard",
                                   revision_instructions: str = None) -> Union[Dict[str, str], None]:
        """Generate answer for cross-formation question using detailed template structure."""

        # Build the prompt components
        system_message, user_prompt, formations_with_plots = _build_answer_generation_prompt(
            question, formation_names, self.question_categories, main_category, sub_category,
            context_data, difficulty, revision_instructions, self.use_plots,
            self.ANALYSIS_CONFIGS, **self._get_prompt_budget_kwargs()
        )
        
        formation_list_str = ", ".join(formation_names)
        
        # Call LLM to generate the answer
        content = self._call_llm_for_answer_generation(
            self.client, system_message, user_prompt, formations_with_plots, 
            formation_names, context_data, self.openai_model_name, question, 
            formation_list_str, self.use_plots, revision_instructions,self.ANALYSIS_CONFIGS
        )
        if not content:
            return None
        
        # Parse the response
        return self._parse_answer_response(content, formation_list_str)
            
        # except ValueError as e:
        #     print(f"  Ans-Gen Error: {e}")
        #     return None
        # except Exception as e:
        #     print(f"  Ans-Gen Error for formations {formation_names}: {e}")
        #     traceback.print_exc()
        #     return None

    def _parse_answer_response(self, content: str, formation_name: str) -> Union[Dict[str, str], None]:
        """Parse the answer response and extract components."""
        parts = {}
        ordered_markers = [
            "A:", "REASONING:",
            "MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:",
            "IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:",
            "ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:",
        ]
        current_pos = 0
        for i, marker in enumerate(ordered_markers):
            idx = content.find(marker, current_pos)
            if idx == -1:
                print(f"  Ans-Gen Parse Error (Formation: {formation_name}): Marker '{marker}' missing -> SALVAGE raw (2026-08-02: k2 synthesis often skips markers; stage-2 is re-synthesized by the locked v2 module anyway)")
                import sys as _sys
                _ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
                if _ROOT not in _sys.path: _sys.path.insert(0, _ROOT)
                import _answer_sanitize as _SAN
                _c = _SAN.clean_think(content)
                _a = _c.split("A:", 1)[1] if "A:" in _c[:2000] else _c
                return {"answer": _a.strip(), "data_support_facts": "", "parse_salvaged": True}
            parts[marker] = idx
            if i > 0 and parts[marker] < parts[ordered_markers[i-1]]:
                print(f"  Ans-Gen Parse Error (Formation: {formation_name}): Marker order broken -> SALVAGE raw")
                import sys as _sys
                _ROOT = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
                if _ROOT not in _sys.path: _sys.path.insert(0, _ROOT)
                import _answer_sanitize as _SAN
                _c = _SAN.clean_think(content)
                return {"answer": _c.strip(), "data_support_facts": "", "parse_salvaged": True}
            current_pos = idx + len(marker)
        
        return {
            "answer": content[parts["A:"]+len("A:"):parts["REASONING:"]].strip(),
            "data_support_facts": content[parts["REASONING:"]+len("REASONING:"):parts["MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:"]].strip()
        }

    def generate_single_cross_formation_answer_with_feature_selection(
            self, question: str, formation_names: List[str],
            main_category: str, sub_category: str,
            difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single cross-formation answer using feature selection given a question and formation names"""
        print(f"Generating single cross-formation answer with feature selection for formations {formation_names} on question: {question}")

        context_data = self._prepare_cross_formation_context(formation_names, main_category, sub_category)
        # print("Context Data:\n",context_data)

        # Generate and audit answer with revision loop
        formations_str_for_id = "_".join([re.sub(r'[^\w\.-]', '_', f) for f in formation_names])
        qa_id = f"cross_form_{self.category}_{self.well_name}_{formations_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"

        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0
        
        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formations {formation_names}: {current_revision_instructions[:100]}...")
            
            answer_bundle, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys) = self._generate_cross_formation_answer_with_feature_selection(
                question, formation_names, main_category, sub_category, 
                context_data, difficulty, current_revision_instructions
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formations {formation_names} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formations {formation_names}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust cross-formation comparative answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "summarized_evidence_generated_by_llm": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_names": formation_names,
                "formation_analyses": answer_bundle["formation_analyses"],
                "context_data": context_data,
                "selected_keys": {
                    "statistics": statistics_keys,
                    "available_statistics_keys": available_stats_keys,
                    "analysis_summary": analysis_summary_keys,
                    "available_analysis_summary_keys": available_analysis_keys
                }
            }

            if not self.do_audit:
                current_audit_entry = {
                "attempt": answer_generation_attempt_count,
                "error": "Audit skipped",
                "overall_verdict": "Keep",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                audit_history.append(current_audit_entry)
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                print(f"Cross-formation QA pair for formation {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                break

            
            # Audit the QA pair
            audit_result = (self.auditor.audit_cross_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )) if self.do_audit else None
            
            current_audit_entry = audit_result if audit_result else {
                "attempt": answer_generation_attempt_count,
                "error": "Audit process itself failed",
                "overall_verdict": "discard",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            if "attempt" not in current_audit_entry:
                current_audit_entry["attempt"] = answer_generation_attempt_count
            audit_history.append(current_audit_entry)
            time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
            
            verdict = current_audit_entry.get("overall_verdict", "discard")
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formations {formation_names}: {verdict}")
            
            if verdict == "keep":
                print(f"  Cross-formation QA pair for formations {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the cross-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formations {formation_names}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Cross-formation QA pair for formations {formation_names} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formations {formation_names} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited cross-formation QA pair ID: {final_qa_data['qa_id']} for formations {formation_names}.")
        else:
            print(f"  Failed to produce an acceptable cross-formation QA pair for formations {formation_names} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data
    
    def generate_finetuned_model_single_cross_formation_answer_split_analysis_with_feature_selection(
            self, question: str, formation_names: List[str],
            main_category: str, sub_category: str,
            difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single cross-formation answer using feature selection given a question and formation names"""
        print(f"Generating single cross-formation answer with feature selection for formations {formation_names} on question: {question}")

        context_data = self._prepare_cross_formation_context(formation_names, main_category, sub_category)
        # print("Context Data:\n",context_data)

        # Generate and audit answer with revision loop
        formations_str_for_id = "_".join([re.sub(r'[^\w\.-]', '_', f) for f in formation_names])
        qa_id = f"cross_form_{self.category}_{self.well_name}_{formations_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"

        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0
        
        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formations {formation_names}: {current_revision_instructions[:100]}...")
            
            generation_result = self._generate_finetuned_model_cross_formation_answer_split_analysis_with_feature_selection(
                question, formation_names, main_category, sub_category, 
                context_data, difficulty, current_revision_instructions
            )
            if not generation_result:
                answer_bundle = None
                statistics_keys, available_stats_keys = [], []
                analysis_summary_keys, available_analysis_keys = [], []
            else:
                answer_bundle, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys) = generation_result

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formations {formation_names} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formations {formation_names}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust cross-formation comparative answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "summarized_evidence_generated_by_llm": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_names": formation_names,
                "formation_analyses": answer_bundle["formation_analyses"],
                "context_data": context_data,
                "selected_keys": {
                    "statistics": statistics_keys,
                    "available_statistics_keys": available_stats_keys,
                    "analysis_summary": analysis_summary_keys,
                    "available_analysis_summary_keys": available_analysis_keys
                }
            }

            if not self.do_audit:
                current_audit_entry = {
                "attempt": answer_generation_attempt_count,
                "error": "Audit skipped",
                "overall_verdict": "Keep",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                audit_history.append(current_audit_entry)
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                print(f"Cross-formation QA pair for formation {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                break

            
            # Audit the QA pair
            audit_result = (self.auditor.audit_cross_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )) if self.do_audit else None
            
            current_audit_entry = audit_result if audit_result else {
                "attempt": answer_generation_attempt_count,
                "error": "Audit process itself failed",
                "overall_verdict": "discard",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            if "attempt" not in current_audit_entry:
                current_audit_entry["attempt"] = answer_generation_attempt_count
            audit_history.append(current_audit_entry)
            time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
            
            verdict = current_audit_entry.get("overall_verdict", "discard")
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formations {formation_names}: {verdict}")
            
            if verdict == "keep":
                print(f"  Cross-formation QA pair for formations {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the cross-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formations {formation_names}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Cross-formation QA pair for formations {formation_names} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formations {formation_names} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited cross-formation QA pair ID: {final_qa_data['qa_id']} for formations {formation_names}.")
        else:
            print(f"  Failed to produce an acceptable cross-formation QA pair for formations {formation_names} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data

    def generate_single_cross_formation_answer_split_analysis_with_feature_selection(
            self, question: str, formation_names: List[str],
            main_category: str, sub_category: str,
            difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single cross-formation answer using feature selection given a question and formation names"""
        print(f"Generating single cross-formation answer with feature selection for formations {formation_names} on question: {question}")

        context_data = self._prepare_cross_formation_context(formation_names, main_category, sub_category)
        # print("Context Data:\n",context_data)

        # Generate and audit answer with revision loop
        formations_str_for_id = "_".join([re.sub(r'[^\w\.-]', '_', f) for f in formation_names])
        qa_id = f"cross_form_{self.category}_{self.well_name}_{formations_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"

        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0
        
        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formations {formation_names}: {current_revision_instructions[:100]}...")
            
            answer_bundle, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys) = self._generate_cross_formation_answer_split_analysis_with_feature_selection(
                question, formation_names, main_category, sub_category, 
                context_data, difficulty, current_revision_instructions
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formations {formation_names} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formations {formation_names}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust cross-formation comparative answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "summarized_evidence_generated_by_llm": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_names": formation_names,
                "formation_analyses": answer_bundle["formation_analyses"],
                "context_data": context_data,
                "selected_keys": {
                    "statistics": statistics_keys,
                    "available_statistics_keys": available_stats_keys,
                    "analysis_summary": analysis_summary_keys,
                    "available_analysis_summary_keys": available_analysis_keys
                }
            }

            if not self.do_audit:
                current_audit_entry = {
                "attempt": answer_generation_attempt_count,
                "error": "Audit skipped",
                "overall_verdict": "Keep",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                audit_history.append(current_audit_entry)
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                print(f"Cross-formation QA pair for formation {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                break

            
            # Audit the QA pair
            audit_result = (self.auditor.audit_cross_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )) if self.do_audit else None
            
            current_audit_entry = audit_result if audit_result else {
                "attempt": answer_generation_attempt_count,
                "error": "Audit process itself failed",
                "overall_verdict": "discard",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            if "attempt" not in current_audit_entry:
                current_audit_entry["attempt"] = answer_generation_attempt_count
            audit_history.append(current_audit_entry)
            time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
            
            verdict = current_audit_entry.get("overall_verdict", "discard")
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formations {formation_names}: {verdict}")
            
            if verdict == "keep":
                print(f"  Cross-formation QA pair for formations {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the cross-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formations {formation_names}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Cross-formation QA pair for formations {formation_names} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formations {formation_names} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited cross-formation QA pair ID: {final_qa_data['qa_id']} for formations {formation_names}.")
        else:
            print(f"  Failed to produce an acceptable cross-formation QA pair for formations {formation_names} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data
    
    def generate_training_data_single_cross_formation_answer_split_analysis_with_feature_selection(
            self, question: str, formation_names: List[str],
            main_category: str, sub_category: str,
            difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single cross-formation answer using feature selection given a question and formation names"""
        print(f"Generating single cross-formation answer with feature selection for formations {formation_names} on question: {question}")

        context_data = self._prepare_cross_formation_context(formation_names, main_category, sub_category)
        # print("Context Data:\n",context_data)

        # Generate and audit answer with revision loop
        formations_str_for_id = "_".join([re.sub(r'[^\w\.-]', '_', f) for f in formation_names])
        qa_id = f"cross_form_{self.category}_{self.well_name}_{formations_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"

        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0
        
        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formations {formation_names}: {current_revision_instructions[:100]}...")
            
            answer_bundle, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys) = self._generate_training_data_cross_formation_answer_split_analysis_with_feature_selection(
                question, formation_names, main_category, sub_category, 
                context_data, difficulty, current_revision_instructions
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formations {formation_names} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formations {formation_names}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust cross-formation comparative answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "summarized_evidence_generated_by_llm": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_names": formation_names,
                "context_data": context_data,
                "formation_analyses": answer_bundle["formation_analyses"],
                "selected_keys": {
                    "statistics": statistics_keys,
                    "available_statistics_keys": available_stats_keys,
                    "analysis_summary": analysis_summary_keys,
                    "available_analysis_summary_keys": available_analysis_keys
                }
            }

            if not self.do_audit:
                current_audit_entry = {
                "attempt": answer_generation_attempt_count,
                "error": "Audit skipped",
                "overall_verdict": "Keep",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                audit_history.append(current_audit_entry)
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                print(f"Cross-formation QA pair for formation {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                break

            
            # Audit the QA pair
            audit_result = (self.auditor.audit_cross_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )) if self.do_audit else None
            
            current_audit_entry = audit_result if audit_result else {
                "attempt": answer_generation_attempt_count,
                "error": "Audit process itself failed",
                "overall_verdict": "discard",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            if "attempt" not in current_audit_entry:
                current_audit_entry["attempt"] = answer_generation_attempt_count
            audit_history.append(current_audit_entry)
            time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
            
            verdict = current_audit_entry.get("overall_verdict", "discard")
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formations {formation_names}: {verdict}")
            
            if verdict == "keep":
                print(f"  Cross-formation QA pair for formations {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the cross-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formations {formation_names}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Cross-formation QA pair for formations {formation_names} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formations {formation_names} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited cross-formation QA pair ID: {final_qa_data['qa_id']} for formations {formation_names}.")
        else:
            print(f"  Failed to produce an acceptable cross-formation QA pair for formations {formation_names} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data
    
    def generate_single_cross_formation_answer_split_analysis(
            self, question: str, formation_names: List[str],
            main_category: str, sub_category: str,
            difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single cross-formation answer given a question and formation names with split analysis (analyze each formation separately before synthesizing)"""
        print(f"Generating single cross-formation answer with split analysis for formations {formation_names} on question: {question}")

        context_data = self._prepare_cross_formation_context(formation_names, main_category, sub_category)
        
        # Generate and audit answer with revision loop
        formations_str_for_id = "_".join([re.sub(r'[^\w\.-]', '_', f) for f in formation_names])
        qa_id = f"cross_form_{self.category}_{self.well_name}_{formations_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"

        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0
        
        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formations {formation_names}: {current_revision_instructions[:100]}...")
            
            answer_bundle = self._generate_cross_formation_answer_split_analysis(
                question, formation_names, main_category, sub_category, 
                context_data, difficulty, current_revision_instructions
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formations {formation_names} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formations {formation_names}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust cross-formation comparative answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "summarized_evidence_generated_by_llm": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_names": formation_names,
                "formation_analyses": answer_bundle.get("formation_analyses", {}),
                "context_data": context_data
            }

            if not self.do_audit:
                current_audit_entry = {
                "attempt": answer_generation_attempt_count,
                "error": "Audit skipped",
                "overall_verdict": "Keep",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                audit_history.append(current_audit_entry)
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                print(f"Cross-formation QA pair for formation {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                break

            
            # Audit the QA pair
            audit_result = (self.auditor.audit_cross_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )) if self.do_audit else None
            
            current_audit_entry = audit_result if audit_result else {
                "attempt": answer_generation_attempt_count,
                "error": "Audit process itself failed",
                "overall_verdict": "discard",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            if "attempt" not in current_audit_entry:
                current_audit_entry["attempt"] = answer_generation_attempt_count
            audit_history.append(current_audit_entry)
            time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
            
            verdict = current_audit_entry.get("overall_verdict", "discard")
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formations {formation_names}: {verdict}")
            
            if verdict == "keep":
                print(f"  Cross-formation QA pair for formations {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the cross-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formations {formation_names}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Cross-formation QA pair for formations {formation_names} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formations {formation_names} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited cross-formation QA pair ID: {final_qa_data['qa_id']} for formations {formation_names}.")
        else:
            print(f"  Failed to produce an acceptable cross-formation QA pair for formations {formation_names} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data

    def generate_single_cross_formation_stage2_answer_from_analyses(
        self,
        question: str,
        formation_names: List[str],
        main_category: str,
        sub_category: str,
        formation_analyses: Union[Dict[str, Any], List[Any]],
        difficulty: str = "hard",
    ) -> Union[Dict[str, Any], None]:
        """Generate a finalized stage-2 QA pair from existing formation analyses."""
        print(
            "Generating stage-2 cross-formation answer from existing analyses "
            f"for formations {formation_names} on question: {question}"
        )

        context_data = self._prepare_cross_formation_context(
            formation_names,
            main_category,
            sub_category,
        )

        formations_str_for_id = "_".join([re.sub(r"[^\w\.-]", "_", f) for f in formation_names])
        qa_id = (
            f"cross_form_stage2_{self.category}_{self.well_name}_{formations_str_for_id}_"
            f"{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"
        )

        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0

        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(
                    f"  Applying revision instructions for formations "
                    f"{formation_names}: {current_revision_instructions[:100]}..."
                )

            answer_bundle = self._generate_cross_formation_stage2_answer_from_analyses(
                question,
                formation_names,
                context_data,
                formation_analyses,
                difficulty,
                current_revision_instructions,
            )

            if not answer_bundle:
                print(
                    f"  Failed to generate answer bundle for formations "
                    f"{formation_names} (Attempt {answer_generation_attempt_count})."
                )
                audit_history.append(
                    {
                        "attempt": answer_generation_attempt_count,
                        "error": "Answer generation failed",
                        "overall_verdict": "discard",
                        "notes": (
                            f"Failed at answer gen attempt "
                            f"{answer_generation_attempt_count}"
                        ),
                        "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(
                        f"  Exhausted all answer generation attempts for "
                        f"formations {formation_names}. Discarding."
                    )
                    break
                current_revision_instructions = (
                    "Previous stage-2 synthesis failed. Please produce a "
                    "robust cross-formation comparative answer using only "
                    "the question, the log-units reference, and the provided "
                    "individual formation analyses."
                )
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue

            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "summarized_evidence_generated_by_llm": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_names": formation_names,
                "formation_analyses": answer_bundle["formation_analyses"],
                "context_data": context_data,
            }

            if not self.do_audit:
                current_audit_entry = {
                    "attempt": answer_generation_attempt_count,
                    "error": "Audit skipped",
                    "overall_verdict": "Keep",
                    "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                audit_history.append(current_audit_entry)
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id,
                    question,
                    answer_bundle,
                    context_data,
                    formation_names,
                    main_category,
                    sub_category,
                    difficulty,
                    audit_history,
                )
                final_qa_data = self._attach_stage2_synthesis_metadata(
                    final_qa_data,
                    answer_bundle,
                    "formation_analyses",
                    current_qa_for_audit["formation_analyses"],
                )
                print(
                    f"Cross-formation stage-2 QA pair for formation "
                    f"{formation_names} KEPT after attempt "
                    f"{answer_generation_attempt_count}."
                )
                break

            audit_result = (self.auditor.audit_cross_formation_qa_pair(
                current_qa_for_audit,
                context_data,
                main_category,
                sub_category,
            )) if self.do_audit else None

            current_audit_entry = audit_result if audit_result else {
                "attempt": answer_generation_attempt_count,
                "error": "Audit process itself failed",
                "overall_verdict": "discard",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            if "attempt" not in current_audit_entry:
                current_audit_entry["attempt"] = answer_generation_attempt_count
            audit_history.append(current_audit_entry)
            time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))

            verdict = current_audit_entry.get("overall_verdict", "discard")
            print(
                f"  Attempt {answer_generation_attempt_count} Audit Verdict "
                f"for formations {formation_names}: {verdict}"
            )

            if verdict == "keep":
                print(
                    f"  Cross-formation stage-2 QA pair for formations "
                    f"{formation_names} KEPT after attempt "
                    f"{answer_generation_attempt_count}."
                )
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id,
                    question,
                    answer_bundle,
                    context_data,
                    formation_names,
                    main_category,
                    sub_category,
                    difficulty,
                    audit_history,
                )
                final_qa_data = self._attach_stage2_synthesis_metadata(
                    final_qa_data,
                    answer_bundle,
                    "formation_analyses",
                    current_qa_for_audit["formation_analyses"],
                )
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get(
                    "suggested_answer_revision_if_needed"
                )
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = (
                        "Auditor suggested revision without specifics. Please "
                        "re-evaluate the stage-2 cross-formation answer for "
                        "clarity, accuracy, and completeness against the "
                        "provided individual formation analyses."
                    )
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(
                        f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) "
                        f"reached for formations {formation_names}. Discarding QA pair."
                    )
                    break
            elif verdict == "discard":
                print(
                    f"  Cross-formation stage-2 QA pair for formations "
                    f"{formation_names} DISCARDED by auditor at attempt "
                    f"{answer_generation_attempt_count}."
                )
                break
            else:
                print(
                    f"  Unknown audit verdict '{verdict}'. Discarding QA for "
                    f"formations {formation_names} at attempt "
                    f"{answer_generation_attempt_count}."
                )
                break

        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(
                "  Successfully generated and audited cross-formation stage-2 QA "
                f"pair ID: {final_qa_data['qa_id']} for formations {formation_names}."
            )
        else:
            print(
                "  Failed to produce an acceptable cross-formation stage-2 QA pair "
                f"for formations {formation_names} after {answer_generation_attempt_count} "
                "attempt(s)."
            )

        return final_qa_data
    
    def generate_single_cross_formation_answer(
            self, question: str, formation_names: List[str],
            main_category: str, sub_category: str,
            difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single cross-formation answer given a question and formation names"""
        print(f"Generating single cross-formation answer for formations {formation_names} on question: {question}")

        context_data = self._prepare_cross_formation_context(formation_names, main_category, sub_category)
        # print("Context Data:\n",context_data)

        # Generate and audit answer with revision loop
        formations_str_for_id = "_".join([re.sub(r'[^\w\.-]', '_', f) for f in formation_names])
        qa_id = f"cross_form_{self.category}_{self.well_name}_{formations_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"

        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0
        
        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formations {formation_names}: {current_revision_instructions[:100]}...")
            
            answer_bundle = self._generate_cross_formation_answer(
                question, formation_names, main_category, sub_category, 
                context_data, difficulty, current_revision_instructions
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formations {formation_names} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formations {formation_names}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust cross-formation comparative answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "summarized_evidence_generated_by_llm": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_names": formation_names,
                "context_data": context_data
            }

            if not self.do_audit:
                current_audit_entry = {
                "attempt": answer_generation_attempt_count,
                "error": "Audit skipped",
                "overall_verdict": "Keep",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                audit_history.append(current_audit_entry)
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                print(f"Cross-formation QA pair for formation {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                break

            
            # Audit the QA pair
            audit_result = (self.auditor.audit_cross_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )) if self.do_audit else None
            
            current_audit_entry = audit_result if audit_result else {
                "attempt": answer_generation_attempt_count,
                "error": "Audit process itself failed",
                "overall_verdict": "discard",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            if "attempt" not in current_audit_entry:
                current_audit_entry["attempt"] = answer_generation_attempt_count
            audit_history.append(current_audit_entry)
            time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
            
            verdict = current_audit_entry.get("overall_verdict", "discard")
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formations {formation_names}: {verdict}")
            
            if verdict == "keep":
                print(f"  Cross-formation QA pair for formations {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the cross-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formations {formation_names}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Cross-formation QA pair for formations {formation_names} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formations {formation_names} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited cross-formation QA pair ID: {final_qa_data['qa_id']} for formations {formation_names}.")
        else:
            print(f"  Failed to produce an acceptable cross-formation QA pair for formations {formation_names} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data

    # Inherit other methods from base class
    def generate_single_cross_formation_qa_pair(self, formation_names: List[str],
                                               main_category: str, sub_category: str,
                                               difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single cross-formation QA pair with audit-revision loop."""
        print(f"Processing cross-formation QA: {main_category}/{sub_category} for formations: {formation_names}")
        
        # Prepare context
        context_data = self._prepare_cross_formation_context(formation_names, main_category, sub_category)
        
        # Generate question
        question = self._generate_cross_formation_question(formation_names, main_category, sub_category, context_data)
        if not question:
            print("Failed to generate question")
            return None
        
        # print(question)
        
        time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
        
        # Generate and audit answer with revision loop
        formations_str_for_id = "_".join([re.sub(r'[^\w\.-]', '_', f) for f in formation_names])
        qa_id = f"cross_form_{self.category}_{self.well_name}_{formations_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"
        
        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0
        
        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formations {formation_names}: {current_revision_instructions[:100]}...")
            
            answer_bundle = self._generate_cross_formation_answer(
                question, formation_names, main_category, sub_category, 
                context_data, difficulty, current_revision_instructions
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formations {formation_names} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formations {formation_names}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust cross-formation comparative answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "summarized_evidence_generated_by_llm": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_names": formation_names,
                "context_data": context_data
            }

            if not self.do_audit:
                current_audit_entry = {
                "attempt": answer_generation_attempt_count,
                "error": "Audit skipped",
                "overall_verdict": "Keep",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                audit_history.append(current_audit_entry)
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                print(f"Cross-formation QA pair for formation {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                break

            
            # Audit the QA pair
            audit_result = (self.auditor.audit_cross_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )) if self.do_audit else None
            
            current_audit_entry = audit_result if audit_result else {
                "attempt": answer_generation_attempt_count,
                "error": "Audit process itself failed",
                "overall_verdict": "discard",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            if "attempt" not in current_audit_entry:
                current_audit_entry["attempt"] = answer_generation_attempt_count
            audit_history.append(current_audit_entry)
            time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
            
            verdict = current_audit_entry.get("overall_verdict", "discard")
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formations {formation_names}: {verdict}")
            
            if verdict == "keep":
                print(f"  Cross-formation QA pair for formations {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the cross-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formations {formation_names}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Cross-formation QA pair for formations {formation_names} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formations {formation_names} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited cross-formation QA pair ID: {final_qa_data['qa_id']} for formations {formation_names}.")
        else:
            print(f"  Failed to produce an acceptable cross-formation QA pair for formations {formation_names} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data
    
    def generate_training_data_single_cross_formation_qa_pair(self, formation_names: List[str],
                                               main_category: str, sub_category: str,
                                               difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single cross-formation QA pair with audit-revision loop."""
        print(f"Processing cross-formation QA: {main_category}/{sub_category} for formations: {formation_names}")
        
        # Prepare context
        context_data = self._prepare_cross_formation_context(formation_names, main_category, sub_category)
        
        # Generate question
        question = self._generate_cross_formation_question(formation_names, main_category, sub_category, context_data)
        if not question:
            print("Failed to generate question")
            return None
        
        # print(question)
        
        time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
        
        # Generate and audit answer with revision loop
        formations_str_for_id = "_".join([re.sub(r'[^\w\.-]', '_', f) for f in formation_names])
        qa_id = f"cross_form_{self.category}_{self.well_name}_{formations_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"
        
        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0
        
        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formations {formation_names}: {current_revision_instructions[:100]}...")
            
            answer_bundle, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys) = self._generate_training_data_cross_formation_answer_split_analysis_with_feature_selection(
                question, formation_names, main_category, sub_category, 
                context_data, difficulty, current_revision_instructions
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formations {formation_names} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formations {formation_names}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust cross-formation comparative answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "summarized_evidence_generated_by_llm": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_names": formation_names,
                "context_data": context_data,
                "formation_analyses": answer_bundle["formation_analyses"],
                "selected_keys": {
                    "statistics": statistics_keys,
                    "available_statistics_keys": available_stats_keys,
                    "analysis_summary": analysis_summary_keys,
                    "available_analysis_summary_keys": available_analysis_keys
                }
            }

            if not self.do_audit:
                current_audit_entry = {
                "attempt": answer_generation_attempt_count,
                "error": "Audit skipped",
                "overall_verdict": "Keep",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                audit_history.append(current_audit_entry)
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                print(f"Cross-formation QA pair for formation {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                break

            
            # Audit the QA pair
            # audit_result = self.auditor.audit_cross_formation_qa_pair(
            #     current_qa_for_audit, context_data, main_category, sub_category
            # )
            
            # current_audit_entry = audit_result if audit_result else {
            #     "attempt": answer_generation_attempt_count,
            #     "error": "Audit process itself failed",
            #     "overall_verdict": "discard",
            #     "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
            # }
            # if "attempt" not in current_audit_entry:
            #     current_audit_entry["attempt"] = answer_generation_attempt_count
            # audit_history.append(current_audit_entry)
            # time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
            
            verdict = current_audit_entry.get("overall_verdict", "discard")
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formations {formation_names}: {verdict}")
            
            if verdict == "keep":
                print(f"  Cross-formation QA pair for formations {formation_names} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_cross_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_names, main_category, sub_category, 
                    difficulty, audit_history
                )
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                final_qa_data["formation_analyses"] = current_qa_for_audit["formation_analyses"]
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the cross-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formations {formation_names}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Cross-formation QA pair for formations {formation_names} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formations {formation_names} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited cross-formation QA pair ID: {final_qa_data['qa_id']} for formations {formation_names}.")
        else:
            print(f"  Failed to produce an acceptable cross-formation QA pair for formations {formation_names} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data
    
    def _finalize_cross_formation_qa_pair(self, qa_id: str, question: str, 
                                        answer_bundle: Dict[str, Any], context_data: Dict[str, Any],
                                        formation_names: List[str], main_category: str, 
                                        sub_category: str, difficulty: str, 
                                        audit_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Finalize the cross-formation QA pair and save context."""
        # Save context
        context_dir = f"./context/qa_contexts_cross_formation_{self.category}"
        os.makedirs(context_dir, exist_ok=True)
        
        formations_str = "_".join([re.sub(r'[^\w\.-]', '_', f) for f in formation_names])
        ctx_file = os.path.join(context_dir, f"context_for_{qa_id}_CF_{formations_str}.json")
        # ctx_file = save_context_data(context_data, ctx_file)
        
        # Build final QA data structure
        subcategory_details = self.question_categories.get(main_category, {}).get("subcategories", {}).get(sub_category, {})
        
        final_qa = {
            "qa_id": qa_id,
            "question": question,
            "answer": answer_bundle["answer"],
            "reasoning": answer_bundle["data_support_facts"],  # Updated field name to match new format
            "minimum_data_requirements_input_to_prompt": subcategory_details.get("minimum_input", []),
            "ideal_data_requirements_input_to_prompt": subcategory_details.get("ideal_input", []),
            "additional_extra_external_information_input_to_prompt": subcategory_details.get("additional_extra_external_information", []),
            "main_category": main_category,
            "sub_category": sub_category,
            "difficulty_requested_for_generation": difficulty,
            "well_name": self.well_name,
            "formation_names_analyzed": formation_names,
            "number_of_formations": len(formation_names),
            "cross_formation_depth_span": context_data.get("cross_formation_summary", {}).get("depth_span", {}),
            "reference_context_file": ctx_file,
            "audit_history": audit_history,
            "final_audit_verdict": audit_history[-1].get("overall_verdict") if audit_history and audit_history[-1] and isinstance(audit_history[-1], dict) else "N/A",
            "generation_type": f"cross_formation_{self.category}",
            "use_plots": self.use_plots,
            "formations_with_plots": list(context_data.get("formation_plots", {}).keys()) if self.use_plots and context_data.get("formation_plots") else [],
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return final_qa
