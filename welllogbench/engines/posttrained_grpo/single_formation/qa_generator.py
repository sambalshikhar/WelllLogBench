"""
Single-Formation QA Generator

This module generates QA pairs
for individual formations within a single well.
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
import ast

from .base_generator import BaseSingleFormationQAGenerator
from .utils import encode_image_to_base64, extract_formation_and_well_from_context, save_context_data, custom_serializer, _key_exists_in_data, load_lithology_group_data, get_json_keys_structure, _clean_selected_keys, extract_relevant_data_from_context
from .unified_auditor import UnifiedSingleFormationAuditor
from .qa_prompt_generator_zone_litho import _build_single_formation_answer_generation_prompt_zone_basis,_build_single_formation_question_generation_prompt_zone_basis
from .qa_prompt_generator_litho import _build_single_formation_question_generation_prompt_lithology_basis, _build_single_formation_answer_generation_prompt_lithology_basis, _build_single_formation_feature_selection_prompt_lithology_basis, _build_single_formation_finetuned_model_answer_generation_prompt_lithology_basis


class SingleFormationQAGenerator(BaseSingleFormationQAGenerator):
    """
    Generates QA pairs that analyze system characteristics for individual formations 
    using pre-computed formation statistics and optionally formation plot images.
    """

    def __init__(self, well_name: str, prompt_stats_base_dir: str, 
                 question_categories_input: Dict = None, api_key: str = None,
                 formation_plots_dir: str = None, use_plots: bool = False, category="porosity",do_audit=True,zone_analysis=True,
                 depth_unit: str = "m"):
        """Initialize the Single-Formation QA Generator."""
        
        # Import default categories if not provided
        if question_categories_input is None:
            try:
                from single_formation_category_map import porosity_single_form_categories
                question_categories_input = porosity_single_form_categories
            except ImportError:
                raise ValueError("No question categories provided and could not import single_form_categories")
        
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
        
        self.question_categories_input = question_categories_input
        self.use_plots = use_plots
        self.category = category
        self.do_audit=do_audit
        self.zone_analysis=zone_analysis
        
        # Initialize auditor
        audit_model_name = os.environ.get("OPENAI_AUDIT_MODEL", "gpt-4o-mini")
        self.auditor = UnifiedSingleFormationAuditor(
            self.client,
            model_name=audit_model_name,
            use_plots=self.use_plots,
            analysis_type=category,
            depth_unit=self.depth_unit,
        )
        self.ANALYSIS_CONFIGS = self.auditor.ANALYSIS_CONFIGS[category]

    @staticmethod
    def _resolve_analysis_max_workers(task_count: int) -> int:
        """Resolve the bounded inner parallelism used for feature selection."""
        default_workers = 4
        try:
            configured_workers = int(
                os.environ.get("OPENAI_ANALYSIS_MAX_WORKERS", str(default_workers))
            )
        except (TypeError, ValueError):
            configured_workers = default_workers
        configured_workers = max(1, configured_workers)
        return max(1, min(task_count, configured_workers))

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

    @staticmethod
    def _strip_reasoning_tokens(content: Any) -> Any:
        """Remove reasoning tags that some models prepend before JSON output."""
        if not isinstance(content, str):
            return content

        for end_tag in ("</think>", "</think_fast>"):
            if end_tag in content:
                content = content.split(end_tag)[-1].strip()
        return content

    def _run_single_formation_feature_selection(
        self,
        question: str,
        formation_name: str,
        context_data: Dict[str, Any],
        sub_dict: Dict[str, Any],
        revision_instructions: str = None,
    ) -> Tuple[Dict[str, Any], List[str], List[str]]:
        """Select statistics and analysis-summary keys in parallel when available."""
        analysis_results = sub_dict.get("analysis_results", {})
        available_stats_keys: List[str] = []
        available_analysis_keys: List[str] = []
        feature_tasks: List[Tuple[str, Callable[[], Any]]] = []

        print(f"=" * 80)
        if "statistics" in analysis_results:
            available_stats_keys = get_json_keys_structure(
                analysis_results["statistics"],
                "statistics",
                max_depth=1,
            )
            system_message, user_prompt = (
                _build_single_formation_feature_selection_prompt_lithology_basis(
                    question,
                    "statistics",
                    available_stats_keys,
                )
            )
            feature_tasks.append(
                (
                    "statistics",
                    lambda system_message=system_message, user_prompt=user_prompt: self._call_llm_for_answer_generation(
                        self.client,
                        system_message,
                        user_prompt,
                        False,
                        formation_name,
                        context_data,
                        self.openai_model_name,
                        question,
                        self.use_plots,
                        revision_instructions,
                        self.ANALYSIS_CONFIGS,
                    ),
                )
            )

        print(f"=" * 80)
        if "analysis_summary" in analysis_results:
            available_analysis_keys = get_json_keys_structure(
                analysis_results["analysis_summary"],
                "analysis_summary",
                max_depth=3 if self.category == "lithology" else 2,
            )
            system_message, user_prompt = (
                _build_single_formation_feature_selection_prompt_lithology_basis(
                    question,
                    "analysis_summary",
                    available_analysis_keys,
                )
            )
            feature_tasks.append(
                (
                    "analysis_summary",
                    lambda system_message=system_message, user_prompt=user_prompt: self._call_llm_for_answer_generation(
                        self.client,
                        system_message,
                        user_prompt,
                        False,
                        formation_name,
                        context_data,
                        self.openai_model_name,
                        question,
                        self.use_plots,
                        revision_instructions,
                        self.ANALYSIS_CONFIGS,
                    ),
                )
            )

        feature_results = dict(
            zip(
                [task_name for task_name, _ in feature_tasks],
                self._run_ordered_parallel_tasks(
                    feature_tasks,
                    "single-formation feature selection",
                ),
            )
        )

        if "statistics" in feature_results:
            print(
                f"Selected statistics keys from LLM: {feature_results['statistics']}"
            )
        import os as _po, json as _pj, re as _pre
        if _po.environ.get("MWEXP_INLINE_SELECT") and "statistics" in feature_results:
            from . import qa_prompt_generator_litho as _QPG
            _raw = str(feature_results.get("statistics", "")).split("</think>")[-1]
            _m = _pre.search(r"GUIDELINES\s*:\s*(\[[^\]]*\])", _raw)
            _ids = []
            if _m:
                try: _ids = [str(x) for x in _pj.loads(_m.group(1))]
                except Exception: _ids = _pre.findall(r"G\d+", _m.group(1))
            _rules = _pj.load(open(_po.environ["MWEXP_JSON"])); _ids = [x for x in _ids if x in _rules][:20]
            _qn = " ".join(str(question).split())
            with _QPG.MWEXP_INLINE_LOCK: _QPG.MWEXP_INLINE_SELECTIONS[_qn] = _ids
            print(f"[MWEXP inline] guidelines parsed: {len(_ids)} {'(NO GUIDELINES line in response)' if not _m else ''} for question: {_qn[:70]}")
            _log = _po.environ.get("MWEXP_INLINE_SELECT_LOG")
            if _log:
                with open(_log, "a") as _f: _f.write(_pj.dumps({"question": _qn, "selected": _ids, "had_line": bool(_m)}) + "\n")
            if _po.environ.get("MWEXP_SELECT_ONLY"):
                raise RuntimeError(f"MWEXP_SELECT_ONLY: selection logged ({len(_ids)} ids): {_qn[:60]}")
        if "analysis_summary" in feature_results:
            print(
                "Selected analysis_summary keys from LLM: "
                f"{feature_results['analysis_summary']}"
            )

        return feature_results, available_stats_keys, available_analysis_keys

    def _batch_prepare_single_formation_question_prompts(self, formation_names: List[str],
                                                         main_categories: List[str], sub_categories: List[str],
                                                         context_data_list: List[Dict[str, Any]],
                                                         batch_size: int = 8,
                                                         use_lithology: bool = True
                                                         ) -> List[Dict[str, Any]]:
        """Batch prepare prompts for multiple formations and categories."""
        assert len(formation_names) == len(main_categories) == len(sub_categories) == len(context_data_list), "Input lists must be of the same length"

        prompt_tuples = []
        for formation_name, main_category, sub_category, context_data in zip(
            formation_names, main_categories, sub_categories, context_data_list
        ):
            try:
                if self.zone_analysis:
                    system_message, user_prompt, formation_with_plots = _build_single_formation_question_generation_prompt_zone_basis(
                        self.well_name, formation_name, self.question_categories_input, main_category, sub_category, 
                        context_data, self.ANALYSIS_CONFIGS, self.use_plots
                    )
                else:
                    system_message, user_prompt, formation_with_plots =_build_single_formation_question_generation_prompt_lithology_basis(
                        self.well_name, formation_name, self.question_categories_input, main_category, sub_category, 
                        context_data, self.ANALYSIS_CONFIGS, self.use_plots, use_lithology
                    )
                
                # Generate display strings for error handling
                display_main_category_name = main_category.replace("_", " ").title()
                display_sub_category_name = sub_category.replace("_", " ").title()
                display_category_for_qgen = f"{display_main_category_name} (Focus: {display_sub_category_name})"
                
                prompt_tuples.append({
                    "system_message": system_message,
                    "user_prompt": user_prompt,
                    "formation_with_plots": formation_with_plots,
                    "formation_name": formation_name,
                    "context_data": context_data,
                    "display_category_for_qgen": display_category_for_qgen,
                    "analysis_configs": self.ANALYSIS_CONFIGS,
                    "main_category": main_category,
                    "sub_category": sub_category
                })
            except Exception as e:
                print(f"Batch prompt generation error for formation {formation_name}, category {main_category}/{sub_category}: {e}")
                traceback.print_exc()
        
        return prompt_tuples

    def _batch_generate_single_formation_questions(
            self, formation_names: List[str],
            main_categories: List[str], sub_categories: List[str],
            context_data_list: List[Dict[str, Any]], batch_size: int = 8, 
            use_lithology: bool = True
    ):
        question_prompt_batches = self._batch_prepare_single_formation_question_prompts(
            formation_names, main_categories, sub_categories, context_data_list, batch_size, use_lithology
        )

        question_batches = self._batch_call_llm_for_question_generation(
            question_prompt_batches
        )

        return question_batches

    def _generate_single_formation_question(self, formation_name: str, 
                                          main_category: str, sub_category: str,
                                          context_data: Dict[str, Any], difficulty: str = "hard", generate_question_only: bool = False) -> Union[str, None]:
        """Generate a single-formation question based on the context and category using full context data."""
        try:
            # Build the prompt components
            if self.zone_analysis:
                system_message, user_prompt, formation_with_plots = _build_single_formation_question_generation_prompt_zone_basis(
                    self.well_name, formation_name, self.question_categories_input, main_category, sub_category, 
                    context_data, self.ANALYSIS_CONFIGS, self.use_plots
                )
            else:
                system_message, user_prompt, formation_with_plots =_build_single_formation_question_generation_prompt_lithology_basis(
                    self.well_name, formation_name, self.question_categories_input, main_category, sub_category, 
                    context_data, self.ANALYSIS_CONFIGS, self.use_plots, difficulty, generate_question_only=generate_question_only
                )

                
            # Generate display strings for error handling
            display_main_category_name = main_category.replace("_", " ").title()
            display_sub_category_name = sub_category.replace("_", " ").title()
            display_category_for_qgen = f"{display_main_category_name} (Focus: {display_sub_category_name})"
            
            # Call LLM to generate the question
            return self._call_llm_for_question_generation(
                system_message, user_prompt, formation_with_plots, formation_name,
                context_data, display_category_for_qgen, self.ANALYSIS_CONFIGS
            )
            
        except ValueError as e:
            print(f"Prompt generation error: {e}")
            return None
        except Exception as e:
            print(f"Question generation error: {e}")
            traceback.print_exc()
        return None
    
    def _batch_prepare_single_formation_feature_selection_prompts(
            self, questions: List[str], formation_names: List[str],
            main_categories: List[str], sub_categories: List[str],
            context_data_list: List[Dict[str, Any]], difficulty: str = "hard",
            revision_instructions: str = None, select_features: bool = False, 
            batch_size: int = 8
        ) -> List[Dict[str, Any]]:
        """Batch prepare answer prompts for multiple formations and categories."""
        assert len(questions) == len(formation_names) == len(main_categories) == len(sub_categories) == len(context_data_list), "Input lists must be of the same length"

        prompt_tuples = []
        for question, formation_name, main_category, sub_category, context_data, in zip(questions, formation_names, main_categories, sub_categories, context_data_list):
            try:
                if not select_features:
                    if self.zone_analysis:
                        system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_zone_basis(
                            question, formation_name, self.question_categories, main_category, sub_category,
                            context_data, difficulty, revision_instructions, self.use_plots, 
                            self.ANALYSIS_CONFIGS
                        )
                    else:
                        system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_lithology_basis(
                            question, formation_name, self.question_categories, main_category, sub_category,
                            context_data, difficulty, revision_instructions, self.use_plots, 
                            self.ANALYSIS_CONFIGS,
                            max_model_len=self.max_model_len,
                            reserved_generation_tokens=self.reserved_generation_tokens,
                            lithology_files_path=self.prompt_stats_base_dir,
                            model_name=self.prompt_tokenizer_model_name
                        )
                    prompt_tuples.append({
                        "system_message": system_message,
                        "user_prompt": user_prompt,
                        "formation_with_plots": formation_with_plots,
                        "formation_name": formation_name,
                        "context_data": context_data,
                        "question": question,
                        "revision_instructions": revision_instructions,
                    })
                else:
                    if self.zone_analysis:
                        # system_message, user_prompt, formation_with_plots = _build_single_formation_feature_selection_prompt_zone_basis(
                        #     question, formation_name, self.question_categories, main_category, sub_category,
                        #     context_data, difficulty, revision_instructions, self.use_plots, 
                        #     self.ANALYSIS_CONFIGS
                        # )
                        pass
                    else:
                        # Extract well name from context data
                        extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
                        if extracted_formation_name:
                            formation_name = extracted_formation_name
                        # Load feature data
                        lithology_data = load_lithology_group_data(formation_name, main_category, well_name, self.prompt_stats_base_dir)

                        sub_dict = {}
                        if lithology_data:    
                            # Pick the first top-level key
                            first_top_key = next(iter(lithology_data))
                            print(first_top_key)
                            
                            sub_dict = lithology_data[first_top_key]
                        
                        # exit()
                        # Base keys available for lithology-based feature selection
                        base_keys = []
                        basic_info_keys = [
                            'formation_info',
                            'analysis_results.well_name',
                            'analysis_results.formation_name',
                        ]        
                        for key in basic_info_keys:
                            if _key_exists_in_data(sub_dict, key):
                                base_keys.append(key)
                        
                        selection_dict = {
                            'base_keys': base_keys
                        }
                        # Get statistics keys
                        available_keys = []
                        print(f"="*80)
                        if 'statistics' in sub_dict['analysis_results']:
                            available_keys = get_json_keys_structure(sub_dict['analysis_results']['statistics'], 'statistics')
                            stats_system_message, stats_user_prompt = _build_single_formation_feature_selection_prompt_lithology_basis(
                                question, 'statistics', available_keys
                            )
                            selection_dict['statistics'] = {
                                "system_message": stats_system_message,
                                "user_prompt": stats_user_prompt,
                                "available_keys": available_keys
                            }
                        
                        if 'analysis_summary' in sub_dict['analysis_results']:
                            available_keys = get_json_keys_structure(sub_dict['analysis_results']['analysis_summary'], 'analysis_summary')
                            analysis_system_message, analysis_user_prompt = _build_single_formation_feature_selection_prompt_lithology_basis(
                                question, 'analysis_summary', available_keys
                            )
                            selection_dict['analysis_summary'] = {
                                "system_message": analysis_system_message,
                                "user_prompt": analysis_user_prompt,
                                "available_keys": available_keys
                            }
                        
                        prompt_tuples.append({
                            "feature_selection": selection_dict,
                            "formation_name": formation_name,
                            "context_data": context_data,
                            "question": question,
                            "revision_instructions": revision_instructions,
                            "formation_with_plots": formation_with_plots,
                            "lithology_data": lithology_data
                        })
            except Exception as e:
                print(f"Batch prompt generation error for formation {formation_name}, category {main_category}/{sub_category}: {e}")
                traceback.print_exc()

        return prompt_tuples
    
    def _generate_single_formation_feature_selection_prompts(
            self, question: str, formation_name: str,
            main_category: str, sub_category: str,
    ):
        context_data = self._prepare_single_formation_context(formation_name, main_category, sub_category)
        extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
        if extracted_formation_name:
            formation_name = extracted_formation_name
        # Load feature data
        lithology_data = load_lithology_group_data(formation_name, main_category, well_name, self.prompt_stats_base_dir)

        feature_selection_prompts = {}

        sub_dict = {}
        if lithology_data:    
            # Pick the first top-level key
            first_top_key = next(iter(lithology_data))
            # print(first_top_key)
            
            sub_dict = lithology_data[first_top_key]

        # Get statistics keys
        statistics_keys = ""
        available_stats_keys = []
        print(f"="*80)
        if 'statistics' in sub_dict['analysis_results']:
            available_stats_keys = get_json_keys_structure(sub_dict['analysis_results']['statistics'], 'statistics', max_depth=1)
            system_message, user_prompt = _build_single_formation_feature_selection_prompt_lithology_basis(
                question, 'statistics', available_stats_keys
            )
            feature_selection_prompts['statistics'] = (system_message, user_prompt)
        # Get analysis summary keys
        analysis_summary_keys = ""
        available_analysis_keys = []
        print(f"="*80)
        if 'analysis_summary' in sub_dict['analysis_results']:
            available_analysis_keys = get_json_keys_structure(sub_dict['analysis_results']['analysis_summary'], 'analysis_summary', max_depth=3 if self.category=="lithology" else 2)
            system_message, user_prompt = _build_single_formation_feature_selection_prompt_lithology_basis(
                question, 'analysis_summary', available_analysis_keys
            )
            feature_selection_prompts['analysis_summary'] = (system_message, user_prompt)

        feature_selection_prompts["question"] = question
        feature_selection_prompts["well_name"] = well_name
        feature_selection_prompts["formation_name"] = formation_name
        feature_selection_prompts["main_category"] = main_category
        feature_selection_prompts["sub_category"] = sub_category
        feature_selection_prompts["category"] = self.category
        feature_selection_prompts["available_statistics_keys"] = available_stats_keys
        feature_selection_prompts["available_analysis_summary_keys"] = available_analysis_keys

        return feature_selection_prompts
    
    def _generate_single_formation_feature_selection_keys(
            self, question: str, formation_name: str,
            main_category: str, sub_category: str,
    ):
        context_data = self._prepare_single_formation_context(formation_name, main_category, sub_category)
        extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
        if extracted_formation_name:
            formation_name = extracted_formation_name
        # Load feature data
        lithology_data = load_lithology_group_data(formation_name, main_category, well_name, self.prompt_stats_base_dir)

        sub_dict = {}
        if lithology_data:    
            # Pick the first top-level key
            first_top_key = next(iter(lithology_data))
            # print(first_top_key)
            
            sub_dict = lithology_data[first_top_key]
        

        feature_results, available_stats_keys, available_analysis_keys = (
            self._run_single_formation_feature_selection(
                question,
                formation_name,
                context_data,
                sub_dict,
            )
        )

        selected_keys = {}
        if available_stats_keys:
            selected_keys["available_statistics_keys"] = available_stats_keys
        if available_analysis_keys:
            selected_keys["available_analysis_summary_keys"] = available_analysis_keys

        for section, content in feature_results.items():
            content = self._strip_reasoning_tokens(content)
            if self.openai_model_name.startswith("gemini"):
                _FENCED_JSON = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)

                def llm_fenced_json_to_list(text: str) -> List[str]:
                    m = _FENCED_JSON.match(text)
                    json_text = m.group(1) if m else text  # if no fences, assume raw JSON
                    data = json.loads(json_text)
                    if not isinstance(data, list):
                        raise TypeError(f"Expected a JSON list, got {type(data).__name__}")
                    return data
                
                selected_keys[section] = llm_fenced_json_to_list(content)
            else:
                selected_keys[section] = ast.literal_eval(content)
            print(f"Selected {section} keys from LLM: {selected_keys[section]}")
        
        formation_str_for_id = re.sub(r'[^\w\.-]', '_', formation_name)
        qa_id = f"single_form_{self.category}_{self.well_name}_{formation_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"

        final_question_data = self._finalize_single_formation_question(
            qa_id,
            question,
            context_data,
            formation_name,
            main_category,
            sub_category
        )

        final_question_data['selected_keys'] = selected_keys
        
        return final_question_data
    
    def _generate_single_formation_finetuned_model_answer(self, question: str, formation_name: str,
                                        main_category: str, sub_category: str,
                                        context_data: Dict[str, Any],
                                        difficulty: str = "hard",
                                        revision_instructions: str = None,
                                        select_features: bool = False):
        """Generate answer for single-formation question using detailed template structure."""
        try:
            # Build the prompt components
            if not select_features:
                if self.zone_analysis:
                    system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_zone_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS
                    )
                else:
                    system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_lithology_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS,
                        max_model_len=self.max_model_len,
                        reserved_generation_tokens=self.reserved_generation_tokens,
                        lithology_files_path=self.prompt_stats_base_dir,
                        model_name=self.prompt_tokenizer_model_name
                    )
                    
                # Call LLM to generate the answer
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, formation_with_plots, 
                    formation_name, context_data, self.openai_model_name, question, 
                    self.use_plots, revision_instructions, self.ANALYSIS_CONFIGS
                )
                if not content:
                    return None
    
                # Parse the response
                return self._parse_answer_response(content, formation_name), (None, None), (None, None)
            # Add code here for feature selection/truncation call here
            else:
                if self.zone_analysis:
                    # system_message, user_prompt, formation_with_plots = _build_single_formation_feature_selection_prompt_zone_basis(
                    #     question, formation_name, self.question_categories, main_category, sub_category,
                    #     context_data, difficulty, revision_instructions, self.use_plots, 
                    #     self.ANALYSIS_CONFIGS
                    # )
                    pass
                else:
                    # Extract well name from context data
                    extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
                    if extracted_formation_name:
                        formation_name = extracted_formation_name
                    # Load feature data
                    lithology_data = load_lithology_group_data(formation_name, main_category, well_name, self.prompt_stats_base_dir)

                    sub_dict = {}
                    if lithology_data:    
                        # Pick the first top-level key
                        first_top_key = next(iter(lithology_data))
                        # print(first_top_key)
                        
                        sub_dict = lithology_data[first_top_key]
                    
                    # exit()
                    # Base keys available for lithology-based feature selection
                    base_keys = []
                    basic_info_keys = [
                        'formation_info',
                        'analysis_results.well_name',
                        'analysis_results.formation_name',
                    ]        
                    for key in basic_info_keys:
                        if _key_exists_in_data(sub_dict, key):
                            base_keys.append(key)
                    feature_results, available_stats_keys, available_analysis_keys = (
                        self._run_single_formation_feature_selection(
                            question,
                            formation_name,
                            context_data,
                            sub_dict,
                            revision_instructions,
                        )
                    )
                    statistics_keys = self._strip_reasoning_tokens(
                        feature_results.get("statistics", "")
                    )
                    analysis_summary_keys = self._strip_reasoning_tokens(
                        feature_results.get("analysis_summary", "")
                    )
                    
                    # print("Key scores:")
                    # print(statistics_keys)
                    # print(analysis_summary_keys)

                    # # LLM SCORING CODE
                    # statistics_keys = json.loads(statistics_keys.strip().strip("```json"))
                    # analysis_summary_keys = json.loads(analysis_summary_keys.strip().strip("```json"))

                    # selection_threshold = 4
                    # selected_keys = []
                    # for key, value in statistics_keys.items():
                    #     # Threshold for filtering
                    #     if value>=selection_threshold:
                    #         selected_keys.append(key)
                    
                    # statistics_keys = selected_keys.copy()

                    # selected_keys = []
                    # for key, value in analysis_summary_keys.items():
                    #     # Threshold for filtering
                    #     if value>=selection_threshold:
                    #         selected_keys.append(key)
                    
                    # analysis_summary_keys = selected_keys.copy()

                    # print(statistics_keys, analysis_summary_keys)
                    # exit()
                    
                    # Clean selected keys response from LLM
                    statistics_keys = _clean_selected_keys(question, 'statistics', statistics_keys, available_stats_keys)
                    print(f"Statistics Keys: {statistics_keys}")

                    analysis_summary_keys = _clean_selected_keys(question, 'analysis_summary', analysis_summary_keys, available_analysis_keys)

                    print(f"Analysis Summary Keys: {analysis_summary_keys}")
                
                    print(f"="*80)
                    # Extract relevant lithology group features based on selected keys
                    lithology_group_features = extract_relevant_data_from_context(
                        lithology_data, base_keys, statistics_keys, analysis_summary_keys
                    )

                    # Generate system prompt and user prompt for reduced feature set answer generation
                    system_message, user_prompt, formation_with_plots = _build_single_formation_finetuned_model_answer_generation_prompt_lithology_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS, selected_lithology_features=lithology_group_features,
                        max_model_len=self.max_model_len,
                        reserved_generation_tokens=self.reserved_generation_tokens,
                        lithology_files_path=self.prompt_stats_base_dir,
                        model_name=self.prompt_tokenizer_model_name
                    )
                
                # Call LLM to select features
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, lithology_group_features, 
                    formation_name, context_data, self.openai_model_name, question, 
                    self.use_plots, revision_instructions, self.ANALYSIS_CONFIGS
                )
                if not content:
                    return None
                
                print("="*80)
                # print(content)

                # print("="*80)
                # print("stats_keys:", statistics_keys)
                # print("analysis_summary_keys:", analysis_summary_keys)
                # Parse the response
                # return self._parse_answer_response(content, formation_name), (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys)
                if "</think>" in content:
                    content = content.split("</think>")[-1].strip()
                if "</think_fast>" in content:
                    content = content.split("</think_fast>")[-1].strip()
                return {"answer": content,"data_support_facts": content}, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys)
        except ValueError as e:
            print(f"  Ans-Gen Error: {e}")
            return None
        except Exception as e:
            print(f"  Ans-Gen Error for formation {formation_name}: {e}")
            traceback.print_exc()
            return None

    def _generate_single_formation_answer(self, question: str, formation_name: str,
                                        main_category: str, sub_category: str,
                                        context_data: Dict[str, Any],
                                        difficulty: str = "hard",
                                        revision_instructions: str = None,
                                        select_features: bool = False):
        """Generate answer for single-formation question using detailed template structure."""
        try:
            # Build the prompt components
            if not select_features:
                if self.zone_analysis:
                    system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_zone_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS
                    )
                else:
                    system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_lithology_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS,
                        max_model_len=self.max_model_len,
                        reserved_generation_tokens=self.reserved_generation_tokens,
                        lithology_files_path=self.prompt_stats_base_dir,
                        model_name=self.prompt_tokenizer_model_name
                    )
                    
                # Call LLM to generate the answer
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, formation_with_plots, 
                    formation_name, context_data, self.openai_model_name, question, 
                    self.use_plots, revision_instructions, self.ANALYSIS_CONFIGS
                )
                if not content:
                    return None
    
                # Parse the response
                return self._parse_answer_response(content, formation_name), (None, None), (None, None)
            # Add code here for feature selection/truncation call here
            else:
                if self.zone_analysis:
                    # system_message, user_prompt, formation_with_plots = _build_single_formation_feature_selection_prompt_zone_basis(
                    #     question, formation_name, self.question_categories, main_category, sub_category,
                    #     context_data, difficulty, revision_instructions, self.use_plots, 
                    #     self.ANALYSIS_CONFIGS
                    # )
                    pass
                else:
                    # Extract well name from context data
                    extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
                    if extracted_formation_name:
                        formation_name = extracted_formation_name
                    # Load feature data
                    lithology_data = load_lithology_group_data(formation_name, main_category, well_name, self.prompt_stats_base_dir)

                    sub_dict = {}
                    if lithology_data:    
                        # Pick the first top-level key
                        first_top_key = next(iter(lithology_data))
                        # print(first_top_key)
                        
                        sub_dict = lithology_data[first_top_key]
                    
                    # exit()
                    # Base keys available for lithology-based feature selection
                    base_keys = []
                    basic_info_keys = [
                        'formation_info',
                        'analysis_results.well_name',
                        'analysis_results.formation_name',
                    ]        
                    for key in basic_info_keys:
                        if _key_exists_in_data(sub_dict, key):
                            base_keys.append(key)
                    feature_results, available_stats_keys, available_analysis_keys = (
                        self._run_single_formation_feature_selection(
                            question,
                            formation_name,
                            context_data,
                            sub_dict,
                            revision_instructions,
                        )
                    )
                    statistics_keys = self._strip_reasoning_tokens(
                        feature_results.get("statistics", "")
                    )
                    analysis_summary_keys = self._strip_reasoning_tokens(
                        feature_results.get("analysis_summary", "")
                    )
                    # print("Key scores:")
                    # print(statistics_keys)
                    # print(analysis_summary_keys)

                    # # LLM SCORING CODE
                    # statistics_keys = json.loads(statistics_keys.strip().strip("```json"))
                    # analysis_summary_keys = json.loads(analysis_summary_keys.strip().strip("```json"))

                    # selection_threshold = 4
                    # selected_keys = []
                    # for key, value in statistics_keys.items():
                    #     # Threshold for filtering
                    #     if value>=selection_threshold:
                    #         selected_keys.append(key)
                    
                    # statistics_keys = selected_keys.copy()

                    # selected_keys = []
                    # for key, value in analysis_summary_keys.items():
                    #     # Threshold for filtering
                    #     if value>=selection_threshold:
                    #         selected_keys.append(key)
                    
                    # analysis_summary_keys = selected_keys.copy()

                    # print(statistics_keys, analysis_summary_keys)
                    # exit()
                    
                    # Clean selected keys response from LLM
                    statistics_keys = _clean_selected_keys(question, 'statistics', statistics_keys, available_stats_keys)
                    print(f"Statistics Keys: {statistics_keys}")

                    analysis_summary_keys = _clean_selected_keys(question, 'analysis_summary', analysis_summary_keys, available_analysis_keys)

                    print(f"Analysis Summary Keys: {analysis_summary_keys}")
                
                    print(f"="*80)
                    # Extract relevant lithology group features based on selected keys
                    lithology_group_features = extract_relevant_data_from_context(
                        lithology_data, base_keys, statistics_keys, analysis_summary_keys
                    )

                    # Generate system prompt and user prompt for reduced feature set answer generation
                    system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_lithology_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS, selected_lithology_features=lithology_group_features,
                        max_model_len=self.max_model_len,
                        reserved_generation_tokens=self.reserved_generation_tokens,
                        lithology_files_path=self.prompt_stats_base_dir,
                        model_name=self.prompt_tokenizer_model_name
                    )
                
                # if len(encoding.encode(user_prompt)) >=61000:
                #     return None
                
                # Call LLM to select features
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, lithology_group_features, 
                    formation_name, context_data, self.openai_model_name, question, 
                    self.use_plots, revision_instructions, self.ANALYSIS_CONFIGS
                )
                if not content:
                    return None
                
                print("="*80)
                # print(content)

                # print("="*80)
                # print("stats_keys:", statistics_keys)
                # print("analysis_summary_keys:", analysis_summary_keys)
                # Parse the response
                return self._parse_answer_response(content, formation_name), (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys)

        except ValueError as e:
            print(f"  Ans-Gen Error: {e}")
            return None
        except Exception as e:
            print(f"  Ans-Gen Error for formation {formation_name}: {e}")
            traceback.print_exc()
            return None
    
    def _generate_single_formation_answer_reasoning(self, question: str, formation_name: str,
                                        main_category: str, sub_category: str,
                                        context_data: Dict[str, Any],
                                        difficulty: str = "hard",
                                        revision_instructions: str = None,
                                        select_features: bool = False):
        """Generate answer for single-formation question using detailed template structure."""
        try:
            # Build the prompt components
            if not select_features:
                if self.zone_analysis:
                    system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_zone_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS
                    )
                else:
                    system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_lithology_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS,
                        max_model_len=self.max_model_len,
                        reserved_generation_tokens=self.reserved_generation_tokens,
                        lithology_files_path=self.prompt_stats_base_dir,
                        model_name=self.prompt_tokenizer_model_name
                    )
                    
                # Call LLM to generate the answer
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, formation_with_plots, 
                    formation_name, context_data, self.openai_model_name, question, 
                    self.use_plots, revision_instructions, self.ANALYSIS_CONFIGS
                )
                if not content:
                    return None
    
                # Parse the response
                return self._parse_answer_response(content, formation_name), (None, None), (None, None)
            # Add code here for feature selection/truncation call here
            else:
                if self.zone_analysis:
                    # system_message, user_prompt, formation_with_plots = _build_single_formation_feature_selection_prompt_zone_basis(
                    #     question, formation_name, self.question_categories, main_category, sub_category,
                    #     context_data, difficulty, revision_instructions, self.use_plots, 
                    #     self.ANALYSIS_CONFIGS
                    # )
                    pass
                else:
                    # Extract well name from context data
                    extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
                    if extracted_formation_name:
                        formation_name = extracted_formation_name
                    # Load feature data
                    lithology_data = load_lithology_group_data(formation_name, main_category, well_name, self.prompt_stats_base_dir)

                    sub_dict = {}
                    if lithology_data:    
                        # Pick the first top-level key
                        first_top_key = next(iter(lithology_data))
                        # print(first_top_key)
                        
                        sub_dict = lithology_data[first_top_key]
                    
                    # exit()
                    # Base keys available for lithology-based feature selection
                    base_keys = []
                    basic_info_keys = [
                        'formation_info',
                        'analysis_results.well_name',
                        'analysis_results.formation_name',
                    ]        
                    for key in basic_info_keys:
                        if _key_exists_in_data(sub_dict, key):
                            base_keys.append(key)
                    feature_results, available_stats_keys, available_analysis_keys = (
                        self._run_single_formation_feature_selection(
                            question,
                            formation_name,
                            context_data,
                            sub_dict,
                            revision_instructions,
                        )
                    )
                    statistics_keys = self._strip_reasoning_tokens(
                        feature_results.get("statistics", "")
                    )
                    analysis_summary_keys = self._strip_reasoning_tokens(
                        feature_results.get("analysis_summary", "")
                    )
                    # print("Key scores:")
                    # print(statistics_keys)
                    # print(analysis_summary_keys)

                    # # LLM SCORING CODE
                    # statistics_keys = json.loads(statistics_keys.strip().strip("```json"))
                    # analysis_summary_keys = json.loads(analysis_summary_keys.strip().strip("```json"))

                    # selection_threshold = 4
                    # selected_keys = []
                    # for key, value in statistics_keys.items():
                    #     # Threshold for filtering
                    #     if value>=selection_threshold:
                    #         selected_keys.append(key)
                    
                    # statistics_keys = selected_keys.copy()

                    # selected_keys = []
                    # for key, value in analysis_summary_keys.items():
                    #     # Threshold for filtering
                    #     if value>=selection_threshold:
                    #         selected_keys.append(key)
                    
                    # analysis_summary_keys = selected_keys.copy()

                    # print(statistics_keys, analysis_summary_keys)
                    # exit()
                    
                    # Clean selected keys response from LLM
                    statistics_keys = _clean_selected_keys(question, 'statistics', statistics_keys, available_stats_keys)
                    print(f"Statistics Keys: {statistics_keys}")

                    analysis_summary_keys = _clean_selected_keys(question, 'analysis_summary', analysis_summary_keys, available_analysis_keys)

                    print(f"Analysis Summary Keys: {analysis_summary_keys}")
                
                    print(f"="*80)
                    # Extract relevant lithology group features based on selected keys
                    lithology_group_features = extract_relevant_data_from_context(
                        lithology_data, base_keys, statistics_keys, analysis_summary_keys
                    )

                    # Generate system prompt and user prompt for reduced feature set answer generation
                    system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_lithology_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS, selected_lithology_features=lithology_group_features,
                        max_model_len=self.max_model_len,
                        reserved_generation_tokens=self.reserved_generation_tokens,
                        lithology_files_path=self.prompt_stats_base_dir,
                        model_name=self.prompt_tokenizer_model_name
                    )
                
                # if len(encoding.encode(user_prompt)) >=61000:
                #     return None
                
                # Call LLM to select features
                content, reasoning = self._call_llm_for_answer_reasoning_generation(
                    self.client, system_message, user_prompt, lithology_group_features, 
                    formation_name, context_data, self.openai_model_name, question, 
                    self.use_plots, revision_instructions, self.ANALYSIS_CONFIGS
                )
                if not content:
                    return None
                
                print("="*80)
                # print(content)

                # print("="*80)
                # print("stats_keys:", statistics_keys)
                # print("analysis_summary_keys:", analysis_summary_keys)
                # Parse the response

                parsed_answer = self._parse_answer_response(content, formation_name)
                parsed_answer['thinking'] = reasoning

                print(parsed_answer.keys())
                return parsed_answer, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys)

        except ValueError as e:
            print(f"  Ans-Gen Error: {e}")
            return None
        except Exception as e:
            print(f"  Ans-Gen Error for formation {formation_name}: {e}")
            traceback.print_exc()
            return None
        
    def _generate_single_formation_answer_given_feature_selection(self, question: str, formation_name: str,
                                        main_category: str, sub_category: str,
                                        difficulty: str = "hard",
                                        revision_instructions: str = None,
                                        select_features: bool = False,
                                        statistics_keys: List[str] = None,
                                        analysis_summary_keys: List[str] = None,
                                        available_stats_keys: List[str] = None,
                                        available_analysis_keys: List[str] = None):
        """Generate answer for single-formation question using detailed template structure."""
        try:
            # Build the prompt components
            if not select_features:
                if self.zone_analysis:
                    system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_zone_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS
                    )
                else:
                    system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_lithology_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS,
                        max_model_len=self.max_model_len,
                        reserved_generation_tokens=self.reserved_generation_tokens,
                        lithology_files_path=self.prompt_stats_base_dir,
                        model_name=self.prompt_tokenizer_model_name
                    )
                    
                # Call LLM to generate the answer
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, formation_with_plots, 
                    formation_name, context_data, self.openai_model_name, question, 
                    self.use_plots, revision_instructions, self.ANALYSIS_CONFIGS
                )
                if not content:
                    return None
    
                # Parse the response
                return self._parse_answer_response(content, formation_name), (None, None), (None, None)
            # Add code here for feature selection/truncation call here
            else:
                formation_str_for_id = re.sub(r'[^\w\.-]', '_', formation_name)
                qa_id = f"single_form_{self.category}_{self.well_name}_{formation_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"
                audit_history = []
                if self.zone_analysis:
                    # system_message, user_prompt, formation_with_plots = _build_single_formation_feature_selection_prompt_zone_basis(
                    #     question, formation_name, self.question_categories, main_category, sub_category,
                    #     context_data, difficulty, revision_instructions, self.use_plots, 
                    #     self.ANALYSIS_CONFIGS
                    # )
                    pass
                else:
                    # Extract well name from context data
                    context_data = self._prepare_single_formation_context(formation_name, main_category, sub_category)
                    extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
                    if extracted_formation_name:
                        formation_name = extracted_formation_name
                    # Load feature data
                    lithology_data = load_lithology_group_data(formation_name, main_category, well_name, self.prompt_stats_base_dir)

                    sub_dict = {}
                    if lithology_data:    
                        # Pick the first top-level key
                        first_top_key = next(iter(lithology_data))
                        # print(first_top_key)
                        
                        sub_dict = lithology_data[first_top_key]
                    
                    # Base keys available for lithology-based feature selection
                    base_keys = []
                    basic_info_keys = [
                        'formation_info',
                        'analysis_results.well_name',
                        'analysis_results.formation_name',
                    ]        
                    for key in basic_info_keys:
                        if _key_exists_in_data(sub_dict, key):
                            base_keys.append(key)
                    
                    # Clean selected keys response from LLM
                    # statistics_keys = _clean_selected_keys(question, 'statistics', str(statistics_keys), str(available_stats_keys))
                    print(f"Statistics Keys: {statistics_keys}")

                    # analysis_summary_keys = _clean_selected_keys(question, 'analysis_summary', str(analysis_summary_keys), str(available_analysis_keys))

                    print(f"Analysis Summary Keys: {analysis_summary_keys}")
                
                    print(f"="*80)
                    # Extract relevant lithology group features based on selected keys
                    lithology_group_features = extract_relevant_data_from_context(
                        lithology_data, base_keys, statistics_keys, analysis_summary_keys
                    )

                    # Generate system prompt and user prompt for reduced feature set answer generation
                    system_message, user_prompt, formation_with_plots = _build_single_formation_finetuned_model_answer_generation_prompt_lithology_basis(
                        question, formation_name, self.question_categories, main_category, sub_category,
                        context_data, difficulty, revision_instructions, self.use_plots, 
                        self.ANALYSIS_CONFIGS, selected_lithology_features=lithology_group_features,
                        max_model_len=self.max_model_len,
                        reserved_generation_tokens=self.reserved_generation_tokens,
                        lithology_files_path=self.prompt_stats_base_dir,
                        model_name=self.prompt_tokenizer_model_name
                    )

                    # system_message, user_prompt, formation_with_plots = _build_single_formation_answer_generation_prompt_lithology_basis(
                    #     question, formation_name, self.question_categories, main_category, sub_category,
                    #     context_data, difficulty, revision_instructions, self.use_plots, 
                    #     self.ANALYSIS_CONFIGS, selected_lithology_features=lithology_group_features
                    # )

                
                # if len(encoding.encode(user_prompt)) >=61000:
                #     return None

                system_message=""
                
                # Call LLM to select features
                content = self._call_llm_for_answer_generation(
                    self.client, system_message, user_prompt, lithology_group_features, 
                    formation_name, context_data, self.openai_model_name, question, 
                    self.use_plots, revision_instructions, self.ANALYSIS_CONFIGS
                )
                if not content:
                    return None
                
                print("="*80)
                # Parse the response
                try:
                    final_qa_data = self._finalize_single_formation_feature_selection_qa_pair(
                        qa_id, question, self._parse_answer_response(content, formation_name), context_data, 
                        formation_name, main_category, sub_category, 
                        audit_history
                    )
                except:
                    final_qa_data = {"answer": content,"data_support_facts": content}
                
                final_qa_data["selected_keys"] = {
                    "statistics": statistics_keys,
                    "available_statistics_keys": available_stats_keys,
                    "analysis_summary": analysis_summary_keys,
                    "available_analysis_summary_keys": available_analysis_keys
                }
                return final_qa_data

        except ValueError as e:
            print(f"  Ans-Gen Error: {e}")
            return None
        except Exception as e:
            print(f"  Ans-Gen Error for formation {formation_name}: {e}")
            traceback.print_exc()
            return None

    def _parse_answer_response(self, content: str, formation_name: str) -> Union[Dict[str, str], None]:
        """Parse the answer response and extract components, handling markdown formatted responses."""
        
        # Clean up content - remove markdown code blocks if present
        cleaned_content = content.strip()

        # Remove <think> block if present
        if cleaned_content.startswith('<think_fast>') or '<think_fast>' in cleaned_content:
            think_start = cleaned_content.find('<think_fast>')
            think_end = cleaned_content.find('</think_fast>')
            if think_end != -1:
                cleaned_content = (cleaned_content[:think_start] + cleaned_content[think_end + len('</think_fast>'):]).strip()
        
        if cleaned_content.startswith('<think>') or '<think>' in cleaned_content:
            think_start = cleaned_content.find('<think>')
            think_end = cleaned_content.find('</think>')
            if think_end != -1:
                cleaned_content = (cleaned_content[:think_start] + cleaned_content[think_end + len('</think>'):]).strip()
        
        # # Get block between <answer> tags if present
        # if '<answer>' in cleaned_content and '</answer>' in cleaned_content:
        #     answer_start = cleaned_content.find('<answer>') + len('<answer>')
        #     answer_end = cleaned_content.find('</answer>')
        #     cleaned_content = cleaned_content[answer_start:answer_end].strip()
        
        # Remove markdown code block markers if present
        if cleaned_content.startswith('```markdown'):
            # Find the end of the markdown block
            end_marker = cleaned_content.find('```', 11)  # Start search after '```markdown'
            if end_marker != -1:
                # Extract content between markdown markers
                cleaned_content = cleaned_content[11:end_marker].strip()
            else:
                # If no closing marker found, just remove the opening marker
                cleaned_content = cleaned_content[11:].strip()
        elif cleaned_content.startswith('```'):
            # Handle case where it might start with just ```
            first_newline = cleaned_content.find('\n')
            if first_newline != -1:
                end_marker = cleaned_content.find('```', first_newline)
                if end_marker != -1:
                    cleaned_content = cleaned_content[first_newline+1:end_marker].strip()
                else:
                    cleaned_content = cleaned_content[first_newline+1:].strip()
        
        # Remove any trailing markdown markers
        if cleaned_content.endswith('```'):
            cleaned_content = cleaned_content[:-3].strip()
        
        support_markers = (
            "DATA_SUPPORT:",
            "**DATA_SUPPORT:**",
            "**DATA_SUPPORT**:",
            "## Data Support",
            "## DATA_SUPPORT",
            "## DATA SUPPORT",
            "### Data Support",
            "### DATA_SUPPORT",
            "### DATA SUPPORT",
            "**REASONING:**",
            "---\n\n**REASONING:**",
            "**REASONING**:",
            "REASONING:",
            "**REASONING**",
            "## Reasoning",
            "## REASONING",
            "### Step-by-Step Reasoning",
            "## Step-by-Step Reasoning",
            "**Data and Methodology**",
        )
        tail_markers = (
            "MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:",
            "IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:",
            "ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:",
            "DIFFICULTY:",
        )

        def _find_first_marker(text: str, markers: tuple[str, ...], start: int = 0) -> tuple[Union[str, None], int]:
            best_marker = None
            best_idx = -1
            for marker in markers:
                idx = text.find(marker, start)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_marker = marker
                    best_idx = idx
            return best_marker, best_idx

        markdown_heading_patterns = [
            re.compile(r'^\s*#{1,6}\s+\S+', re.MULTILINE),
            re.compile(r'^\s*\*\*[^*\n]{3,}\*\*\s*$', re.MULTILINE),
            re.compile(r'^[^\n]+\n[=-]{3,}\s*$', re.MULTILINE),
        ]
        answer_body = cleaned_content
        if cleaned_content.lstrip().startswith("A:"):
            answer_body = cleaned_content[cleaned_content.find("A:") + len("A:"):].lstrip()

        looks_like_markdown = any(
            pattern.search(answer_body) for pattern in markdown_heading_patterns
        ) or any(marker in answer_body for marker in support_markers)
        if looks_like_markdown:
            return self._parse_markdown_format(cleaned_content, formation_name)

        answer_marker, answer_idx = _find_first_marker(cleaned_content, ("A:",))
        if answer_idx == -1:
            print(f"  Ans-Gen Parse Error (Formation: {formation_name}): Marker 'A:' missing. Content snippet: {cleaned_content[:500]}...")
            print(f"  Full cleaned content preview: {cleaned_content[:1000]}...")
            return None

        support_marker, support_idx = _find_first_marker(
            cleaned_content, support_markers, answer_idx + len(answer_marker)
        )
        if support_idx == -1:
            tail_marker, tail_idx = _find_first_marker(
                cleaned_content, tail_markers, answer_idx + len(answer_marker)
            )
            answer_end = tail_idx if tail_idx != -1 else len(cleaned_content)
            answer_content = cleaned_content[answer_idx + len(answer_marker):answer_end].strip()
            if not answer_content:
                print(f"  Ans-Gen Parse Error (Formation: {formation_name}): No answer content found after 'A:'.")
                print(f"  Full cleaned content preview: {cleaned_content[:1000]}...")
                return None
            print(f"  Warning (Formation: {formation_name}): No reasoning/data support section found. Using answer body only.")
            return {
                "answer": answer_content,
                "data_support_facts": "Analysis based on formation evaluation and lithological interval data."
            }

        tail_marker, tail_idx = _find_first_marker(
            cleaned_content, tail_markers, support_idx + len(support_marker)
        )
        answer_content = cleaned_content[answer_idx + len(answer_marker):support_idx].strip()
        reasoning_end = tail_idx if tail_idx != -1 else len(cleaned_content)
        reasoning_content = cleaned_content[support_idx + len(support_marker):reasoning_end].strip()

        if not answer_content:
            print(f"  Ans-Gen Parse Error (Formation: {formation_name}): Parsed answer section is empty.")
            print(f"  Full cleaned content preview: {cleaned_content[:1000]}...")
            return None

        if len(reasoning_content.strip()) < 10:
            reasoning_content = "Analysis based on formation evaluation and lithological interval data with proper statistical analysis and depth interval referencing."

        return {
            "answer": answer_content,
            "data_support_facts": reasoning_content
        }

    def _parse_markdown_format(self, content: str, formation_name: str) -> Union[Dict[str, str], None]:
        """Parse the new markdown format responses."""
        support_markers = (
            "DATA_SUPPORT:",
            "**DATA_SUPPORT:**",
            "**DATA_SUPPORT**:",
            "## Data Support",
            "## DATA_SUPPORT",
            "## DATA SUPPORT",
            "### Data Support",
            "### DATA_SUPPORT",
            "### DATA SUPPORT",
            "**REASONING:**",
            "---\n\n**REASONING:**",
            "**REASONING**:",
            "REASONING:",
            "**REASONING**",
            "## Reasoning",
            "## REASONING",
            "### Step-by-Step Reasoning",
            "## Step-by-Step Reasoning",
            "**Data and Methodology**",
        )
        tail_markers = (
            "MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:",
            "IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:",
            "ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:",
            "DIFFICULTY:",
        )

        def _find_first_marker(text: str, markers: tuple[str, ...], start: int = 0) -> tuple[Union[str, None], int]:
            best_marker = None
            best_idx = -1
            for marker in markers:
                idx = text.find(marker, start)
                if idx != -1 and (best_idx == -1 or idx < best_idx):
                    best_marker = marker
                    best_idx = idx
            return best_marker, best_idx

        cleaned_markdown = content.strip()
        if cleaned_markdown.lstrip().startswith("A:"):
            cleaned_markdown = cleaned_markdown[cleaned_markdown.find("A:") + len("A:"):].lstrip()

        support_marker, support_idx = _find_first_marker(cleaned_markdown, support_markers)
        if support_idx == -1:
            tail_marker, tail_idx = _find_first_marker(cleaned_markdown, tail_markers)
            answer_end = tail_idx if tail_idx != -1 else len(cleaned_markdown)
            answer_content = cleaned_markdown[:answer_end].strip()
            if not answer_content:
                print(f"  Ans-Gen Parse Error (Formation: {formation_name}): Markdown answer body is empty.")
                print(f"  Full cleaned content preview: {content[:1000]}...")
                return None
            print(f"  Warning (Formation: {formation_name}): No reasoning/data support section found. Using entire content as answer.")
            return {
                "answer": answer_content,
                "data_support_facts": "Analysis based on formation evaluation and lithological interval data."
            }

        answer_content = cleaned_markdown[:support_idx].strip()
        tail_marker, tail_idx = _find_first_marker(
            cleaned_markdown, tail_markers, support_idx + len(support_marker)
        )
        reasoning_end = tail_idx if tail_idx != -1 else len(cleaned_markdown)
        reasoning_content = cleaned_markdown[support_idx + len(support_marker):reasoning_end].strip()

        if not answer_content:
            print(f"  Ans-Gen Parse Error (Formation: {formation_name}): Markdown answer section is empty.")
            print(f"  Full cleaned content preview: {content[:1000]}...")
            return None

        if reasoning_content.startswith('\n'):
            reasoning_content = reasoning_content[1:].strip()

        reasoning_content = reasoning_content.replace('**', '').replace('*', '')

        if len(reasoning_content.strip()) < 10:
            reasoning_content = "Analysis based on formation evaluation and lithological interval data with proper statistical analysis and depth interval referencing."

        return {
            "answer": answer_content,
            "data_support_facts": reasoning_content
        }
    
    def generate_single_formation_finetuned_model_answer_with_feature_selection(self, question: str, formation_name: str,
                                                                main_category: str, sub_category: str, select_features: bool = True):
        """Generate a single-formation answer with feature selection step."""
        # Prepare context
        context_data = self._prepare_single_formation_context(formation_name, main_category, sub_category)

        time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
        
        if self.zone_analysis:
            formation_name=formation_name.split("_")[0]
        # Generate and audit answer with revision loop
        formation_str_for_id = re.sub(r'[^\w\.-]', '_', formation_name)
        qa_id = f"single_form_{self.category}_{self.well_name}_{formation_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"
        
        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0

        # print("Question Categories: ")
        # print(self.question_categories.keys())

        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formation {formation_name}: {current_revision_instructions[:100]}...")
            generation_result = self._generate_single_formation_finetuned_model_answer(
                question, formation_name, main_category, sub_category, 
                context_data, select_features=select_features
            )
            if not generation_result:
                answer_bundle = None
                statistics_keys, available_stats_keys = [], []
                analysis_summary_keys, available_analysis_keys = [], []
            else:
                answer_bundle, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys) = generation_result

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formation {formation_name} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formation {formation_name}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust single-formation analytical answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "reasoning": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_name": formation_name,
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
                final_qa_data = self._finalize_single_formation_feature_selection_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_name, main_category, sub_category, 
                    audit_history
                )
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                print(f"Single-formation QA pair for formation {formation_name} KEPT after attempt {answer_generation_attempt_count}.")
                break


            # Audit the QA pair
            audit_result = self.auditor.audit_single_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )
            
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
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formation {formation_name}: {verdict}")
            
            if verdict == "keep":
                print(f"  Single-formation QA pair for formation {formation_name} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_single_formation_feature_selection_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_name, main_category, sub_category, 
                    audit_history
                )
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the single-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formation {formation_name}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Single-formation QA pair for formation {formation_name} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formation {formation_name} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited single-formation QA pair ID: {final_qa_data['qa_id']} for formation {formation_name}.")
        else:
            print(f"  Failed to produce an acceptable single-formation QA pair for formation {formation_name} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data

    def generate_single_formation_answer_with_feature_selection(self, question: str, formation_name: str,
                                                                main_category: str, sub_category: str, difficulty: str = "hard", select_features: bool = True):
        """Generate a single-formation answer with feature selection step."""
        # Prepare context
        context_data = self._prepare_single_formation_context(formation_name, main_category, sub_category)

        time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
        
        if self.zone_analysis:
            formation_name=formation_name.split("_")[0]
        # Generate and audit answer with revision loop
        formation_str_for_id = re.sub(r'[^\w\.-]', '_', formation_name)
        qa_id = f"single_form_{self.category}_{self.well_name}_{formation_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"
        
        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0

        # print("Question Categories: ")
        # print(self.question_categories.keys())

        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formation {formation_name}: {current_revision_instructions[:100]}...")
            answer_bundle, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys) = self._generate_single_formation_answer(
                question, formation_name, main_category, sub_category, 
                context_data, difficulty=difficulty,select_features=select_features
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formation {formation_name} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formation {formation_name}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust single-formation analytical answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "reasoning": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_name": formation_name,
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
                final_qa_data = self._finalize_single_formation_feature_selection_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_name, main_category, sub_category, 
                    audit_history
                )
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                print(f"Single-formation QA pair for formation {formation_name} KEPT after attempt {answer_generation_attempt_count}.")
                break


            # Audit the QA pair
            audit_result = self.auditor.audit_single_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )
            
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
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formation {formation_name}: {verdict}")
            
            if verdict == "keep":
                print(f"  Single-formation QA pair for formation {formation_name} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_single_formation_feature_selection_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_name, main_category, sub_category, 
                    audit_history
                )
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the single-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formation {formation_name}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Single-formation QA pair for formation {formation_name} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formation {formation_name} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited single-formation QA pair ID: {final_qa_data['qa_id']} for formation {formation_name}.")
        else:
            print(f"  Failed to produce an acceptable single-formation QA pair for formation {formation_name} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data

    def generate_single_formation_answer_reasoning_with_feature_selection(self, question: str, formation_name: str,
                                                                main_category: str, sub_category: str, difficulty: str = "hard", select_features: bool = True):
        """Generate a single-formation answer with feature selection step."""
        # Prepare context
        context_data = self._prepare_single_formation_context(formation_name, main_category, sub_category)

        time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
        
        if self.zone_analysis:
            formation_name=formation_name.split("_")[0]
        # Generate and audit answer with revision loop
        formation_str_for_id = re.sub(r'[^\w\.-]', '_', formation_name)
        qa_id = f"single_form_{self.category}_{self.well_name}_{formation_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"
        
        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0

        # print("Question Categories: ")
        # print(self.question_categories.keys())

        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formation {formation_name}: {current_revision_instructions[:100]}...")
            answer_bundle, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys) = self._generate_single_formation_answer_reasoning(
                question, formation_name, main_category, sub_category, 
                context_data, difficulty=difficulty,select_features=select_features
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formation {formation_name} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formation {formation_name}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust single-formation analytical answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "reasoning": answer_bundle["data_support_facts"],
                "thinking": answer_bundle["thinking"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_name": formation_name,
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
                final_qa_data = self._finalize_single_formation_feature_selection_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_name, main_category, sub_category, 
                    audit_history
                )
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                final_qa_data["thinking"] = current_qa_for_audit["thinking"]
                print(f"Single-formation QA pair for formation {formation_name} KEPT after attempt {answer_generation_attempt_count}.")
                break


            # Audit the QA pair
            audit_result = self.auditor.audit_single_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )
            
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
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formation {formation_name}: {verdict}")
            
            if verdict == "keep":
                print(f"  Single-formation QA pair for formation {formation_name} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_single_formation_feature_selection_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_name, main_category, sub_category, 
                    audit_history
                )
                final_qa_data["selected_keys"] = current_qa_for_audit["selected_keys"]
                final_qa_data["thinking"] = current_qa_for_audit["thinking"]
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the single-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formation {formation_name}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Single-formation QA pair for formation {formation_name} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formation {formation_name} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited single-formation QA pair ID: {final_qa_data['qa_id']} for formation {formation_name}.")
        else:
            print(f"  Failed to produce an acceptable single-formation QA pair for formation {formation_name} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data

    def batch_generate_single_formation_qa_pairs(self,
                                                 formation_names: List[str],
                                                 difficulty: str = "hard",
                                                 batch_size: int = 8,
                                                 total_questions: int = 5,
                                                 select_features: bool = True,
                                                 use_lithology: bool = False
    ):
        # Prepare context data for each combination
        context_data_list = []
        main_categories_list = []
        sub_categories_list = []
        for formation_name in formation_names:
            # Get all available category combinations
            category_combinations = []
            for main_cat, main_data in self.question_categories.items():
                subcategories = main_data.get("subcategories", {})
                for sub_cat in subcategories.keys():
                    category_combinations.append((main_cat, sub_cat))
            
            if not category_combinations:
                print("No question categories available")
                return []
            
            print(f"Available category combinations: {len(category_combinations)}")
            
            # Create a queue that ensures all categories are used at least once
            # If total_questions > available categories, shuffle and repeat
            category_queue = category_combinations.copy()
            random.shuffle(category_queue)
            
            # If we need more questions than available categories, add shuffled repeats
            while len(category_queue) < total_questions:
                remaining_categories = category_combinations.copy()
                random.shuffle(remaining_categories)
                category_queue.extend(remaining_categories)
            
            # Trim to exact number needed
            category_queue = category_queue[:total_questions]
            
            main_categories = [cat[0] for cat in category_queue]
            sub_categories = [cat[1] for cat in category_queue]

            context_data_list.extend([
                self._prepare_single_formation_context(formation_name, main_category, sub_category)
                for main_category, sub_category in zip(main_categories, sub_categories)
            ])
            main_categories_list.extend(main_categories)
            sub_categories_list.extend(sub_categories)

        # Generate questions for each combination
        questions = self._batch_generate_single_formation_questions(
            formation_names, main_categories_list, sub_categories_list, context_data_list, batch_size, use_lithology
        )

        # Separate batch filenames and batches
        question_batches = [batch_content for _, batch_content in questions]

        # Generate prompts for selecting features
        feature_prompts_batches = self._batch_prepare_single_formation_feature_selection_prompts(
            question_batches, formation_names, main_categories, sub_categories, context_data_list,
            difficulty, select_features, 2*batch_size
        )

        # Select features and generate answers in batches
        if select_features:
            batched_answers = self._batch_call_llm_for_answer_generation(
                feature_prompts_batches, True
            )

            # Extract available keys from feature_prompts_batches
            available_stats_keys_batches = [
                [item['feature_selection']['statistics']['available_keys'] for item in batch]
                for batch in feature_prompts_batches
            ]
            available_analysis_keys_batches = [
                [item['feature_selection']['analysis_summary']['available_keys'] for item in batch]
                for batch in feature_prompts_batches
            ]

            lithology_data_batches = [
                [item['lithology_data'] for item in batch]
                for batch in feature_prompts_batches
            ]

            # For each batch, clean selected keys and extract features
            cleaned_features_batches = []
            for feature_batch, question_batch, stats_keys_list, analysis_keys_list in zip(
                batched_answers, question_batches, available_stats_keys_batches, available_analysis_keys_batches
            ):
                assert len(feature_batch) == 2 * len(question_batch)
                statistics_keys = [feature_batch[i] for i in range(0, len(feature_batch), 2)]
                analysis_summary_keys = [feature_batch[i] for i in range(1, len(feature_batch), 2)]

                cleaned_keys_batch = [
                    {
                        'statistics_keys': _clean_selected_keys(q, 'statistics', sk, available_stats_keys),
                        'analysis_summary_keys': _clean_selected_keys(q, 'analysis_summary', ask, available_analysis_keys)
                    }
                    for q, sk, ask, available_stats_keys, available_analysis_keys in zip(
                        question_batch, statistics_keys, analysis_summary_keys, stats_keys_list, analysis_keys_list
                    )
                ]
                cleaned_features_batches.append(cleaned_keys_batch)

            # Extract relevant lithology group features based on selected keys
            lithology_group_features_batches = []
            for lithology_data_batch, batch, cleaned_keys_batch in zip(
                lithology_data_batches, feature_prompts_batches, cleaned_features_batches
            ):
                batch_features = [
                    extract_relevant_data_from_context(
                        lithology_data,
                        item['feature_selection']['base_keys'],
                        cleaned_keys['statistics_keys'],
                        cleaned_keys['analysis_summary_keys']
                    )
                    for lithology_data, item, cleaned_keys in zip(
                        lithology_data_batch, batch, cleaned_keys_batch
                    )
                ]
                lithology_group_features_batches.append(batch_features)
            
            # Generate final answer prompts with reduced features
            answer_prompt_batches = []
            # for question_batch, feature_batch, 
            

        else:
            batched_answers = self._batch_call_llm_for_answer_generation(
                feature_prompts_batches, False
            )
        pass

    def generate_single_formation_question(
        self, formation_name: str, main_category: str,
        sub_category: str, difficulty: str = "hard"
    ) -> Union[Dict[str, any], None]:
        """Generate a single-formation question."""
        print(f"Processing single-formation question: {main_category}/{sub_category} for formation: {formation_name}")

        # Prepare context
        context_data = self._prepare_single_formation_context(formation_name, main_category, sub_category)

        # Generate question
        question = self._generate_single_formation_question(
            formation_name,
            main_category,
            sub_category,
            context_data,
            difficulty=difficulty,
            generate_question_only=True
        )

        if not question:
            print("Failed to generate question")
            return None

        time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
        
        if self.zone_analysis:
            formation_name=formation_name.split("_")[0]
        # Generate and audit answer with revision loop
        formation_str_for_id = re.sub(r'[^\w\.-]', '_', formation_name)
        qa_id = f"single_form_{self.category}_{self.well_name}_{formation_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"

        final_question_data = self._finalize_single_formation_question(
            qa_id,
            question,
            context_data,
            formation_name,
            main_category,
            sub_category
        )

        print(f"Single-formation Question for formation {formation_name} KEPT.")
        if final_question_data:
            self.qa_pairs.append(final_question_data)
            print(f"  Successfully generated and audited single-formation question ID: {final_question_data['qa_id']} for formation {formation_name}.")
        else: 
            print(f"  Failed to produce an acceptable single-formation question for formation {formation_name}.")

        return final_question_data

    def generate_single_formation_qa_pair_with_feature_selection(
        self, formation_name: str, main_category: str, sub_category: str, difficulty: str = "hard"
    ) -> Union[Dict[str, Any], None]:
        print(f"Processing single-formation QA: {main_category}/{sub_category} for formation: {formation_name}")

        # Prepare context
        context_data = self._prepare_single_formation_context(formation_name, main_category, sub_category)

        # Generate question
        question = self._generate_single_formation_question(
            formation_name,
            main_category,
            sub_category,
            context_data,
            difficulty=difficulty,
            generate_question_only=True
        )

        if not question:
            print("Failed to generate question")
            return None

        time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
        
        if self.zone_analysis:
            formation_name=formation_name.split("_")[0]
        # Generate and audit answer with revision loop
        formation_str_for_id = re.sub(r'[^\w\.-]', '_', formation_name)
        qa_id = f"single_form_{self.category}_{self.well_name}_{formation_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"

        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0

        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formation {formation_name}: {current_revision_instructions[:100]}...")
            answer_bundle, (statistics_keys, available_stats_keys), (analysis_summary_keys, available_analysis_keys) = self._generate_single_formation_answer(
                question, formation_name,
                main_category, sub_category,
                context_data, difficulty,
                select_features=True
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formation {formation_name} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formation {formation_name}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust single-formation analytical answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue

            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "reasoning": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_name": formation_name,
                "context_data": context_data,
            }

            if not self.do_audit:
                current_audit_entry = {
                "attempt": answer_generation_attempt_count,
                "error": "Audit skipped",
                "overall_verdict": "Keep",
                "timestamp_audit_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                }
                audit_history.append(current_audit_entry)
                final_qa_data = self._finalize_single_formation_feature_selection_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_name, main_category, sub_category, 
                    audit_history
                )
                final_qa_data["selected_keys"] = {
                    "statistics": statistics_keys,
                    "available_statistics_keys": available_stats_keys,
                    "analysis_summary": analysis_summary_keys,
                    "available_analysis_summary_keys": available_analysis_keys
                }
                print(f"Single-formation QA pair for formation {formation_name} KEPT after attempt {answer_generation_attempt_count}.")
                break


            # Audit the QA pair
            audit_result = self.auditor.audit_single_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )
            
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
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formation {formation_name}: {verdict}")
            
            if verdict == "keep":
                print(f"  Single-formation QA pair for formation {formation_name} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_single_formation_feature_selection_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_name, main_category, sub_category, 
                    audit_history
                )
                final_qa_data["selected_keys"] = {
                    "statistics": statistics_keys,
                    "available_statistics_keys": available_stats_keys,
                    "analysis_summary": analysis_summary_keys,
                    "available_analysis_summary_keys": available_analysis_keys
                }
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the single-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formation {formation_name}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Single-formation QA pair for formation {formation_name} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formation {formation_name} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited single-formation QA pair ID: {final_qa_data['qa_id']} for formation {formation_name}.")
        else:
            print(f"  Failed to produce an acceptable single-formation QA pair for formation {formation_name} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data

    def generate_single_formation_qa_pair(self, formation_name: str,
                                        main_category: str, sub_category: str,
                                        difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single formation QA pair with audit-revision loop."""
        print(f"Processing single-formation QA: {main_category}/{sub_category} for formation: {formation_name}")
        
        # Prepare context
        context_data = self._prepare_single_formation_context(formation_name, main_category, sub_category)
        
        # Generate question
        question = self._generate_single_formation_question(formation_name, main_category, sub_category, context_data)
        if not question:
            print("Failed to generate question")
            return None
        
        time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_SHORT", "0.2")))
        
        if self.zone_analysis:
            formation_name=formation_name.split("_")[0]
        # Generate and audit answer with revision loop
        formation_str_for_id = re.sub(r'[^\w\.-]', '_', formation_name)
        qa_id = f"single_form_{self.category}_{self.well_name}_{formation_str_for_id}_{time.strftime('%Y%m%d%H%M%S')}_{random.randint(1000,9999)}"
        
        final_qa_data = None
        audit_history = []
        current_revision_instructions = None
        answer_generation_attempt_count = 0
        
        for attempt in range(self.MAX_REVISION_ATTEMPTS + 1):
            answer_generation_attempt_count = attempt + 1
            if current_revision_instructions:
                print(f"  Applying revision instructions for formation {formation_name}: {current_revision_instructions[:100]}...")
            answer_bundle = self._generate_single_formation_answer(
                question, formation_name, main_category, sub_category, 
                context_data, difficulty, current_revision_instructions,
                select_features=True
            )

            if not answer_bundle:
                print(f"  Failed to generate answer bundle for formation {formation_name} (Attempt {answer_generation_attempt_count}).")
                audit_history.append({
                    "attempt": answer_generation_attempt_count, 
                    "error": "Answer generation failed", 
                    "overall_verdict": "discard", 
                    "notes": f"Failed at answer gen attempt {answer_generation_attempt_count}", 
                    "timestamp_failure": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Exhausted all answer generation attempts for formation {formation_name}. Discarding.")
                    break
                current_revision_instructions = "Previous answer generation failed. Please attempt to generate a robust single-formation analytical answer based on the full context and question, ensuring all output markers are present and correct."
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_RETRY", "1.0")))
                continue
            
            # Prepare QA for audit
            current_qa_for_audit = {
                "qa_id": f"{qa_id}_audit_attempt_{answer_generation_attempt_count}",
                "question": question,
                "answer": answer_bundle["answer"],
                "reasoning": answer_bundle["data_support_facts"],
                "main_category": main_category,
                "sub_category": sub_category,
                "formation_name": formation_name,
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
                final_qa_data = self._finalize_single_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_name, main_category, sub_category, 
                    difficulty, audit_history
                )
                print(f"Single-formation QA pair for formation {formation_name} KEPT after attempt {answer_generation_attempt_count}.")
                break


            # Audit the QA pair
            audit_result = self.auditor.audit_single_formation_qa_pair(
                current_qa_for_audit, context_data, main_category, sub_category
            )
            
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
            print(f"  Attempt {answer_generation_attempt_count} Audit Verdict for formation {formation_name}: {verdict}")
            
            if verdict == "keep":
                print(f"  Single-formation QA pair for formation {formation_name} KEPT after attempt {answer_generation_attempt_count}.")
                final_qa_data = self._finalize_single_formation_qa_pair(
                    qa_id, question, answer_bundle, context_data, 
                    formation_name, main_category, sub_category, 
                    difficulty, audit_history
                )
                break
            elif verdict == "revise":
                current_revision_instructions = current_audit_entry.get("suggested_answer_revision_if_needed")
                if not current_revision_instructions or not current_revision_instructions.strip():
                    current_revision_instructions = "Auditor suggested revision without specifics. Please re-evaluate the single-formation answer for clarity, accuracy, and completeness against the data context and question, ensuring all output markers are present."
                if attempt == self.MAX_REVISION_ATTEMPTS:
                    print(f"  Max revision attempts ({self.MAX_REVISION_ATTEMPTS + 1}) reached for formation {formation_name}. Discarding QA pair.")
                    break
            elif verdict == "discard":
                print(f"  Single-formation QA pair for formation {formation_name} DISCARDED by auditor at attempt {answer_generation_attempt_count}.")
                break
            else:
                print(f"  Unknown audit verdict '{verdict}'. Discarding QA for formation {formation_name} at attempt {answer_generation_attempt_count}.")
                break
        
        if final_qa_data:
            self.qa_pairs.append(final_qa_data)
            print(f"  Successfully generated and audited single-formation QA pair ID: {final_qa_data['qa_id']} for formation {formation_name}.")
        else:
            print(f"  Failed to produce an acceptable single-formation QA pair for formation {formation_name} after {answer_generation_attempt_count} attempt(s).")
        
        return final_qa_data
    
    def _finalize_single_formation_question(self, qa_id: str, question: str, context_data: Dict[str, Any],
                                            formation_name: str, main_category: str, sub_category: str) -> Dict[str, Any]:
        """Finalize the single-formation question and save context."""
        # Save context
        context_dir = f"./context_questions/qa_contexts_single_formation_{self.category}"
        os.makedirs(context_dir, exist_ok=True)
        
        formation_str = re.sub(r'[^\w\.-]', '_', formation_name)
        ctx_file = os.path.join(context_dir, f"context_for_{qa_id}_SF_{formation_str}.json")
        ctx_file = save_context_data(context_data, ctx_file)
        
        # Build final data structure
        subcategory_details = self.question_categories.get(main_category, {}).get("subcategories", {}).get(sub_category, {})

        final_question = {
            "qa_id": qa_id,
            "question": question,
            "minimum_data_requirements_input_to_prompt": subcategory_details.get("minimum_input", []),
            "ideal_data_requirements_input_to_prompt": subcategory_details.get("ideal_input", []),
            "additional_extra_external_information_input_to_prompt": subcategory_details.get("additional_extra_external_information", []),
            "main_category": main_category,
            "sub_category": sub_category,
            "well_name": self.well_name,
            "formation_name_analyzed": formation_name,
            "formation_depth_range": context_data.get("formation_depth_ranges", {}).get(formation_name, {}),
            "reference_context_file": ctx_file,
            "generation_type": f"single_formation_question_{self.category}",
            "use_plots": self.use_plots,
            "formation_with_plots": formation_name in context_data.get("formation_plots", {}) if self.use_plots and context_data.get("formation_plots") else False,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }

        return final_question


    
    def _finalize_single_formation_feature_selection_qa_pair(self, qa_id: str,
                                                             question: str, answer_bundle: Dict[str, Any],
                                                             context_data: Dict[str, Any],
                                                             formation_name: str, main_category: str,
                                                             sub_category: str, audit_history: List[Dict[str,Any]]) -> Dict[str, Any]:
        """Finalize the single-formation QA pair and save context."""
        # Save context
        context_dir = f"./context_truncation/qa_contexts_single_formation_{self.category}"
        os.makedirs(context_dir, exist_ok=True)
        
        formation_str = re.sub(r'[^\w\.-]', '_', formation_name)
        ctx_file = os.path.join(context_dir, f"context_for_{qa_id}_SF_{formation_str}.json")
        ctx_file = save_context_data(context_data, ctx_file)
        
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
            "well_name": self.well_name,
            "formation_name_analyzed": formation_name,
            "formation_depth_range": context_data.get("formation_depth_ranges", {}).get(formation_name, {}),
            "reference_context_file": ctx_file,
            "audit_history": audit_history,
            "final_audit_verdict": audit_history[-1].get("overall_verdict") if audit_history and audit_history[-1] and isinstance(audit_history[-1], dict) else "N/A",
            "generation_type": f"single_formation_{self.category}",
            "use_plots": self.use_plots,
            "formation_with_plots": formation_name in context_data.get("formation_plots", {}) if self.use_plots and context_data.get("formation_plots") else False,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return final_qa

    def _finalize_single_formation_qa_pair(self, qa_id: str, question: str, 
                                     answer_bundle: Dict[str, Any], context_data: Dict[str, Any],
                                     formation_name: str, main_category: str, 
                                     sub_category: str, difficulty: str, 
                                     audit_history: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Finalize the single-formation QA pair and save context."""
        # Save context
        context_dir = f"./context/qa_contexts_single_formation_{self.category}"
        os.makedirs(context_dir, exist_ok=True)
        
        formation_str = re.sub(r'[^\w\.-]', '_', formation_name)
        ctx_file = os.path.join(context_dir, f"context_for_{qa_id}_SF_{formation_str}.json")
        ctx_file = save_context_data(context_data, ctx_file)
        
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
            "formation_name_analyzed": formation_name,
            "formation_depth_range": context_data.get("formation_depth_ranges", {}).get(formation_name, {}),
            "reference_context_file": ctx_file,
            "audit_history": audit_history,
            "final_audit_verdict": audit_history[-1].get("overall_verdict") if audit_history and audit_history[-1] and isinstance(audit_history[-1], dict) else "N/A",
            "generation_type": f"single_formation_{self.category}",
            "use_plots": self.use_plots,
            "formation_with_plots": formation_name in context_data.get("formation_plots", {}) if self.use_plots and context_data.get("formation_plots") else False,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return final_qa
