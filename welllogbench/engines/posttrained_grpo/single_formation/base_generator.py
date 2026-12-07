"""
Base Single-Formation QA Generator

This module provides the base functionality for generating QA pairs
for individual formations within a single well.
"""

import os

def _os_env_reff(messages=None):
    """REASONING_EFFORT_OVERRIDE (2026-08-19): qwen3.8 template rejects "high"
    (accepts xhigh/medium/low; xhigh=default). Unset -> "high" (byte-identical legacy).
    A feature-selection call takes SELECT_REASONING_EFFORT when that is set (_reasoning_effort.py)."""
    from _reasoning_effort import effort
    return effort(messages)


def _k2cot_stop_ids(model_name):
    """Model-gated stop tokens: k2-qwen35cot uses qwen im_end (250019) which is NOT in its
    generation_config eos (only 1) -> without this, generation runs past the answer forever."""
    import os
    if "k2-qwen35cot" in str(model_name) or os.environ.get("FORCE_STOP_TOKEN_IDS"):
        ids = os.environ.get("FORCE_STOP_TOKEN_IDS") or "250019,1"  # set-but-EMPTY env must fall back (2026-08-01: launcher exports '')
        return {"stop_token_ids": [int(x) for x in ids.split(",")]}
    return {}

import json
import time
import random
import traceback
import re
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Union, Tuple, Optional
from openai import OpenAI
from .utils import encode_image_to_base64, custom_serializer, validate_formation_data_structure, generate_jsonl
import config
try:
    from google import genai
except Exception:
    genai = None
try:
    from google.genai import types
except Exception:
    types = None
import ast

class BaseSingleFormationQAGenerator:
    """Base class for generating single-formation QA pairs."""
    
    DEFAULT_MODEL = "gpt-4o-mini"
    MAX_REVISION_ATTEMPTS = int(os.environ.get("MAX_REVISION_ATTEMPTS", "1"))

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
        """Initialize the base single-formation QA generator."""
        
        self.well_name = well_name
        self.prompt_stats_base_dir = prompt_stats_base_dir
        self.question_categories = question_categories_input or {}
        self.formation_plots_dir = formation_plots_dir
        self.use_plots = use_plots
        self.analysis_type = analysis_type
        self.depth_unit = depth_unit
        
        openai_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not openai_key:
            raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY environment variable.")
        
        local_api_endpoint = os.environ.get(
            "OPENAI_API_ENDPOINT",
            config.OPENAI_API_ENDPOINT,
        )
        if "openrouter" in os.environ.get("OPENAI_MODEL"):
            self.client = OpenAI(api_key=openai_key, base_url="https://openrouter.ai/api/v1", timeout=900)
        elif "gemini" in os.environ.get("OPENAI_MODEL"):
            print("Initializing Google Gemini client")
            self.client = OpenAI(api_key=openai_key, base_url="https://generativelanguage.googleapis.com/v1beta/openai/", timeout=1800)
        elif any(x in os.environ.get("OPENAI_MODEL", "").lower() for x in ["llama", "llm360", "gpt-oss-120b", "qwen"]):
            self.client = OpenAI(api_key=openai_key, base_url=local_api_endpoint, timeout=42000)
        else:
            self.client = OpenAI(api_key=openai_key, base_url=local_api_endpoint, timeout=42000)

        self.openai_model_name = os.environ.get("OPENAI_MODEL", "gpt-4o")
        if "openrouter" in self.openai_model_name:
            self.openai_model_name = self.openai_model_name.replace("openrouter-", "")
        print("GENERATING USING: ",  self.openai_model_name)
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
        
        # Load formation data
        self.formation_data = self._load_formation_data()
        
        # Load formation plots if enabled
        self.available_formation_plots = {}
        if self.use_plots and self.formation_plots_dir:
            self.available_formation_plots = self._load_formation_plots()
        
        # Initialize QA pairs storage
        self.qa_pairs = []
        
        print(f"Initialized {self.__class__.__name__} for well: {self.well_name}")
        print(f"Found {len(self.formation_data)} formations")
        if self.use_plots:
            print(f"Found plots for {len(self.available_formation_plots)} formations")
    
    def _load_formation_data(self) -> Dict[str, Any]:
        """Load formation data from JSON files."""
        formation_data = {}
        stats_dir = Path(self.prompt_stats_base_dir)
        
        if not stats_dir.exists():
            print(f"Warning: Statistics directory does not exist: {stats_dir}")
            return formation_data
        
        # Look for JSON files in the directory
        for json_file in stats_dir.glob("*.json"):
            formation_name = json_file.stem
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # Validate data structure
                if validate_formation_data_structure(data):
                    formation_data[formation_name] = data
                    print(f"  Loaded formation: {formation_name}")
                else:
                    print(f"  Skipped {formation_name}: Invalid data structure")
                    
            except Exception as e:
                print(f"  Error loading {json_file}: {e}")
        
        return formation_data
    
    def _load_formation_plots(self) -> Dict[str, List[str]]:
        """Load available formation plot files."""
        available_plots = {}
        
        if not self.formation_plots_dir:
            return available_plots
        
        plots_dir = Path(self.formation_plots_dir)
        if not plots_dir.exists():
            print(f"Warning: Plots directory does not exist: {plots_dir}")
            return available_plots

        def normalize_name(name: str) -> str:
            normalized = re.sub(r"[^a-z0-9]+", "_", str(name).lower())
            return re.sub(r"_+", "_", normalized).strip("_")

        def get_candidate_plot_dirs() -> List[Path]:
            well_candidates = []
            seen = set()
            for candidate in (
                plots_dir / self.well_name,
                plots_dir / self.well_name.replace("-", "_"),
                plots_dir / self.well_name.replace("_", "-"),
            ):
                candidate_key = str(candidate)
                if candidate_key in seen:
                    continue
                seen.add(candidate_key)
                if candidate.exists():
                    well_candidates.append(candidate)
            if well_candidates:
                return well_candidates
            if plots_dir.exists():
                return [plots_dir]
            return []

        candidate_dirs = get_candidate_plot_dirs()
        if not candidate_dirs:
            print(f"Warning: No candidate plot directories found under: {plots_dir}")
            return available_plots

        # Look for image files for each formation
        for formation_name in self.formation_data.keys():
            formation_plots = []
            normalized_formation_name = normalize_name(formation_name)

            for candidate_dir in candidate_dirs:
                for image_file in candidate_dir.rglob("*"):
                    if not image_file.is_file():
                        continue
                    if image_file.suffix.lower() not in {".png", ".jpg", ".jpeg", ".gif", ".bmp"}:
                        continue
                    normalized_stem = normalize_name(image_file.stem)
                    if (
                        normalized_formation_name in normalized_stem
                        or normalized_stem in normalized_formation_name
                    ):
                        formation_plots.append(str(image_file))

            if formation_plots:
                available_plots[formation_name] = sorted(set(formation_plots))
                print(
                    f"  Found {len(available_plots[formation_name])} plot(s) for {formation_name}"
                )

        return available_plots
    
    def _prepare_single_formation_context(self, formation_name: str, main_category: str, sub_category: str) -> Dict[str, Any]:
        """Prepare context data for single formation analysis."""
        # if formation_name not in self.formation_data:
        #     raise ValueError(f"Formation {formation_name} not found in available data")
        
        if formation_name not in self.formation_data:
            new_formation_name = formation_name.split("_")[0]
            formation_data_keys = [key for key in self.formation_data.keys() if new_formation_name in key]
            formation_data = self.formation_data[formation_data_keys[0]]
        else:
            formation_data = self.formation_data[formation_name]
        
        # Build context structure
        context_data = {
            "well_name": self.well_name,
            "formation_name": formation_name,
            "formations_data": {formation_name: formation_data},
            "formation_depth_ranges": {},
            "single_formation_summary": {},
            "analysis_category": f"{main_category}/{sub_category}",
            "depth_unit": self.depth_unit,
        }
        
        # Extract depth information
        formation_info = formation_data.get("formation_info", {})
        if "start" in formation_info and "end" in formation_info:
            depth_range = {
                "start": formation_info["start"],
                "end": formation_info["end"],
                "thickness": formation_info.get("thickness", formation_info["end"] - formation_info["start"])
            }
            context_data["formation_depth_ranges"][formation_name] = depth_range
        
        # Add formation summary
        if "analysis_results" in formation_data:
            stats = formation_data["analysis_results"].get("statistics", {})
            context_data["single_formation_summary"][formation_name] = {
                "total_logs": len(stats),
                "available_statistics": list(stats.keys())
            }
        
        # Add plot information if available
        if self.use_plots and formation_name in self.available_formation_plots:
            context_data["formation_plots"] = {
                formation_name: self.available_formation_plots[formation_name]
            }
        
        return context_data
    
    def _call_llm_for_question_generation(self, system_message: str, user_prompt: str, 
                                        formation_with_plots: bool, formation_name: str,
                                        context_data: Dict[str, Any], display_category: str,
                                        analysis_configs: Dict[str, Any]) -> Union[str, None]:
        """Call LLM for question generation."""
        try:
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_prompt}
            ]
            
            # Add plot images if available
            if self.use_plots and formation_with_plots and context_data.get("formation_plots", {}).get(formation_name):
                plot_paths = context_data["formation_plots"][formation_name]
                plot_content = []
                
                for plot_path in plot_paths[:2]:  # Limit to 2 plots
                    encoded_image = encode_image_to_base64(plot_path)
                    if encoded_image:
                        plot_content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{encoded_image}",
                                "detail": "high"
                            }
                        })
                
                if plot_content:
                    messages[1] = {
                        "role": "user",
                        "content": [{"type": "text", "text": user_prompt}] + plot_content
                    }

            model_name=self.openai_model_name
            if "qwen-32b" in model_name:
                model_name_for_call = model_name if os.environ.get("LORA_ADAPTER") is None else os.environ.get("LORA_ADAPTER")
                print("Using model: ", model_name_for_call)
                response = self.client.chat.completions.create(
                    model=model_name_for_call,
                    messages=messages,
                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": False
                        }
                    }
                )
            else:
                model_name_for_call = model_name if os.environ.get("LORA_ADAPTER") is None else os.environ.get("LORA_ADAPTER")
                print("Using model: ", model_name_for_call)
                if "openrouter" in os.environ.get("OPENAI_MODEL"):
                    response = self.client.chat.completions.create(
                        model=model_name_for_call,
                        messages=messages,
                        
                    )
                else:
                    response = self.client.chat.completions.create(
                        model=model_name_for_call,
                        messages=messages,
                        **({"reasoning_effort": os.environ.get("GEMINI_REASONING_EFFORT")} if ("gemini" in model_name_for_call and os.environ.get("GEMINI_REASONING_EFFORT")) else {}),
                    )
            
            raw_content = response.choices[0].message.content
            if not isinstance(raw_content, str) or not raw_content.strip():
                finish_reason = getattr(response.choices[0], "finish_reason", "unknown")
                print(f"  LLM/API Error (Q-Gen): empty response content; finish_reason={finish_reason}")
                return None
            content = raw_content.strip()
            
            # Extract question from response
            if content.startswith("Q: "):
                question = content[3:].strip()
            else:
                question = content.strip()
            
            if len(question) < 20:
                print(f"  Q-Gen Error for formation {formation_name}: Question too short: {question}")
                return None
            
            return question
            
        except Exception as e:
            print(f"  Q-Gen Error for formation {formation_name}: {e}")
            traceback.print_exc()
            return None

    def _batch_call_llm_for_question_generation(self, prompt_batches: List[Dict[str, Any]], idx = 0) -> Tuple[str, Any]:
        """
        Google Gemini only, batch API call for question generation.
        Returns a list of (batch_filename, batch_content) tuples as batches finish.
        """
        if "gemini" in os.environ.get("OPENAI_MODEL"):
            folder_path = os.path.join(os.getcwd(), "gemini", "single_formation", self.category, self.well_name, "question_gen")
            os.makedirs(folder_path, exist_ok=True)

            google_genai_client = genai.Client(
                api_key=os.environ.get("OPENAI_API_KEY")
            )
            batch_filename = generate_jsonl(folder_path, prompt_batches, idx, is_question=True)
            uploaded_file = google_genai_client.files.upload(
                file=batch_filename,
                config=types.UploadFileConfig(display_name=batch_filename, mime_type='jsonl')
            )

            batch = self.client.batches.create(
                input_file_id=uploaded_file.name,
                endpoint="/v1/chat/completions",
                completion_window="24h"
            )
            
            return (batch_filename, batch)
        else:
            raise NotImplementedError("Batch LLM call is only implemented for Google Gemini models.")
    
    def _batch_call_llm_for_answer_generation(self, prompt_batches: List[Dict[str, Any]], idx=0, select_features: bool = False) -> Tuple[str, Any]:
        """
        Google Gemini only, batch API call for feature selection/answer generation.
        Returns a tuple of (batch_filename, batch_content) as batch finishes.
        """
        if "gemini" in os.environ.get("OPENAI_MODEL"):
            google_genai_client = genai.Client(
                api_key=os.environ.get("OPENAI_API_KEY")
            )

            folder_path = os.path.join(
                os.getcwd(),
                "gemini", self.well_name,
                "feature_selection" if select_features else "answer_generation"
            )
            os.makedirs(folder_path, exist_ok=True)

            batch_filename = generate_jsonl(folder_path, prompt_batches, idx, is_question=False)
            uploaded_file = google_genai_client.files.upload(
                file=batch_filename,
                config=types.UploadFileConfig(display_name=batch_filename, mime_type='jsonl')
            )

            batch = self.client.batches.create(
                input_file_id=uploaded_file.name,
                endpoint="/v1/chat/completions",
                completion_window="24h"
            )

            return (batch_filename, batch)
        else:
            raise NotImplementedError("Batch LLM call is only implemented for Google Gemini models.")
    
    def _call_llm_for_answer_generation(self, client, system_message: str, user_prompt: str,
                                      formation_with_plots: bool, formation_name: str,
                                      context_data: Dict[str, Any], model_name: str,
                                      question: str, use_plots: bool,
                                      revision_instructions: str, analysis_configs: Dict[str, Any]) -> Union[str, None]:
        """Call LLM for answer generation."""
        try:
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_prompt}
            ]
            
            # Add plot images if available
            if use_plots and formation_with_plots and context_data.get("formation_plots", {}).get(formation_name):
                plot_paths = context_data["formation_plots"][formation_name]
                plot_content = []
                
                for plot_path in plot_paths[:2]:  # Limit to 2 plots
                    encoded_image = encode_image_to_base64(plot_path)
                    if encoded_image:
                        plot_content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{encoded_image}",
                                "detail": "high"
                            }
                        })
                
                if plot_content:
                    messages[1] = {
                        "role": "user",
                        "content": [{"type": "text", "text": user_prompt}] + plot_content
                    }
            
            model_name_for_call = model_name if os.environ.get("LORA_ADAPTER") is None else os.environ.get("LORA_ADAPTER")
            max_tokens_for_call = self.reserved_generation_tokens
            if "Qwen3-30B" in model_name:
                print("Using model: ", model_name_for_call)
                response = self.client.chat.completions.create(
                    model=model_name_for_call,
                    messages=messages,
                    # max_tokens=max_tokens_for_call,
                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": False
                        }
                    }
                )
            elif "openrouter" in os.environ.get("OPENAI_MODEL"):
                print("Using model: ", model_name_for_call)
                response = self.client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    )
            else:
                model_name_for_call = model_name if os.environ.get("LORA_ADAPTER") is None else os.environ.get("LORA_ADAPTER")
                print("Using model: ", model_name_for_call)
                if "gemini" in str(model_name_for_call):
                    _eff = os.environ.get("GEMINI_REASONING_EFFORT", "")
                    response = self.client.chat.completions.create(
                        model=model_name_for_call,
                        messages=messages,
                        **({"reasoning_effort": _eff} if _eff else {}),
                    )
                else:
                    _samp = {}
                    if os.environ.get("SAMPLING_TEMPERATURE"): _samp["temperature"] = float(os.environ["SAMPLING_TEMPERATURE"])
                    if os.environ.get("SAMPLING_TOP_P"): _samp["top_p"] = float(os.environ["SAMPLING_TOP_P"])
                    if os.environ.get("SAMPLING_MAX_TOKENS"): _samp["max_tokens"] = int(os.environ["SAMPLING_MAX_TOKENS"])
                    _completion = self.client.chat.completions.create
                    if os.environ.get("GS320_GRCO") == "1":
                        from functools import partial
                        from _grco_experience import completion
                        _completion = partial(completion, self.client)
                    response = _completion(
                        model=model_name_for_call,
                        messages=messages,
                        **_samp,
                        extra_body={"chat_template_kwargs": {"reasoning_effort": _os_env_reff(messages)}, **_k2cot_stop_ids(model_name_for_call)},
                    )
            
            raw_content = response.choices[0].message.content
            finish_reason = getattr(response.choices[0], "finish_reason", "unknown")
            if not isinstance(raw_content, str) or not raw_content.strip():
                print(f"  Ans-Gen LLM Error for formation {formation_name}: empty response content; finish_reason={finish_reason}")
                return None
            import os as _os
            if _os.environ.get("REQUIRE_FINISH_STOP", "0") == "1" and finish_reason not in ("stop", "unknown"):
                print(f"  Ans-Gen LLM Error: finish_reason={finish_reason} (not stop) — rejecting")
                return None
            content = raw_content.strip()
            if "</think>" in content:
                content = content.split('</think>')[-1].lstrip('\n')
            if "</think_fast>" in content:
                content = content.split('</think_fast>')[-1].lstrip('\n')
            return content
            
        except Exception as e:
            print(f"  Ans-Gen LLM Error for formation {formation_name}: {e}")
            if revision_instructions:
                print(f"  Revision context: {revision_instructions[:100]}...")
            traceback.print_exc()
            return None
    
    def _call_llm_for_answer_reasoning_generation(self, client, system_message: str, user_prompt: str,
                                      formation_with_plots: bool, formation_name: str,
                                      context_data: Dict[str, Any], model_name: str,
                                      question: str, use_plots: bool,
                                      revision_instructions: str, analysis_configs: Dict[str, Any]) -> Union[str, None]:
        """Call LLM for answer generation."""
        try:
            messages = [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_prompt}
            ]
            
            # Add plot images if available
            if use_plots and formation_with_plots and context_data.get("formation_plots", {}).get(formation_name):
                plot_paths = context_data["formation_plots"][formation_name]
                plot_content = []
                
                for plot_path in plot_paths[:2]:  # Limit to 2 plots
                    encoded_image = encode_image_to_base64(plot_path)
                    if encoded_image:
                        plot_content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{encoded_image}",
                                "detail": "high"
                            }
                        })
                
                if plot_content:
                    messages[1] = {
                        "role": "user",
                        "content": [{"type": "text", "text": user_prompt}] + plot_content
                    }
            
            model_name_for_call = model_name if os.environ.get("LORA_ADAPTER") is None else os.environ.get("LORA_ADAPTER")
            max_tokens_for_call = self.reserved_generation_tokens
            if "Qwen3-30B" in model_name:
                print("Using model: ", model_name_for_call)
                response = self.client.chat.completions.create(
                    model=model_name_for_call,
                    messages=messages,
                    # max_tokens=max_tokens_for_call,
                    extra_body={
                        "chat_template_kwargs": {
                            "enable_thinking": False
                        }
                    }
                )
            else:
                model_name_for_call = model_name if os.environ.get("LORA_ADAPTER") is None else os.environ.get("LORA_ADAPTER")
                print("Using model: ", model_name_for_call)
                if "gemini" in str(model_name_for_call):
                    _eff = os.environ.get("GEMINI_REASONING_EFFORT", "")
                    response = self.client.chat.completions.create(
                        model=model_name_for_call,
                        messages=messages,
                        **({"reasoning_effort": _eff} if _eff else {}),
                    )
                else:
                    if os.environ.get("GS320_GRCO") == "1":
                        from _grco_experience import completion
                        response = completion(self.client, model=model_name_for_call,
                            messages=messages,
                            extra_body={"chat_template_kwargs": {"reasoning_effort": _os_env_reff(messages)}, **_k2cot_stop_ids(model_name_for_call)})
                    else:
                        response = self.client.chat.completions.create(
                            model=model_name_for_call,
                            messages=messages,
                            extra_body={"chat_template_kwargs": {"reasoning_effort": _os_env_reff(messages)}, **_k2cot_stop_ids(model_name_for_call)},
                        )
            
            raw_content = response.choices[0].message.content
            finish_reason = getattr(response.choices[0], "finish_reason", "unknown")
            if not isinstance(raw_content, str) or not raw_content.strip():
                print(f"  Ans-Gen LLM Error for formation {formation_name}: empty response content; finish_reason={finish_reason}")
                return None
            import os as _os
            if _os.environ.get("REQUIRE_FINISH_STOP", "0") == "1" and finish_reason not in ("stop", "unknown"):
                print(f"  Ans-Gen LLM Error: finish_reason={finish_reason} (not stop) — rejecting")
                return None, None
            content = raw_content.strip()
            raw_reasoning = getattr(response.choices[0].message, "reasoning", "")
            reasoning = raw_reasoning.strip() if isinstance(raw_reasoning, str) else ""
            return content, reasoning
            
        except Exception as e:
            print(f"  Ans-Gen LLM Error for formation {formation_name}: {e}")
            if revision_instructions:
                print(f"  Revision context: {revision_instructions[:100]}...")
            traceback.print_exc()
            return None, None
    
    def batch_generate_diverse_single_formation_qa_set(self, formation_names: List[str],
                                                        total_questions: int = 5,
                                                        difficulty: str = "hard",
                                                        batch_size: int = 8):
        """Batch generate diverse single-formation QA sets for multiple formations."""
        try:
            batch_qa_pairs = self.batch_generate_single_formation_qa_pairs(
                formation_names,
                difficulty,
                batch_size=batch_size,
                total_questions=total_questions,
                select_features=True,
                use_lithology=False
            )
            return batch_qa_pairs
        except Exception as e:
            print(f"  Error generating batched QA pairs: {e}")
            traceback.print_exc()
        
    def generate_diverse_single_formation_question_set(self, formation_name: str,
                                                       total_questions: int = 5,
                                                       difficulty: str = "hard") -> List[Dict[str, Any]]:
        """Generate a diverse set of single-formation questions ensuring all categories are used at least once."""
        print(f"\nGenerating {total_questions} single-formation questions for formation: {formation_name}")
        if formation_name not in self.formation_data:
            print(f"Formation {formation_name} not found in available data")
            return []
        
        generated_questions = []
        attempts = 0
        max_attempts = total_questions * 3  # Allow multiple attempts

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

        print(f"Category selection order (first {min(10, len(category_queue))} shown): {category_queue[:10]}")

        category_index = 0
        while len(generated_questions) < total_questions and attempts < max_attempts:
            attempts += 1
            
            # Select category from queue to ensure diversity
            if category_index < len(category_queue):
                main_category, sub_category = category_queue[category_index]
                print(f"  Using category {category_index + 1}/{len(category_queue)}: {main_category}/{sub_category}")
            else:
                # Fallback to random selection if queue is exhausted (shouldn't happen)
                main_category, sub_category = random.choice(category_combinations)
                print(f"  Fallback random category: {main_category}/{sub_category}")
            
            try:
                question = self._generate_single_formation_question(
                    formation_name=formation_name,
                    main_category=main_category,
                    sub_category=sub_category,
                    context_data=self._prepare_single_formation_context(formation_name, main_category, sub_category),
                    difficulty=difficulty,
                    generate_question_only=True
                )
                
                if question:
                    generated_questions.append({
                        "formation_name": formation_name,
                        "main_category": main_category,
                        "sub_category": sub_category,
                        "question": question
                    })
                    category_index += 1  # Move to next category only on success
                    print(f"  Progress: {len(generated_questions)}/{total_questions} questions generated")
                else:
                    print(f"  Failed to generate question for {main_category}/{sub_category}")
                    # Don't increment category_index, try the same category again
                
                # Small delay between generations
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_MAIN", "0.5")))
            
            except Exception as e:
                print(f"  Error generating question {attempts}: {e}")
                traceback.print_exc()
                # Don't increment category_index on error, try the same category again
        
        # Report on category diversity achieved
        used_categories = set()
        for qa_pair in generated_questions:
            if 'metadata' in qa_pair and 'category' in qa_pair['metadata']:
                main_cat = qa_pair['metadata']['category'].get('main', 'unknown')
                sub_cat = qa_pair['metadata']['category'].get('sub', 'unknown')
                used_categories.add((main_cat, sub_cat))
        
        print(f"\nCategory diversity achieved: {len(used_categories)} unique categories used out of {len(category_combinations)} available")
        print(f"Categories used: {sorted(list(used_categories))}")
        print(f"Completed: Generated {len(generated_questions)} single-formation QA pairs for {formation_name}")
        
        return generated_questions
    
    def generate_diverse_single_formation_qa_set_with_feature_selection(
            self, formation_name: str,
            total_questions: int = 5,
            difficulty: str = "hard"
    ) -> List[Dict[str, Any]]:
        """Generate a diverse set of single-formation QA pairs with feature selection, ensuring all categories are used at least once."""
        print(f"\nGenerating {total_questions} single-formation QA pairs for formation: {formation_name}")

        if formation_name not in self.formation_data:
            print(f"Formation {formation_name} not found in available data")
            return []

        generated_qa_pairs = []
        attempts = 0
        max_attempts = total_questions * 3  # Allow multiple attempts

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

        print(f"Category selection order (first {min(10, len(category_queue))} shown): {category_queue[:10]}")

        category_index = 0
        while len(generated_qa_pairs) < total_questions and attempts < max_attempts:
            attempts += 1
            
            # Select category from queue to ensure diversity
            if category_index < len(category_queue):
                main_category, sub_category = category_queue[category_index]
                print(f"  Using category {category_index + 1}/{len(category_queue)}: {main_category}/{sub_category}")
            else:
                # Fallback to random selection if queue is exhausted (shouldn't happen)
                main_category, sub_category = random.choice(category_combinations)
                print(f"  Fallback random category: {main_category}/{sub_category}")
            
            try:
                qa_pair = self.generate_single_formation_qa_pair_with_feature_selection(
                    formation_name=formation_name,
                    main_category=main_category,
                    sub_category=sub_category,
                    difficulty=difficulty
                )
                
                if qa_pair:
                    generated_qa_pairs.append(qa_pair)
                    category_index += 1  # Move to next category only on success
                    print(f"  Progress: {len(generated_qa_pairs)}/{total_questions} QA pairs generated")
                else:
                    print(f"  Failed to generate QA for {main_category}/{sub_category}")
                    # Don't increment category_index, try the same category again
                
                # Small delay between generations
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_MAIN", "0.5")))
                
            except Exception as e:
                print(f"  Error generating QA pair {attempts}: {e}")
                traceback.print_exc()
                # Don't increment category_index on error, try the same category again
        
        # Report on category diversity achieved
        used_categories = set()
        for qa_pair in generated_qa_pairs:
            if 'metadata' in qa_pair and 'category' in qa_pair['metadata']:
                main_cat = qa_pair['metadata']['category'].get('main', 'unknown')
                sub_cat = qa_pair['metadata']['category'].get('sub', 'unknown')
                used_categories.add((main_cat, sub_cat))
        
        print(f"\nCategory diversity achieved: {len(used_categories)} unique categories used out of {len(category_combinations)} available")
        print(f"Categories used: {sorted(list(used_categories))}")
        print(f"Completed: Generated {len(generated_qa_pairs)} single-formation QA pairs for {formation_name}")
        
        return generated_qa_pairs

    def generate_diverse_single_formation_qa_set(self, formation_name: str, 
                                               total_questions: int = 5,
                                               difficulty: str = "hard") -> List[Dict[str, Any]]:
        """Generate a diverse set of single-formation QA pairs ensuring all categories are used at least once."""
        print(f"\nGenerating {total_questions} single-formation QA pairs for formation: {formation_name}")
        
        if formation_name not in self.formation_data:
            print(f"Formation {formation_name} not found in available data")
            return []
        
        generated_qa_pairs = []
        attempts = 0
        max_attempts = total_questions * 3  # Allow multiple attempts
        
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
        
        print(f"Category selection order (first {min(10, len(category_queue))} shown): {category_queue[:10]}")
        
        category_index = 0
        while len(generated_qa_pairs) < total_questions and attempts < max_attempts:
            attempts += 1
            
            # Select category from queue to ensure diversity
            if category_index < len(category_queue):
                main_category, sub_category = category_queue[category_index]
                print(f"  Using category {category_index + 1}/{len(category_queue)}: {main_category}/{sub_category}")
            else:
                # Fallback to random selection if queue is exhausted (shouldn't happen)
                main_category, sub_category = random.choice(category_combinations)
                print(f"  Fallback random category: {main_category}/{sub_category}")
            
            try:
                qa_pair = self.generate_single_formation_qa_pair(
                    formation_name=formation_name,
                    main_category=main_category,
                    sub_category=sub_category,
                    difficulty=difficulty
                )
                
                if qa_pair:
                    generated_qa_pairs.append(qa_pair)
                    category_index += 1  # Move to next category only on success
                    print(f"  Progress: {len(generated_qa_pairs)}/{total_questions} QA pairs generated")
                else:
                    print(f"  Failed to generate QA for {main_category}/{sub_category}")
                    # Don't increment category_index, try the same category again
                
                # Small delay between generations
                time.sleep(float(os.environ.get("OPENAI_API_DELAY_SECONDS_MAIN", "0.5")))
                
            except Exception as e:
                print(f"  Error generating QA pair {attempts}: {e}")
                traceback.print_exc()
                # Don't increment category_index on error, try the same category again
        
        # Report on category diversity achieved
        used_categories = set()
        for qa_pair in generated_qa_pairs:
            if 'metadata' in qa_pair and 'category' in qa_pair['metadata']:
                main_cat = qa_pair['metadata']['category'].get('main', 'unknown')
                sub_cat = qa_pair['metadata']['category'].get('sub', 'unknown')
                used_categories.add((main_cat, sub_cat))
        
        print(f"\nCategory diversity achieved: {len(used_categories)} unique categories used out of {len(category_combinations)} available")
        print(f"Categories used: {sorted(list(used_categories))}")
        print(f"Completed: Generated {len(generated_qa_pairs)} single-formation QA pairs for {formation_name}")
        
        return generated_qa_pairs
    
    def save_qa_pairs(self, filename: str = None) -> str:
        """Save generated QA pairs to JSON file."""
        if not filename:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"single_formation_{self.analysis_type}_qa_{self.well_name}_{timestamp}.json"
        
        # Prepare metadata
        metadata = {
            "generation_metadata": {
                "well_name": self.well_name,
                "analysis_type": f"single_formation_{self.analysis_type}",
                "total_qa_pairs": len(self.qa_pairs),
                "formations_analyzed": list(set(qa.get('formation_name_analyzed', '') for qa in self.qa_pairs)),
                "use_plots": self.use_plots,
                "generation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "model_used": self.openai_model_name
            },
            "qa_pairs": self.qa_pairs
        }
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, default=custom_serializer, ensure_ascii=False)
            
            print(f"\nSaved {len(self.qa_pairs)} QA pairs to: {filename}")
            return filename
            
        except Exception as e:
            print(f"Error saving QA pairs: {e}")
            return f"Error: {e}"
    
    # Abstract methods to be implemented by subclasses
    def generate_single_formation_qa_pair(self, formation_name: str, main_category: str, 
                                        sub_category: str, difficulty: str = "hard") -> Union[Dict[str, Any], None]:
        """Generate a single formation QA pair. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement generate_single_formation_qa_pair")
    
    def _generate_single_formation_question(self, formation_name: str, main_category: str, 
                                          sub_category: str, context_data: Dict[str, Any]) -> Union[str, None]:
        """Generate single formation question. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _generate_single_formation_question")
    
    def _generate_single_formation_answer(self, question: str, formation_name: str, main_category: str, 
                                        sub_category: str, context_data: Dict[str, Any], difficulty: str = "hard",
                                        revision_instructions: str = None) -> Union[Dict[str, str], None]:
        """Generate single formation answer. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _generate_single_formation_answer")
