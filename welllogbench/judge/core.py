"""Judge internals used by welllogbench/judges.py.

Taken from the benchmark's original dual-judge script, keeping only what the harness calls (function bodies unchanged):
score keys and JSON parsing of judge replies, the prompt-token budgeting that trims the single-formation numerical
reference to the judge's context window, the reference-context rebuild for single-formation answers, and the judge call.
The prompts themselves are the text files in prompts/ (see prompts/README.md).
"""
import ast
import json
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

try:
    import tiktoken
except Exception:
    tiktoken = None

PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")


def load_prompt(name: str) -> str:
    """A prompt file, exactly as sent (no stripping)."""
    with open(os.path.join(PROMPTS, name), encoding="utf-8") as f:
        return f.read()


def render(template: str, **fields: str) -> str:
    """Fill {name} placeholders in one pass (text inserted for one placeholder is never re-scanned)."""
    return re.sub(r"\{(\w+)\}", lambda m: str(fields[m.group(1)]) if m.group(1) in fields else m.group(0), template)


REFERENCE_SYSTEM_PROMPT = load_prompt("reference_system.txt")
REFERENCE_USER_TEMPLATE = load_prompt("reference_user.txt")
NUMERICAL_SINGLE_SYSTEM_PROMPT = load_prompt("numerical_single_system.txt")
NUMERICAL_SINGLE_USER_TEMPLATE = load_prompt("numerical_single_user.txt")
NUMERICAL_CROSSMULTI_SYSTEM_PROMPT = load_prompt("numerical_crossmulti_system.txt")
NUMERICAL_CROSSMULTI_USER_TEMPLATE = load_prompt("numerical_crossmulti_user.txt")

DEFAULT_TIKTOKEN_MODEL = "gpt-4o-mini"
DEFAULT_TIKTOKEN_ENCODING = "o200k_base"
NUMERICAL_REFERENCE_PLACEHOLDER = "__NUMERICAL_REFERENCE_SECTION__"
NUMERICAL_REFERENCE_TRUNCATION_NOTICE = "\n\n[Reference truncated to fit the numerical judge context window.]"


PRIMARY_SCORE_KEYS = [
    "Accuracy",
    "Precision",
    "Faithfulness",
    "Coverage",
    "Conciseness",
    "Hallucination",
    "Repetition",
    "Clarity",
    "Completeness",
    "Conclusion by Reference",
    "Petrophysical Claims by Reference",
    "Data Limitations Score by Reference",
    "Log Utilization by Reference",
    "Petrophysics Claims (Free Thinking)",
    "Petrophysics Chain of Thought (Free Thinking)",
    "Internal Consistency",
    "Overall Score",
]

PRIMARY_REASONING_KEYS = [
    "Accuracy Reasoning",
    "Precision Reasoning",
    "Faithfulness Reasoning",
    "Coverage Reasoning",
    "Conciseness Reasoning",
    "Hallucination Reasoning",
    "Repetition Reasoning",
    "Clarity Reasoning",
    "Completeness Reasoning",
    "Conclusion by Reference Reasoning",
    "Petrophysical Claims by Reference Reasoning",
    "Data Limitations Score by Reference Reasoning",
    "Log Utilization by Reference Reasoning",
    "Petrophysics Claims (Free Thinking) Reasoning",
    "Petrophysics Chain of Thought (Free Thinking) Reasoning",
    "Internal Consistency Reasoning",
]

NUMERICAL_SCORE_KEYS = ["Numerical Accuracy"]
NUMERICAL_REASONING_KEYS = ["Numerical Accuracy Reasoning"]


# ------------------------------------------------------------------ judge replies
def clean_json_string(json_str: str) -> str:
    if not isinstance(json_str, str):
        return json_str
    s = json_str.strip()
    s = re.sub(r"(^|\n)```(?:json)?\s*", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"\n```(\s*$)?", "\n", s)
    s = s.strip("` \n\r\t")
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def extract_json_from_text(text: str, expected_keys: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    if text is None:
        return None
    if expected_keys is None:
        expected_keys = list(dict.fromkeys(PRIMARY_SCORE_KEYS + PRIMARY_REASONING_KEYS + NUMERICAL_SCORE_KEYS + NUMERICAL_REASONING_KEYS))

    def try_parse(candidate: str) -> Optional[Dict[str, Any]]:
        cand = clean_json_string(candidate)
        if not cand or len(cand) < 2:
            return None
        try:
            return json.loads(cand)
        except Exception:
            pass
        try:
            py = cand.replace("null", "None").replace("true", "True").replace("false", "False")
            return ast.literal_eval(py)
        except Exception:
            return None

    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE):
        parsed = try_parse(match.group(1))
        if isinstance(parsed, dict):
            return parsed

    for match in re.finditer(r"\{", text):
        start = match.start()
        depth = 0
        for idx in range(start, len(text)):
            if text[idx] == "{":
                depth += 1
            elif text[idx] == "}":
                depth -= 1
                if depth == 0:
                    parsed = try_parse(text[start : idx + 1])
                    if isinstance(parsed, dict):
                        return parsed

    kv = {}
    for raw_line in text.splitlines():
        line = re.sub(r"^[\-\*\+\d\.\)\s]+", "", raw_line.strip())
        if not line:
            continue
        match = re.match(r'^(?P<k>[\w\s\-\(\)\/]+?)\s*[:\-]\s*(?P<v>.+)$', line)
        if not match:
            continue
        k = match.group("k").strip().strip('"\':')
        v = match.group("v").strip().strip('"\'')
        for exp in expected_keys:
            if k.lower().startswith(exp.lower()):
                try:
                    kv[exp] = float(v)
                except Exception:
                    kv[exp] = v
                break
    return kv or None


def validate_scores(data: Optional[Dict[str, Any]], expected_keys: List[str]) -> Optional[Dict[str, float]]:
    if not isinstance(data, dict):
        return None
    clean = {}
    for key in expected_keys:
        if key not in data:
            return None
        try:
            value = float(data[key])
        except Exception:
            return None
        if not 0 <= value <= 10:
            return None
        clean[key] = value
    return clean


def safe_reasoning(data: Optional[Dict[str, Any]], expected_keys: List[str]) -> Dict[str, str]:
    if not isinstance(data, dict):
        return {k: "" for k in expected_keys}
    return {k: str(data.get(k, "")) for k in expected_keys}


# ------------------------------------------------------------------ prompt-token budgeting
_TOKENIZER_CACHE: Dict[Tuple[str, str], Any] = {}
_TOKENIZER_WARNINGS_SHOWN = set()
_TOKENIZER_CACHE_LOCK = threading.Lock()


def _warn_tokenizer_once(key: Tuple[str, str], message: str) -> None:
    if key not in _TOKENIZER_WARNINGS_SHOWN:
        print(message)
        _TOKENIZER_WARNINGS_SHOWN.add(key)


def _normalize_tiktoken_model_name(model_name: Optional[str]) -> str:
    resolved_model_name = model_name or os.getenv("OPENAI_MODEL") or DEFAULT_TIKTOKEN_MODEL
    if resolved_model_name.startswith("openrouter-"):
        resolved_model_name = resolved_model_name.replace("openrouter-", "", 1)
    return resolved_model_name


def _resolve_hf_tokenizer_path(model_name: Optional[str]) -> Optional[str]:
    for env_name in ("TOKENIZER_MODEL_PATH", "HF_TOKENIZER_PATH", "MODEL_PATH"):
        tokenizer_path = os.environ.get(env_name)
        if tokenizer_path and os.path.exists(tokenizer_path):
            return tokenizer_path
    if model_name and os.path.exists(model_name):
        return model_name
    return None


def _get_prompt_tokenizer(model_name: Optional[str] = None) -> Tuple[str, Any, str]:
    hf_tokenizer_path = _resolve_hf_tokenizer_path(model_name)
    if hf_tokenizer_path:
        cache_key = ("hf", hf_tokenizer_path)
        cached_tokenizer = _TOKENIZER_CACHE.get(cache_key)
        if cached_tokenizer is not None:
            return "hf", cached_tokenizer, hf_tokenizer_path

        with _TOKENIZER_CACHE_LOCK:
            cached_tokenizer = _TOKENIZER_CACHE.get(cache_key)
            if cached_tokenizer is not None:
                return "hf", cached_tokenizer, hf_tokenizer_path

            try:
                from transformers import AutoTokenizer

                cached_tokenizer = AutoTokenizer.from_pretrained(
                    hf_tokenizer_path,
                    local_files_only=True,
                    trust_remote_code=True,
                )
                _TOKENIZER_CACHE[cache_key] = cached_tokenizer
                return "hf", cached_tokenizer, hf_tokenizer_path
            except Exception as exc:
                _warn_tokenizer_once(
                    ("hf-error", hf_tokenizer_path),
                    f"Warning: could not load tokenizer at {hf_tokenizer_path}: {exc}. Falling back to tiktoken.",
                )

    if tiktoken is None:
        tokenizer_id = str(model_name or "byte-fallback")
        _warn_tokenizer_once(
            ("byte-fallback", tokenizer_id),
            f"Warning: tiktoken is unavailable for '{tokenizer_id}'. Falling back to byte-length prompt budgeting.",
        )
        return "bytes", None, tokenizer_id

    tiktoken_model_name = _normalize_tiktoken_model_name(model_name)
    cache_key = ("tiktoken", tiktoken_model_name)
    cached_encoding = _TOKENIZER_CACHE.get(cache_key)
    if cached_encoding is None:
        with _TOKENIZER_CACHE_LOCK:
            cached_encoding = _TOKENIZER_CACHE.get(cache_key)
            if cached_encoding is None:
                try:
                    cached_encoding = tiktoken.encoding_for_model(tiktoken_model_name)
                except KeyError:
                    fallback_encoding_name = os.environ.get("TIKTOKEN_ENCODING", DEFAULT_TIKTOKEN_ENCODING)
                    cached_encoding = tiktoken.get_encoding(fallback_encoding_name)
                    _warn_tokenizer_once(
                        ("tiktoken-fallback", tiktoken_model_name),
                        "Warning: tiktoken does not have a registered encoding for "
                        f"model '{tiktoken_model_name}'. Falling back to '{fallback_encoding_name}'.",
                    )
                _TOKENIZER_CACHE[cache_key] = cached_encoding
    return "tiktoken", cached_encoding, tiktoken_model_name


def _encode_prompt_text(text: str, model_name: Optional[str] = None) -> List[int]:
    tokenizer_type, tokenizer, _ = _get_prompt_tokenizer(model_name)
    if tokenizer_type == "hf":
        return tokenizer.encode(text or "", add_special_tokens=False)
    if tokenizer_type == "tiktoken":
        return tokenizer.encode(text or "", disallowed_special=())
    return list((text or "").encode("utf-8"))


def _decode_prompt_tokens(tokens: List[int], model_name: Optional[str] = None) -> str:
    tokenizer_type, tokenizer, _ = _get_prompt_tokenizer(model_name)
    if tokenizer_type == "hf":
        return tokenizer.decode(tokens, skip_special_tokens=False)
    if tokenizer_type == "tiktoken":
        return tokenizer.decode(tokens)
    return bytes(tokens).decode("utf-8", errors="ignore")


def _count_prompt_tokens(text: str, model_name: Optional[str] = None) -> int:
    return len(_encode_prompt_text(text, model_name))


def _normalize_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        normalized_parts = []
        for item in content:
            if isinstance(item, dict):
                item_type = item.get("type")
                if item_type == "text":
                    normalized_parts.append(str(item.get("text", "")))
                elif item_type == "image_url":
                    normalized_parts.append("[image]")
                else:
                    normalized_parts.append(str(item))
            else:
                normalized_parts.append(str(item))
        return "\n".join(part for part in normalized_parts if part)
    if content is None:
        return ""
    return str(content)


def _render_qwen_chat_messages(
    messages: List[Dict[str, Any]],
    add_generation_prompt: bool = True,
) -> str:
    rendered_messages = []
    for message in messages:
        role = str(message.get("role", "user"))
        content = _normalize_message_content(message.get("content", ""))
        rendered_messages.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        rendered_messages.append("<|im_start|>assistant\n")
    return "".join(rendered_messages)


def _count_chat_tokens(
    messages: List[Dict[str, Any]],
    model_name: Optional[str] = None,
    add_generation_prompt: bool = True,
) -> int:
    normalized_messages = [
        {
            "role": str(message.get("role", "user")),
            "content": _normalize_message_content(message.get("content", "")),
        }
        for message in messages
    ]

    tokenizer_type, tokenizer, tokenizer_id = _get_prompt_tokenizer(model_name)
    if tokenizer_type == "hf":
        try:
            tokenized_chat = tokenizer.apply_chat_template(
                normalized_messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
            )
            if isinstance(tokenized_chat, list):
                return len(tokenized_chat)
            if "input_ids" in tokenized_chat:
                return len(tokenized_chat["input_ids"])
            return len(tokenized_chat)
        except Exception as exc:
            _warn_tokenizer_once(
                ("hf-chat-template-fallback", str(tokenizer_id)),
                "Warning: could not count tokens via apply_chat_template for "
                f"'{tokenizer_id}': {exc}. Falling back to manual chat rendering.",
            )

    if "qwen" in (model_name or os.environ.get("OPENAI_MODEL", "")).lower():
        rendered_chat = _render_qwen_chat_messages(
            normalized_messages,
            add_generation_prompt=add_generation_prompt,
        )
    else:
        rendered_parts = [
            f"{message['role']}\n{message['content']}" for message in normalized_messages
        ]
        if add_generation_prompt:
            rendered_parts.append("assistant\n")
        rendered_chat = "\n".join(rendered_parts)

    if tokenizer_type == "bytes":
        return len(rendered_chat.encode("utf-8"))
    return _count_prompt_tokens(rendered_chat, model_name)


def _safe_int(value: Any) -> Optional[int]:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def _is_reasoning_model(model_name: Optional[str]) -> bool:
    model_name = (model_name or os.environ.get("OPENAI_MODEL", "")).lower()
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


def _resolve_reserved_generation_tokens(
    reserved_generation_tokens: Optional[int],
    model_name: Optional[str],
) -> int:
    env_reserved = _safe_int(os.environ.get("RESERVED_GENERATION_TOKENS"))
    if reserved_generation_tokens and reserved_generation_tokens > 0:
        return reserved_generation_tokens
    if env_reserved:
        return env_reserved
    return 8192 if _is_reasoning_model(model_name) else 4096


def fit_reference_text_to_prompt_budget(
    system_prompt: str,
    user_prompt_template: str,
    reference_text: str,
    model_name: str,
    max_context_tokens: int,
    reserved_generation_tokens: Optional[int] = None,
) -> Tuple[str, str]:
    resolved_max_model_len = max_context_tokens or _safe_int(os.environ.get("MAX_MODEL_LEN"))
    if not resolved_max_model_len or NUMERICAL_REFERENCE_PLACEHOLDER not in user_prompt_template:
        return reference_text, user_prompt_template.replace(NUMERICAL_REFERENCE_PLACEHOLDER, reference_text)

    resolved_reserved_tokens = _resolve_reserved_generation_tokens(
        reserved_generation_tokens,
        model_name,
    )
    safety_margin = _safe_int(os.environ.get("PROMPT_TOKEN_SAFETY_MARGIN")) or 2048
    tokenizer_type, _, tokenizer_id = _get_prompt_tokenizer(model_name)
    if tokenizer_type != "hf" and _resolve_hf_tokenizer_path(model_name):
        fallback_safety_margin = (
            _safe_int(os.environ.get("PROMPT_TOKEN_SAFETY_MARGIN_FALLBACK"))
            or 16384
        )
        if fallback_safety_margin > safety_margin:
            _warn_tokenizer_once(
                ("fallback-safety-margin", str(tokenizer_id)),
                "Warning: prompt budgeting is using a fallback tokenizer for "
                f"'{tokenizer_id}'. Increasing safety margin from {safety_margin} "
                f"to {fallback_safety_margin} tokens.",
            )
            safety_margin = fallback_safety_margin

    prompt_budget_limit = resolved_max_model_len - resolved_reserved_tokens - safety_margin
    fixed_user_prompt = user_prompt_template.replace(NUMERICAL_REFERENCE_PLACEHOLDER, "")
    fixed_prompt_tokens = _count_chat_tokens(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": fixed_user_prompt},
        ],
        model_name=model_name,
    )

    reference_tokens = _encode_prompt_text(reference_text, model_name)
    total_reference_tokens = len(reference_tokens)

    def build_prompt_from_budget(token_budget: int) -> Tuple[str, str, int]:
        trimmed_reference_section = _decode_prompt_tokens(
            reference_tokens[:token_budget],
            model_name,
        )
        if token_budget < total_reference_tokens:
            trimmed_reference_section = (
                f"{trimmed_reference_section}{NUMERICAL_REFERENCE_TRUNCATION_NOTICE}"
            )
        candidate_user_prompt = user_prompt_template.replace(
            NUMERICAL_REFERENCE_PLACEHOLDER,
            trimmed_reference_section,
        )
        candidate_chat_tokens = _count_chat_tokens(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": candidate_user_prompt},
            ],
            model_name=model_name,
        )
        return trimmed_reference_section, candidate_user_prompt, candidate_chat_tokens

    full_reference_text, full_user_prompt, full_chat_tokens = build_prompt_from_budget(
        total_reference_tokens
    )
    if full_chat_tokens <= prompt_budget_limit:
        return full_reference_text, full_user_prompt

    low = 0
    high = total_reference_tokens
    best_reference_text = ""
    best_user_prompt = user_prompt_template.replace(
        NUMERICAL_REFERENCE_PLACEHOLDER,
        "",
    )
    best_chat_tokens = fixed_prompt_tokens

    while low <= high:
        mid = (low + high) // 2
        candidate_section, candidate_user_prompt, candidate_chat_tokens = build_prompt_from_budget(mid)
        if candidate_chat_tokens <= prompt_budget_limit:
            best_reference_text = candidate_section
            best_user_prompt = candidate_user_prompt
            best_chat_tokens = candidate_chat_tokens
            low = mid + 1
        else:
            high = mid - 1

    if best_reference_text:
        return best_reference_text, best_user_prompt

    fallback_reference_text = NUMERICAL_REFERENCE_TRUNCATION_NOTICE.strip()
    fallback_user_prompt = user_prompt_template.replace(
        NUMERICAL_REFERENCE_PLACEHOLDER,
        fallback_reference_text,
    )
    if best_chat_tokens > prompt_budget_limit:
        return fallback_reference_text, fallback_user_prompt
    return best_reference_text, best_user_prompt


# ------------------------------------------------------------------ single-formation reference context
def _get_nested(d: Dict[str, Any], keys: List[str]) -> Any:
    current = d
    for key in keys:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return None
    return current


def _set_nested(d: Dict[str, Any], keys: List[str], value: Any) -> None:
    current = d
    for key in keys[:-1]:
        if key not in current or not isinstance(current[key], dict):
            current[key] = {}
        current = current[key]
    current[keys[-1]] = value


def filter_nested_dict(data: Dict[str, Any], selected_keys: Optional[List[str]], prefix: str) -> Dict[str, Any]:
    if not selected_keys:
        return data
    filtered: Dict[str, Any] = {}
    for key_path in selected_keys:
        path = key_path[len(prefix) + 1 :] if key_path.startswith(prefix + ".") else key_path
        parts = path.split(".")
        value = _get_nested(data, parts)
        if value is not None:
            _set_nested(filtered, parts, value)
    return filtered if filtered else data


def load_prompt_stats_context(
    prompt_stats_dir: str,
    qa_type_dir: str,
    category: str,
    well_name: str,
    formation_name: str,
) -> List[Dict[str, Any]]:
    prompt_stats_dir = os.fspath(prompt_stats_dir)
    qa_type_dir = str(qa_type_dir or "").strip()
    category = str(category or "").strip()
    well_name = str(well_name or "").strip()
    formation_name = str(formation_name or "").strip()
    if not (prompt_stats_dir and qa_type_dir and category and well_name and formation_name):
        return []

    base_dir = os.path.join(prompt_stats_dir, qa_type_dir, category, well_name, formation_name)
    if not os.path.isdir(base_dir):
        return []

    exact_path = os.path.join(base_dir, f"{formation_name}.json")
    candidates: List[str] = []
    if os.path.exists(exact_path):
        candidates.append(exact_path)
    else:
        prefix = f"{formation_name}_"
        for filename in sorted(os.listdir(base_dir)):
            if filename.startswith(prefix) and filename.endswith(".json"):
                candidates.append(os.path.join(base_dir, filename))

    loaded: List[Dict[str, Any]] = []
    for path in candidates:
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if isinstance(data, list):
                loaded.extend([item for item in data if isinstance(item, dict)])
            elif isinstance(data, dict):
                loaded.append(data)
        except Exception:
            continue
    return loaded


def extract_context_statistics(
    sub_intervals: List[Dict[str, Any]],
    selected_stat_keys: Optional[List[str]] = None,
    selected_analysis_keys: Optional[List[str]] = None,
) -> Dict[str, Any]:
    result = {
        "intervals": [],
        "all_statistics": {},
        "all_analysis_summary": {},
        "formation_info": {},
    }

    for idx, item in enumerate(sub_intervals):
        fi = item.get("formation_info", {})
        ar = item.get("analysis_results", {})
        litho_group = ar.get("lithology_group") or ar.get("lithology group") or ""
        lithology = ar.get("lithology", "")
        top = fi.get("min_depth", 0)
        base = fi.get("max_depth", 0)
        label = litho_group or f"interval_{idx}_{top}_{base}"

        if idx == 0:
            result["formation_info"] = {
                "name": fi.get("name", ""),
                "min_depth": top,
                "max_depth": base,
                "thickness": fi.get("thickness", 0),
            }

        raw_stats = ar.get("statistics", {})
        raw_analysis = ar.get("analysis_summary", {})
        interval_stats = filter_nested_dict(raw_stats, selected_stat_keys, "statistics")
        interval_analysis = filter_nested_dict(raw_analysis, selected_analysis_keys, "analysis_summary")

        entry = {
            "label": label,
            "lithology": lithology,
            "lithology_group": litho_group,
            "depth_top": top,
            "depth_base": base,
            "thickness": fi.get("thickness", 0),
            "statistics": interval_stats,
            "analysis_summary": interval_analysis,
        }
        result["intervals"].append(entry)
        result["all_statistics"][label] = interval_stats
        result["all_analysis_summary"][label] = interval_analysis
    return result


def build_numerical_context_payload(extracted_context: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "formation_info": extracted_context.get("formation_info", {}),
        "intervals": extracted_context.get("intervals", []),
    }


def build_truncated_context(
    prompt_stats_dir: str,
    qa_type_dir: str,
    category: str,
    well_name: str,
    formation_name: str,
    selected_keys: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], str]:
    sub_intervals = load_prompt_stats_context(prompt_stats_dir, qa_type_dir, category, well_name, formation_name)
    if not sub_intervals:
        return {}, ""

    stat_keys = None
    analysis_keys = None
    if isinstance(selected_keys, dict):
        stat_keys = selected_keys.get("statistics") or None
        analysis_keys = selected_keys.get("analysis_summary") or None

    extracted = extract_context_statistics(
        sub_intervals,
        selected_stat_keys=stat_keys,
        selected_analysis_keys=analysis_keys,
    )

    numerical_payload = build_numerical_context_payload(extracted)
    rendered = json.dumps(numerical_payload, ensure_ascii=False, indent=2)
    return extracted, rendered


# ------------------------------------------------------------------ judge call
def call_chat_json(
    client: Any,
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    expected_score_keys: List[str],
    expected_reasoning_keys: List[str],
) -> Tuple[Optional[Dict[str, float]], Dict[str, str], str, bool]:
    try:
        _qwen = "gpt" not in model_name.lower()
        # For the local qwen numerical judge: DISABLE thinking (chat_template_kwargs enable_thinking=False).
        # The serve runs --reasoning-parser qwen3, so a <think> block goes to reasoning_content and only the
        # answer JSON lands in content. On hard QAs the judge over-reasoned, hit the token cap MID-<think>,
        # never closed it -> content=None -> .strip() crashed -> empty Numerical Accuracy (37/343 rows).
        # Scoring numerical accuracy is a numeric comparison, not a task that needs long CoT, so emit the
        # JSON directly. Keep a modest cap; the reference judge has its own settings (judges.REFERENCE_JUDGES).
        _extra = {"max_tokens": 3072, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}} if _qwen else {}
        # welllogbench: optional fixed temperature for the single-formation numerical judge (unset = server default,
        # which is how the published scores were produced).
        if _qwen and os.environ.get("WELLLOGBENCH_NUMERICAL_TEMPERATURE"):
            _extra["temperature"] = float(os.environ["WELLLOGBENCH_NUMERICAL_TEMPERATURE"])
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            **_extra,
        )
        _msg = response.choices[0].message
        # None-content fallback: if content is empty, try reasoning_content so a stray think-only
        # response still yields its JSON instead of crashing.
        content = (_msg.content or getattr(_msg, "reasoning_content", None) or "").strip()
        parsed = extract_json_from_text(content, expected_score_keys + expected_reasoning_keys)
        scores = validate_scores(parsed, expected_score_keys)
        reasoning = safe_reasoning(parsed, expected_reasoning_keys)
        return scores, reasoning, content, scores is None
    except Exception as exc:
        print(f"Judge call failed for model {model_name}: {exc}")
        return None, {k: "" for k in expected_reasoning_keys}, "", True


def evaluate_numerical_accuracy(
    client: Any,
    model_name: str,
    question: str,
    ground_truth: str,
    truncated_context_text: str,
    llm_response: str,
    max_context_tokens: int,
) -> Tuple[Optional[Dict[str, float]], Dict[str, str], str, bool, str]:
    """Single-formation numerical judge: GT + reference context (trimmed to the context budget) vs the answer."""
    system_prompt = NUMERICAL_SINGLE_SYSTEM_PROMPT
    user_prompt_template = render(NUMERICAL_SINGLE_USER_TEMPLATE, question=question, ground_truth=ground_truth,
                                  reference_label="Truncated Reference Context", reference=NUMERICAL_REFERENCE_PLACEHOLDER,
                                  llm_response=llm_response)
    reference_text, user_prompt = fit_reference_text_to_prompt_budget(
        system_prompt=system_prompt,
        user_prompt_template=user_prompt_template,
        reference_text=truncated_context_text or "No truncated context available.",
        model_name=model_name,
        max_context_tokens=max_context_tokens,
    )
    scores, reasoning, raw, is_error = call_chat_json(
        client,
        model_name,
        system_prompt,
        user_prompt,
        NUMERICAL_SCORE_KEYS,
        NUMERICAL_REASONING_KEYS,
    )
    return scores, reasoning, raw, is_error, reference_text
