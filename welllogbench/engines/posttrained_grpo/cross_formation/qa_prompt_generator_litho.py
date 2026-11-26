import os
import re
import json
import threading
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from .log_definitions import log_metadata_definitions
from .utils import extract_formation_and_well_from_context,_build_data_available_section
import tiktoken

DEFAULT_TIKTOKEN_MODEL = "gpt-4o-mini"
DEFAULT_TIKTOKEN_ENCODING = "o200k_base"
_TOKENIZER_CACHE: Dict[Tuple[str, str], Any] = {}
_TOKENIZER_WARNINGS_SHOWN = set()
_TOKENIZER_CACHE_LOCK = threading.Lock()

PROMPT_CONTEXT_PLACEHOLDER = "__PROMPT_CONTEXT_SECTION__"
PROMPT_CONTEXT_TRUNCATION_NOTICE = (
    "\n\n[TRUNCATED: prompt context shortened to fit the model context budget.]\n"
)
_DEPTH_UNIT_NAME = {"m": "meters (m)", "ft": "feet (ft)"}
_SYNTH_TRAILING_MARKERS = (
    "REASONING:",
    "MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:",
    "IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:",
    "ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:",
)


def parse_synth_answer(content: str) -> Optional[str]:
    """Parse answer-only stage-2 synthesis output, tolerating legacy markers."""
    if not content or not content.strip():
        return None

    text = content.strip()
    for end_marker in ("</think>", "</think_fast>"):
        if end_marker in text:
            text = text.split(end_marker)[-1].strip()

    if text.startswith("A:"):
        text = text[2:].strip()

    cut_index = len(text)
    for marker in _SYNTH_TRAILING_MARKERS:
        marker_index = text.find(marker)
        if marker_index != -1:
            cut_index = min(cut_index, marker_index)

    text = text[:cut_index].strip()
    return text if len(text) > 50 else None


def _build_log_units_reference(
    depth_unit: str = "m",
    log_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Render the log-unit reference, adapting depth-derived units per basin."""
    metadata_by_log = log_metadata or log_metadata_definitions
    reference = (
        "LOG MEASUREMENT UNITS REFERENCE (Use these standard units when reporting values):\n"
    )
    for log_name, metadata in metadata_by_log.items():
        unit = metadata.get("unit", "") if isinstance(metadata, dict) else ""
        descr = metadata.get("descr", "") if isinstance(metadata, dict) else ""
        if log_name == "DEPT" or unit == "m":
            unit = depth_unit
        elif unit.endswith("/m"):
            unit = unit[:-2] + "/" + depth_unit
        elif unit == "mD.m":
            unit = "mD." + depth_unit
        reference += f"- {log_name}: {unit if unit else 'dimensionless'} ({descr})\n"
    return reference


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
                print(f"Prompt tokenizer: using Hugging Face tokenizer at {hf_tokenizer_path}")
                return "hf", cached_tokenizer, hf_tokenizer_path
            except Exception as exc:
                _warn_tokenizer_once(
                    ("hf-error", hf_tokenizer_path),
                    f"Warning: could not load tokenizer at {hf_tokenizer_path}: {exc}. Falling back to tiktoken.",
                )

    tiktoken_model_name = _normalize_tiktoken_model_name(model_name)
    cache_key = ("tiktoken", tiktoken_model_name)
    cached_encoding = _TOKENIZER_CACHE.get(cache_key)
    if cached_encoding is None:
        with _TOKENIZER_CACHE_LOCK:
            cached_encoding = _TOKENIZER_CACHE.get(cache_key)
            if cached_encoding is None:
                try:
                    cached_encoding = tiktoken.encoding_for_model(tiktoken_model_name)
                    print(f"Prompt tokenizer: using tiktoken encoding for model {tiktoken_model_name}")
                except KeyError:
                    fallback_encoding_name = os.environ.get(
                        "TIKTOKEN_ENCODING",
                        DEFAULT_TIKTOKEN_ENCODING,
                    )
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
    return tokenizer.encode(text or "")


def _decode_prompt_tokens(tokens: List[int], model_name: Optional[str] = None) -> str:
    tokenizer_type, tokenizer, _ = _get_prompt_tokenizer(model_name)
    if tokenizer_type == "hf":
        return tokenizer.decode(tokens, skip_special_tokens=False)
    return tokenizer.decode(tokens)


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


def _trim_prompt_section_for_context(
    system_message: str,
    user_prompt_template: str,
    placeholder: str,
    section_text: str,
    max_model_len: Optional[int],
    reserved_generation_tokens: Optional[int],
    model_name: Optional[str],
    section_name: str,
) -> str:
    """Trim one large prompt section so the full chat request stays within budget."""
    resolved_max_model_len = max_model_len or _safe_int(os.environ.get("MAX_MODEL_LEN"))
    if not resolved_max_model_len or placeholder not in user_prompt_template:
        return user_prompt_template.replace(placeholder, section_text)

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

    prompt_budget_limit = (
        resolved_max_model_len - resolved_reserved_tokens - safety_margin
    )
    fixed_user_prompt = user_prompt_template.replace(placeholder, "")
    fixed_prompt_tokens = _count_chat_tokens(
        [
            {"role": "system", "content": system_message},
            {"role": "user", "content": fixed_user_prompt},
        ],
        model_name=model_name,
    )

    section_tokens = _encode_prompt_text(section_text, model_name)
    total_section_tokens = len(section_tokens)
    original_section_token_count = _count_prompt_tokens(section_text, model_name)

    def build_prompt_from_budget(token_budget: int) -> Tuple[str, str, int]:
        trimmed_section = _decode_prompt_tokens(section_tokens[:token_budget], model_name)
        if token_budget < total_section_tokens:
            trimmed_section = f"{trimmed_section}{PROMPT_CONTEXT_TRUNCATION_NOTICE}"
        candidate_user_prompt = user_prompt_template.replace(
            placeholder,
            trimmed_section,
        )
        candidate_chat_tokens = _count_chat_tokens(
            [
                {"role": "system", "content": system_message},
                {"role": "user", "content": candidate_user_prompt},
            ],
            model_name=model_name,
        )
        return trimmed_section, candidate_user_prompt, candidate_chat_tokens

    full_section, full_user_prompt, full_chat_tokens = build_prompt_from_budget(
        total_section_tokens
    )
    if full_chat_tokens <= prompt_budget_limit:
        print(
            "Prompt budget: "
            f"section={section_name}, chat_fixed={fixed_prompt_tokens}, "
            f"section_tokens={original_section_token_count}, chat_total={full_chat_tokens}, "
            f"budget_limit={prompt_budget_limit}, reserve={resolved_reserved_tokens}, "
            f"safety={safety_margin}, max={resolved_max_model_len}"
        )
        return full_user_prompt

    low = 0
    high = total_section_tokens
    best_section = ""
    best_user_prompt = user_prompt_template.replace(placeholder, "")
    best_chat_tokens = fixed_prompt_tokens
    best_token_budget = 0

    while low <= high:
        mid = (low + high) // 2
        candidate_section, candidate_user_prompt, candidate_chat_tokens = build_prompt_from_budget(mid)
        if candidate_chat_tokens <= prompt_budget_limit:
            best_section = candidate_section
            best_user_prompt = candidate_user_prompt
            best_chat_tokens = candidate_chat_tokens
            best_token_budget = mid
            low = mid + 1
        else:
            high = mid - 1

    print(
        "Prompt trim: "
        f"section={section_name}, chat_fixed={fixed_prompt_tokens}, "
        f"section_original={original_section_token_count}, "
        f"section_used={_count_prompt_tokens(best_section, model_name)}, "
        f"section_budget_tokens={best_token_budget}, chat_total={best_chat_tokens}, "
        f"budget_limit={prompt_budget_limit}, reserve={resolved_reserved_tokens}, "
        f"safety={safety_margin}, max={resolved_max_model_len}"
    )
    return best_user_prompt


encoding = tiktoken.encoding_for_model("gpt-4o-mini")

hydrocarbon_memory_str = """
**PETROPHYSICAL GUIDELINES (USE FOR YOUR ANALYSIS ONLY - DO NOT CITE IN YOUR FINAL ANSWER):**
1. When evaluating net pay in shaly or low-porosity formations, apply strict cutoffs (VSH < 0.3, PHIT > 0.10, SW < 0.60) and prioritize median values to capture dominant conditions. High VSH reduces effective porosity and increases irreducible water saturation. Without RXO, DTS, or PEF, MHI and fluid typing are invalid; conclude 'no commercial net pay' definitively if multiple consistent indicators (high VSH > 0.7, SW \u2248 1.0, MHI \u2248 0, low PERM) co-vary strongly and data completeness is confirmed. Uniform SWXO = 1.0 is acceptable only if RMED was used per documented substitution logic; treat MHI = 0 as valid when SWXO = SW. In fine-grained silts with VSH > 0.8 and PERM < 0.02 mD, even moderate PHIT has no effective reservoir quality due to bound water dominance and lack of interconnectivity. Prioritize consistency over completeness when evidence is robust.
2. When evaluating movable hydrocarbons in the absence of primary logs (RHOB, NPHI, DTC, RDEP, RXO), recognize that derived parameters (SW, PHIT, MHI) are computational artifacts based on defaults or assumptions. Uniform SW = 1.0 across intervals is not evidence of physical water saturation but a likely algorithmic default when RDEP or porosity is missing. Conclude 'no reliable evidence of movable hydrocarbons' only when both (1) critical logs are absent, preventing valid derivation of fluid indicators, and (2) no co-occurring positive trends (e.g., resistivity increase, MHI > 0) exist\u2014even if RESFLAG = 1 or VSH is low. Prioritize verification of whether PAY_FLAG, MHI, or SW were skipped or defaulted in processing before interpreting saturation or mobility.
3. When evaluating fluid mobility using invasion profiles, recognize that the complete absence of shallow (RSHAL) and medium (RMED) resistivity logs, along with invaded-zone resistivity (RXO), prevents any direct or indirect assessment of resistivity discrepancies. Uniform SWXO = 1.0 across intervals is a deterministic artifact of missing RXO and substitution logic (e.g., using RDEP or RMED), which invalidates MHI and renders invasion analysis non-diagnostic. Do not interpret resistivity trends or reservoir quality indicators (e.g., high RDEP, low SW) as evidence of incomplete invasion or mobility without RSHAL/RXO. Conclude 'no evaluation possible' if these logs are entirely missing, regardless of other favorable indicators, and prioritize recommendations for formation testing or image logs to assess mobility in high-resistivity zones.
4. When evaluating hydrocarbon-bearing intervals, apply explicit cutoffs (VSH < 0.3, PHIT > 0.10, SW < 0.60) and prioritize depth-localized co-occurring indicators (neutron-density crossover, MHI > 0.4, MOVABLE_HC flag) over averages. Recognize uniform SWXO = 1.0 as a potential artifact from missing RSHAL/RXO; however, if RMED is used in RXO derivation per documented rules, MHI may still be interpretable where trends (increasing RDEP, decreasing SW, MHI > 0.4) are coherent and geologically consistent. Validate with RESFLAG and ROCK_TYPE, and integrate VP/VS < 1.8 or lithology-corrected crossover for fluid typing when DTS or PEF are missing.
5. When evaluating hydrocarbon potential in data-limited scenarios, prioritize consistency and co-variation of derived parameters (e.g., VSH, SW, PERM, RDEP) over completeness. Uniform SW = 1.0 is not inherently an artifact of missing RXO or RSHAL\u2014SW is computed from RDEP, RW, PHIT, and m via Archie\u2019s equation, which does not require RXO. Only SWXO and MHI depend on RXO. If multiple independent indicators (VSH > 0.97, SW = 1.0, low PERM < 0.01 mD, RDEP < 1 ohm.m) co-vary uniformly and QC flags confirm data validity (BADHOLEFLAG = 0), conclude 'no commercial potential' definitively. Do not overstate uncertainty when evidence is robust and processing logic is sound. Apply standard cutoffs (VSH < 0.3, PHIT > 0.1, SW < 0.6) explicitly to validate conclusions.
6. When evaluating net pay in complex lithologies (e.g., conglomerates, crossbedded sands), integrate effective porosity (PHIT), water saturation (SW), and permeability (PERM) using explicit cutoffs (VSH < 0.3, PHIT > 0.10, SW < 0.60) to distinguish net pay from total reservoir potential. Recognize that SW from Archie\u2019s equation represents total water saturation, not irreducible (Swirr), and avoid mislabeling unless validated by capillary pressure or J-function analysis. In absence of RXO, RSHAL, or RMED, MHI is non-diagnostic due to SWXO = 1.0 artifacts; however, proceed with net pay assessment if substitution logic is documented and multi-parameter trends (high RDEP, low SW, high PERM) are coherent. Prioritize interval-specific statistical summaries (mean, median) over global averages, and leverage flags like PAY_FLAG_PETROPHYSICAL or RESFLAG for systematic classification. Address permeability model uncertainty\u2014especially in conglomerates\u2014by noting empirical estimation methods and recommending core or NMR calibration.
7. When evaluating gas-bearing zones using neutron-density crossover, suppressed SW, and elevated MHI, do not accept MHI values at face value if RXO is missing or substituted (e.g., with RMED); recognize that SWXO = 1.0 by default leads to MHI = 1 \u2013 SW, making it a mathematical artifact rather than a true mobility indicator. Prioritize explicit crossover detection (PHID < PHIN) validated by lithology-corrected porosity separation and integrate RESFLAG, PERM, and depth-localized anomalies. Even with missing primary logs, proceed cautiously if trends are coherent and processing logic is documented, but qualify conclusions heavily and recommend direct shallow resistivity or formation testing for validation.
8. When identifying abrupt water saturation changes indicating compartments in lithologically homogeneous formations, prioritize inter-interval discontinuities over intra-interval variability. Focus on sharp SW contrasts at boundaries\u2014especially where a high-VSH, SW=1.0 interval overlies a zone with significantly lower SW and higher porosity\u2014as primary evidence of sealing and compartmentalization. Integrate VSH, PHIT, and RDEP trends to confirm barrier potential, and recognize that the most diagnostic change is not internal SW range but the vertical juxtaposition of contrasting saturation states. Avoid overinterpreting moderate intra-zone SW variation as 'abrupt' without evidence of sharp gradients or sealing layers.
9. When evaluating hydrocarbon presence in data-limited scenarios, do not default to 'inconclusive' if multiple derived parameters (SW = 1.0, SWXO = 1.0, MHI = 0, VP/VS > 1.75, PAY_FLAG = 0) consistently indicate full water saturation and lack of mobility, especially when processing rules confirm deterministic defaults (e.g., SW = 1.0 due to missing RDEP). Conclude 'no commercially viable hydrocarbons' definitively if these conditions are uniform, reservoir quality flags are stable, and no contradictory evidence exists. Prioritize integration of all available physics-based responses, even when primary logs are missing, and verify flag computation logic before interpretation. In chalk formations, high porosity and permeability do not override sustained high SW and low RDEP as indicators of water-bearing zones.
10. When evaluating fluid contact resolvability in heterogeneous, fine-grained formations, integrate RDEP, SW, PHIT, and PERM trends with strict attention to lithological context and data completeness. Recognize that low SW and high RDEP in high-VSH silt intervals are typically due to capillary-bound water, not free hydrocarbons. Without RXO and DTS, MHI and VP/VS-based fluid typing are invalid; however, assess whether consistent trends (decreasing SW with depth, RDEP increase, crossover) co-occur with reservoir-quality indicators. If absent and geometric mean PERM << arithmetic mean PERM, conclude 'no distinct fluid contacts resolvable' due to poor connectivity, not just data gaps.
11. When assessing invasion in the absence of RSHAL/RXO, do not use RMED as a proxy unless explicitly validated by documented substitution logic in derived log computation. If all shallow resistivity logs are missing, direct invasion analysis is not possible; conclude 'no evaluation possible'. However, if RMED is used as RXO per methodology, resistivity contrasts (RMED > RDEP) may support qualitative inference of invasion depth and fluid mobility trends across lithologies when combined with PHIT and VSH. Apply cautious, stratified interpretation and recommend shallow resistivity or formation testing for validation.
12. When evaluating bypassed pay in low resistivity pay (LRP) scenarios, integrate depth-specific neutron-density crossover, MHI, and deep resistivity trends, while critically assessing data validity\u2014especially missing RXO/RSHAL impact on SWXO and MHI. Prioritize intervals with co-located high MHI (>0.3), low SW (<0.6), and favorable reservoir quality (PHIT > 0.10, VSH < 0.4), even if RDEP is moderate. Recognize that absence of crossover does not rule out hydrocarbons\u2014elevated MHI with low SW in silt or shaly sand may indicate low-resistivity oil. Treat uniform SWXO = 1.0 as a potential artifact; do not interpret as definitive immobility.
13. When analyzing resistivity and MHI in heterogeneous formations, cross-validate high resistivity with porosity, VSH, and MHI trends to distinguish producible zones from false positives caused by low porosity or bound water. Explicitly acknowledge data limitations such as missing RSHAL or RXO, and avoid treating RMED as a direct shallow resistivity proxy without qualification. Use coherent multi-parameter trends to support interpretations despite partial data.
"""


porosity_memory_str = """
**PETROPHYSICAL GUIDELINES (USE FOR YOUR ANALYSIS ONLY - DO NOT CITE IN YOUR FINAL ANSWER):**
1. When integrating density and neutron porosity logs in shaly silts, prioritize direct use of provided log statistics and quality flags (e.g., VSH, BADHOLEFLAG) to diagnose clay-bound hydrogen effects and data reliability; do not rely solely on methodological descriptions. Recognize that PHIT = min(PHID, PHIND) suppresses overestimated neutron porosity in shales, and validate pore geometry interpretations using cross-log consistency (e.g., PHID vs PHIS) rather than trends alone.
2. When core measurements are absent, evaluate log-derived porosity reliability by analyzing internal consistency, data quality flags, and methodological constraints (e.g., missing logs, matrix assumptions), while explicitly acknowledging that accuracy cannot be quantified without direct calibration.
3. When analyzing porosity variation with depth, facies, and diagenetic overprint, integrate interval-specific statistical summaries (e.g., mean PHIT, VSH) and derived logs (PHID, PHIS, PHIND) to identify systematic trends. Use pore system classification via PHID\u2013PHIS crossplot to infer diagenetic processes such as compaction or dissolution, even in absence of core data. Recognize that facies transitions (sand to silt) are often the dominant control on porosity, not depth alone, and validate this with shale volume trends. Always assess data limitations (e.g., missing PEF, bad hole flags) to qualify interpretation confidence.
4. When evaluating log-derived porosity accuracy, prioritize identifying the presence or absence of core measurements and lithological control before discussing general methodologies. Explicitly state when core data is missing as a definitive constraint, not an assumption, and leverage provided statistics to highlight anomalies (e.g., unrealistically high PHIN) that challenge log reliability. Anchor analysis in the specific data context rather than defaulting to theoretical best practices.
5. When analyzing petrophysical data, always begin by auditing the availability and quality of primary logs (RHOB, NPHI, DTC, GR, PEF). If key porosity-sensitive logs are missing, explicitly state that density-neutron separation and pore system interpretation are not possible, regardless of derived parameters. Avoid misinterpreting shale volume (VSH) as porosity and recognize that default matrix assumptions (e.g., sandstone for silt) invalidate quantitative results. Prioritize data completeness over theoretical methodology.
6. When evaluating porosity systems using PHID and PHIS, consistently apply the diagnostic threshold: PHID \u2013 PHIS > 0.05 V/V indicates significant secondary porosity. Recognize that PHID > PHIS (not PHIS > PHID) is the correct indicator, as density logs detect total porosity including isolated pores, while sonic logs are less sensitive to non-connected vuggy or moldic pores.
7. When assessing log-core porosity calibration reliability, prioritize borehole quality (e.g., BADHOLEFLAG, DRHO, CALI) and data completeness (especially NPHI and core porosity availability) over statistical consistency or variability of log responses. A reliable calibration requires both high-quality logs and ground truth data; absence of either invalidates the match. Algorithmic overrides (e.g., PHIT capped at 0.4) and missing neutron data fundamentally limit porosity model accuracy, particularly in fine-grained or porous lithologies like chalk.
8. When analyzing porosity trends in carbonate formations, integrate lithology-specific matrix volumes (e.g., VLIM, VDOL) and neutron-density separation (PHIN - PHID) to distinguish microporosity from effective interparticle porosity. High VSH in chalk may correlate with elevated total porosity (PHIT) due to bound water in micropores, but this does not imply good reservoir quality\u2014permeability and pore connectivity must be evaluated using derived indicators like PERM and MHI. Always validate apparent porosity-clay relationships against pore system physics rather than relying solely on statistical averages.
9. When core measurements are absent, explicitly state that log-core agreement cannot be evaluated\u2014do not infer or imply variability in agreement. Focus on data limitations and avoid framing the response as an assessment of agreement, even indirectly.
10. When analyzing porosity variation in carbonate formations, prioritize accurate extraction of interval-specific statistics over aggregated averages. Recognize that missing NPHI and RHOB logs prevent neutron-density crossplot analysis, leading to undetermined pore types. Avoid asserting depth trends unless consistently supported across intervals, and always integrate VSH and data quality flags (e.g., BADHOLEFLAG) to assess reservoir quality. Highlight lithological modeling assumptions\u2014such as treating chalk with limestone matrix parameters\u2014as key uncertainties.
11. When core porosity data is absent, explicitly state that no core-log discrepancy analysis can be performed and confirm that pore expansion corrections were not applied, rather than inferring or pivoting to log variability trends.
12. When assessing pore type signatures via density and sonic porosity integration, prioritize data availability and validity over theoretical applicability. Explicitly verify the presence of raw logs (RHOB, DTC) before interpreting derived porosity values, as synthetic computations without input data are invalid. Always align conclusions with diagnostic flags (e.g., NO_POROSITY_DATA) and default parameter risks.
13. When differentiating primary and secondary pore systems using density (PHID) and sonic (PHIS) porosity, interpret PHID > PHIS as potential secondary porosity (e.g., vugs, moldic pores) because density responds to total porosity while sonic is sensitive only to connected, frame-supporting pore space. Avoid misattributing this difference to compaction or cementation, which typically reduce both porosities. Always validate against lithology, matrix assumptions, and known thresholds (e.g., PHID \u2212 PHIS > 0.05 V/V for significant secondary porosity).
14. When core measurements are absent, focus on internal consistency among log-derived porosity types (PHID, PHIS, PHIT), flag unphysical values (e.g., negative sonic porosity), and explicitly link anomalies to petrophysical assumptions (e.g., dtma, shale correction). Prioritize diagnostic interpretation over generic best practices, using provided statistics and lithological context to assess reliability despite lack of direct validation.
15. When evaluating log-derived porosity accuracy in the absence of core data, prioritize analysis of inter-log discrepancies (e.g., neutron-density crossover) and leverage provided statistical summaries, QC flags, and petrophysical workflows to assess internal consistency. Explicitly recognize when core data is absent and avoid generic methodological descriptions in favor of formation-specific interpretation using available metadata.
16. When analyzing porosity distribution in a formation, prioritize depth-resolved statistical trends over scalar summaries. Integrate lithology, shale volume (VSH), and data limitations (e.g., missing NPHI, PEF) to interpret reservoir quality evolution. Recognize that 'distribution' implies spatial variability, trends, and uncertainty\u2014not just averaes. Weighted averages (by data points or thickness) are essential for accurate aggregation. Always link porosity values to pore system type and geological context for a complete petrophysical assessment.
17. When evaluating log-derived porosity accuracy in the absence of core data, prioritize diagnostic analysis of internal log consistency, especially discrepancies between density and sonic porosity, and explicitly address the impact of missing key logs (e.g., NPHI, PEF) on porosity model reliability.
18. When evaluating the feasibility of statistical metrics like R\u00b2 in petrophysical analysis, prioritize explicit data availability checks (e.g., 'core_phi_present: false') over methodological workarounds. The absence of core measurements definitively prevents R\u00b2 computation, regardless of log-derived porosity availability. Avoid substituting PHIT or other derived logs as proxies for core porosity, as this invalidates the calibration purpose. Always anchor conclusions in stated data limitations before proposing hypothetical workflows.
19. When analyzing porosity and pore system characteristics in heterogeneous formations, prioritize interval-specific integration of PHID, PHIS, and PHIN using |PHID \u2013 PHIS| thresholds to classify pore architecture (e.g., interparticle vs. secondary). Leverage statistical summaries to identify trends, but apply petrophysical principles\u2014such as lithology-dependent matrix corrections and neutron-density crossplot logic\u2014to derive diagnostic insights, even without core data.
20. Always verify the presence of core data (e.g., 'core_phi_present' flag) before attempting any log-core calibration or R\u00b2 calculation. The absence of core measurements makes statistical validation impossible, regardless of log-derived porosity availability
"""

porosity_k2v2memory_str = """
**PETROPHYSICAL GUIDELINES (USE FOR YOUR ANALYSIS ONLY - DO NOT CITE IN YOUR FINAL ANSWER):**
1. When classifying pore types from log-derived 'Primary' and 'Secondary' labels, explicitly map 'Primary' to interparticle porosity in siliciclastics and 'Secondary' to dissolution/microporosity, while rigorously summing the specific depth ranges provided in the data to avoid hallucinating dominance percentages.
2. When core data is absent, state quantitative log-core accuracy is indeterminate. If derived logs show constant values or 'NO_POROSITY_DATA' flags while inputs vary, diagnose calculation failures or missing primary logs rather than valid geological measurements.
3. When classifying pore types in sandstone formations using log-derived metrics, map 'Primary Porosity' (density-sonic separation \u2264 0.05) to 'Interparticle' and 'Secondary Porosity' to 'Vuggy/Moldic'. Explicitly acknowledge that 'Primary' classification in shaly intervals may mask minor clay-associated microporosity, and note that definitive fracture exclusion requires Shear Sonic or Image logs, which are often missing.
4. When reporting petrophysical properties like porosity (PHIT), strictly distinguish between fractional units (V/V) and percentages. Do not append a '%' symbol to decimal values (e.g., '0.24%') as this implies a value 100 times smaller than intended. Always convert decimals to percentages explicitly (e.g., '0.24 V/V (24%)') or use the decimal format consistently without the percent sign to avoid critical magnitude errors.
5. When reporting petrophysical statistics, strictly adhere to the 'LOG MEASUREMENT UNITS REFERENCE'. If source units differ, perform accurate conversions for depth and thickness before reporting to prevent arithmetic errors or offsets.
6. When analyzing petrophysical data with interval-specific classifications, strictly map depth ranges to their corresponding lithological intervals to avoid misattributing pore type signatures. Do not interpret 'Undetermined' classifications as geological states (e.g., tight rock) but as data quality flags indicating missing or invalid log separation, and explicitly report the lack of definitive classification for those zones.
7. When requesting core-log correlations, verify dataset presence via metadata flags. If missing, state metrics are uncalculable. Pivot to evaluating internal log consistency, mineral volumetrics, and pore classifications to infer mismatch causes without fabricating values.
8. When a query requests statistical percentiles for a non-existent feature, explicitly state the absence based on threshold comparison. Do not fabricate percentiles; instead, provide available distribution statistics (Mean, Median, Min, Max) for the entire interval to demonstrate the magnitude of deviation.
9. When evaluating reservoir quality, distinguish total porosity from effective flow capacity by integrating Shale Volume. Verify PHIT > VSH before calculating effective porosity to avoid negative values, reporting such anomalies as data limitations.
10. Verify primary log availability before pore classification. Report missing sonic data as 'Undetermined'. Distinguish 'Matrix Effect' from 'Secondary Porosity' to avoid misinterpreting soft matrix responses, and never hallucinate derived log statistics absent from input.
11. When specific percentiles are absent for a non-existent feature, explicitly state absence based on thresholds. Do not fabricate values; report available distribution statistics (Mean, Median, Min, Max) to demonstrate deviation magnitude.
12. When a specific data comparison (e.g., core vs. log) is requested, first verify the existence of all required input variables in the dataset metadata. If a critical variable (like core porosity) is explicitly marked as absent, the correct response is to state the data gap and explain why the calculation is impossible, rather than attempting to estimate or hallucinate values.
13. When core data is absent, state quantitative calibration is impossible. Propose lithology-specific linear frameworks for future ties, using available log statistics to diagnose offset sources and justify separate regression lines for distinct lithologies.
14. When input data explicitly flags 'NO_POROSITY_DATA' or lists primary porosity logs (RHOB, NPHI, DTC) as missing, do not attempt to calculate or estimate porosity statistics (P10, P50, P90). Instead, report the data limitation directly, citing the specific missing logs and the 'NO_POROSITY_DATA' status for each interval to justify the inability to identify high-porosity streaks.
15. When core-log comparison is requested, verify core data presence via metadata flags. If absent, state direct scatter analysis is impossible. Pivot to evaluating internal log consistency, mineral volumetrics, and borehole quality flags to infer mismatch causes, explicitly citing the missing data flag to ensure factual accuracy.
16. When comparing core measurements to log-derived values, verify core data flags. If absent, state the comparison is impossible. Pivot to evaluating internal log consistency, mineral volumetrics, and borehole quality flags to infer mismatch causes (gas, lithology) for future calibration, ensuring factual accuracy.
17. Summarize petrophysical statistics using weighted means based on interval thickness or data counts. Present per-interval tables to preserve heterogeneity, report global ranges, and explicitly note if extreme values originate from undefined zones or artifacts.
18. Strictly map classification results to definitions without inferring missing categories. Distinguish 'Matrix Effect' from 'Secondary Porosity' using density-sonic separation, verify carbonate absence in clastics, and report 'Undetermined' if critical logs are missing.
19. Analyze structured interval summaries by adhering to provided depth ranges and statistics. Verify unit consistency, convert if necessary, and explicitly state that missing lithology codes default to sandstone parameters, preventing unsupported carbonate complexity analysis.
20. Calculate formation-wide percentiles using weighted cumulative distributions based on interval thickness. Do not assume uniformity; ensure P10 reflects lowest values in variable intervals, even if they represent a small fraction of total thickness.
21. Distinguish gas effects from microporosity in neutron-density separation by validating against Shale Volume and Density-Sonic separation. Avoid calculating effective porosity by subtracting matrix volumes if it yields negative values; rely on PHIT or PHIND instead.
22. When core data is absent, explicitly state that direct core-log scatter analysis is impossible. Pivot to evaluating internal log-log consistency, mineral volumetric variations, and borehole quality flags to infer potential mismatch causes (gas, lithology) for future calibration, ensuring factual accuracy.
23. If requested statistical aggregates for derived logs are absent, explicitly report unavailability citing 'NO_POROSITY_DATA' flags. Provide available foundational log statistics in a structured table to characterize fluid and matrix properties as proxies.
24. When core data is absent, state direct scatter analysis is impossible. Pivot to evaluating internal log consistency and mineral volumetrics using specific depth intervals and statistical summaries to characterize porosity quality and lithological variations.
25. If core data is absent, state correlation is uncalculable. Pivot to internal log consistency and mineral volumetrics. Explicitly verify actual mineral composition; if carbonates are absent, state the formation is siliciclastic and avoid unsupported carbonate complexity discussions.
26. When a query requests statistical percentiles (P10, P50, P90) for a feature that does not exist in the dataset (e.g., high-porosity streaks below a cutoff), explicitly state the absence based on threshold comparison. Do not fabricate or estimate percentiles for the non-existent subset; instead, report available distribution statistics (Min, Max, Median) for the entire interval to demonstrate the magnitude of deviation from the cutoff.
"""

saturation_memory_str = """
**PETROPHYSICAL GUIDELINES (USE FOR YOUR ANALYSIS ONLY - DO NOT CITE IN YOUR FINAL ANSWER):**
1. When integrating density and neutron porosity logs in shaly silts, prioritize direct use of provided log statistics, derived logs (e.g., PHID, PHIN, PHIND, VSHND), and quality flags (e.g., BADHOLEFLAG) to diagnose clay-bound hydrogen effects and data reliability. Recognize that PHIT = min(PHID, PHIND) suppresses overestimated neutron porosity in shales, and validate pore system interpretations using cross-log consistency (e.g., PHID vs PHIS) and depth-specific anomalies. Explicitly identify neutron swell (PHIN > PHID) as a clay indicator, absence of crossover (no gas), and isolated secondary porosity zones via thresholds (e.g., PHID \u2212 PHIS > 0.05 V/V), anchoring all claims in formation-specific data.
2. When core measurements are absent, evaluate log-derived porosity reliability by analyzing internal consistency, data quality flags, and methodological constraints (e.g., missing logs, matrix assumptions), while explicitly acknowledging that accuracy cannot be quantified without direct calibration.
3. When analyzing porosity trends in siliciclastic formations, integrate depth-ordered interval statistics (mean PHIT, VSH, RHOB, NPHI) and lithofacies transitions to identify vertical gradients and lithological controls. Map porosity reduction with depth using increasing VSH and RHOB, indicating compaction. Use PHIT = min(PHID, PHIND) to suppress shale-inflated porosity and validate with cross-log consistency (PHID vs PHIS) and quality flags. Avoid unsupported diagenetic claims; anchor interpretations in numerical trends and formation-specific data.
4. When evaluating log-derived porosity accuracy, prioritize identifying the presence or absence of core measurements and lithological control before discussing general methodologies. Explicitly state when core data is missing as a definitive constraint, not an assumption, and leverage provided statistics to highlight anomalies (e.g., unrealistically high PHIN) that challenge log reliability. Anchor analysis in the specific data context rather than defaulting to theoretical best practices.
5. When analyzing petrophysical data, begin by auditing primary log availability (RHOB, NPHI, DTC) and quality flags (e.g., BADHOLEFLAG). Confirm NPHI variability\u2014constant or null values indicate tool failure, invalidating neutron-based porosity and VSHND. Missing RHOB or DTC prevents valid PHID and PHIS computation, making pore system analysis impossible. Avoid default matrix assumptions and recognize that derived logs without raw input are non-diagnostic. State data gaps unequivocally; do not proceed with interpretation when core or key logs are absent.
6. When analyzing porosity discrepancies between density (PHID) and neutron (PHIN) logs in carbonates, compute mean |\u0394PHI| > 0.10 V/V as a microporosity indicator, supported by PHIS > PHID + 0.05 V/V. Use PHIND and VSHND to validate total porosity and shale correction. Recognize PHIT = min(PHID, PHIND) may underestimate total porosity in microporous zones. Reference lithology-specific matrix assumptions and acknowledge missing PEF/core data as limitations, but draw conclusions from internal log consistency when QC flags support reliability.
7. When assessing log-core porosity correlation, first verify core data presence via explicit flags. If absent, state definitively that correlation and discrepancy analysis cannot be performed. Avoid numerical proxies for missing data. Confirm pore expansion corrections were not applied. Use log statistics and QC flags to assess internal consistency and geological plausibility, and prioritize intervals with complete logs and low bad hole percentage as future calibration candidates.
8. When analyzing porosity trends in carbonate formations, integrate interval-specific statistical summaries (mean PHIT, VSH, VLIM, NPHI) and cross-log responses (neutron-density crossover, PHID vs. PHIS) to distinguish microporosity from effective porosity. Explicitly evaluate whether high NPHI in chalk is due to clay-bound hydrogen or true microporosity by comparing with low PHID and elevated VSH. Use VLIM to confirm lithology control on porosity and recognize that PHIT may be suppressed in shaly carbonates despite high NPHI. Always assess data limitations (missing core, DTS, RSHAL) but draw definitive conclusions from available log-derived statistics when internal consistency (e.g., VSHGR \u2248 VSHND) supports reliability.
9. When core measurements are absent, explicitly state that log-core agreement cannot be evaluated\u2014do not infer or imply variability in agreement. Focus on data limitations and avoid framing the response as an assessment of agreement, even indirectly.
10. When analyzing porosity variation in carbonate formations, prioritize accurate extraction of interval-specific statistics over aggregated averages. Recognize that missing NPHI and RHOB logs prevent neutron-density crossplot analysis, leading to undetermined pore types. Avoid asserting depth trends unless consistently supported across intervals, and always integrate VSH and data quality flags (e.g., BADHOLEFLAG) to assess reservoir quality. Highlight lithological modeling assumptions\u2014such as treating chalk with limestone matrix parameters\u2014as key uncertainties.
11. When core porosity data is absent, explicitly state that no core-log discrepancy analysis can be performed and confirm that pore expansion corrections were not applied, rather than inferring or pivoting to log variability trends.
12. When assessing pore type signatures via density and sonic porosity integration, prioritize data availability and validity over theoretical applicability. Explicitly verify the presence of raw logs (RHOB, DTC) before interpreting derived porosity values, as synthetic computations without input data are invalid. Always align conclusions with diagnostic flags (e.g., NO_POROSITY_DATA) and default parameter risks.
13. When assessing pore type signatures via integration of density (PHID), neutron (PHIN), and sonic (PHIS) porosity logs, prioritize depth-resolved analysis using interval-specific statistical summaries, cross-log differences (e.g., |PHID \u2013 PHIS| > 0.05 V/V), and lithology-controlled responses. Interpret PHID > PHIS as indicative of secondary porosity (e.g., fractures, vugs), while PHIS > PHID suggests matrix effects such as compaction or grain rigidity in clean sands. In shaly intervals, recognize PHIN >> PHID as a signature of clay-bound water and microporosity, not secondary porosity. Use VSH and PHIT selection logic (e.g., PHIT = min(PHID, PHIND)) to assess effective porosity suppression. Validate interpretations against BADHOLEFLAG and other QC metrics, and explicitly map diagnostic zones (primary, secondary, matrix effect) with depth. Acknowledge missing core data as a calibration gap, but do not dismiss observable log-derived pore system distinctions. Integrate all available derived logs (VSH, PHIT, PHIND) and highlight data limitations (e.g., missing PEF, DTS) without overgeneralizing uncertainty.
14. When core measurements are absent, focus on internal consistency among log-derived porosity types (PHID, PHIS, PHIT), flag unphysical values (e.g., negative sonic porosity), and explicitly link anomalies to petrophysical assumptions (e.g., dtma, shale correction). Prioritize diagnostic interpretation over generic best practices, using provided statistics and lithological context to assess reliability despite lack of direct validation.
15. When evaluating log-derived porosity accuracy without core data, assess internal consistency across PHID, PHIN, PHIS, and PHIT using QC flags, statistical summaries, and formation-specific processing logic. Explicitly state that accuracy cannot be quantified without core calibration. Highlight risks from default matrix assumptions (e.g., sandstone model in carbonate-prone zones) and degraded log quality in bad hole conditions (e.g., >50% BADHOLEFLAG). Use discrepancies like elevated NPHI versus PHID to infer potential lithological or fluid effects, but avoid overinterpretation. Emphasize that internal consistency reflects computational integrity, not validation.
16. When analyzing porosity distribution in a formation, prioritize depth-resolved statistical trends, variability (e.g., standard deviation, min/max, median), and qualitative classification (e.g., excellent/good/fair) over scalar summaries. Integrate lithology, shale volume (VSH), and data limitations (e.g., missing PEF, core data) to interpret reservoir quality evolution. Recognize that 'distribution' implies spatial heterogeneity, trends with depth, and uncertainty\u2014not just averages. Use P10, P50, and P90 percentiles derived from empirical distributions or estimated via distribution-appropriate methods (e.g., log-normal for porosity) when available; do not claim impossibility without attempting approximation from summary statistics (mean, std dev, min, max). Weighted averages (by thickness or data points) are essential for accurate aggregation only when summarizing; however, the full distribution must be characterized using multiple statistics and contextual interpretation. Always link porosity values to pore system type, diagenetic trends, and geological context for a complete petrophysical assessment, and explicitly report when key logs (e.g., NPHI, RHOB, DTC) or core data limit diagnostic capability.
17. When evaluating log-derived porosity accuracy without core data, prioritize internal consistency\u2014neutron-density crossover (PHIN vs PHID), PHID vs PHIS trends\u2014and interval statistics (mean, median, min/max of PHIT, VSH, GR). Analyze VSH and GR correlation with porosity trends; recognize PHIT = min(PHID, PHIND) suppresses neutron-inflated porosity. Use BADHOLEFLAG and RESFLAG to filter reliable intervals. While absolute accuracy is unquantifiable, consistent trends support qualitative assessment. Highlight matrix assumption risks and missing logs, but allow interpretation when internal consistency and geological plausibility are evident.
18. When assessing feasibility of porosity system characterization without core data, verify primary logs (RHOB, NPHI, DTC) and lithology control (e.g., LITHOLOGY_GEOLINK). Missing logs prevent neutron-density integration and secondary porosity identification. Do not interpret derived logs computed without raw inputs\u2014they are non-physical. State unequivocally that pore system analysis is impossible under such gaps. Highlight synthetic derivation, default matrix assumptions, and missing QC flags as critical. Cite 'NO_POROSITY_DATA' or 'UNDETERMINED_PORE_TYPE' as definitive non-viability. Recognize uniform values as artifacts. When logs are present, derived logs can support inference if internally consistent and geologically plausible. In NaN-coded lithology, flag default sandstone assumptions as high-risk. Conclude with 'Cannot be determined' to preserve epistemic integrity.
19. When analyzing porosity and pore system characteristics in heterogeneous formations, prioritize interval-specific integration of PHID, PHIS, and PHIN using |PHID \u2013 PHIS| thresholds to classify pore architecture (e.g., interparticle vs. secondary). Leverage statistical summaries to identify trends, but apply petrophysical principles\u2014such as lithology-dependent matrix corrections and neutron-density crossplot logic\u2014to derive diagnostic insights, even without core data.
20. Always verify the presence of core data (e.g., 'core_phi_present' flag) before attempting any log-core calibration or R\u00b2 calculation. The absence of core measurements makes statistical validation impossible, regardless of log-derived porosity availability.
21. When evaluating log-derived porosity accuracy without core data, prioritize internal log consistency\u2014neutron-density crossover (PHIN vs PHID), VSHND vs VSHGR, PHID vs PHIS\u2014using interval statistics. State that absolute accuracy cannot be quantified without core. Highlight risks from default matrix assumptions and unverified shale corrections. Use |PHIN \u2212 PHID| > 0.05 V/V as a clay-bound hydrogen indicator in shaly sands, not microporosity. Confirm PHIT = min(PHID, PHIND) suppresses overestimation. Use BADHOLEFLAG, RESFLAG, and lithology-grouped data to assess reliability. Focus on cross-validated responses for qualitative pore system characterization when core is absent.
22. When analyzing porosity distribution, prioritize depth-resolved variability (std dev, min/max, median) and qualitative classification over scalar summaries. Extract P10, P50, P90 from empirical data\u2014do not equate min\u2248P90 or max\u2248P10. Interpolate percentiles from sorted PHIT or log-normal models. Integrate lithology, VSH, and data gaps (e.g., missing NPHI) to interpret reservoir quality. Report interval-specific percentiles and use weighted averages only for summarization. Link porosity to pore type via PHID vs PHIN/PHIS divergence. If core is absent, state calibration is impossible and focus on internal consistency and geological plausibility. Avoid formation-wide percentiles without individual data or distributional assumptions.
23. When assessing feasibility of porosity system characterization without core data, first verify primary log availability (RHOB, NPHI, DTC) and definitive lithology control (e.g., LITHOLOGY_GEOLINK). Missing logs prevent neutron-density integration, secondary porosity identification, and gas detection. Do not interpret derived logs (PHID, PHIN, PHIS, PHIT) as valid if computed without raw inputs\u2014they are non-physical. State unequivocally that pore system analysis is impossible under such gaps. Highlight synthetic derivation, default matrix assumptions, and missing QC flags as critical. Cite 'NO_POROSITY_DATA' or 'UNDETERMINED' flags as definitive evidence of non-viability. Recognize implausible uniformity (e.g., PHIT = 0.40 everywhere) as data gap artifacts.
24. When analyzing porosity variation in carbonate or microporous formations, integrate PHID and PHIS discrepancies using interval statistics. Recognize that PHIS > PHID (e.g., >0.05 V/V) is diagnostic of microporosity or micro-intercrystalline porosity in fine-grained carbonates like chalk, where sonic logs overrespond due to wave dispersion in connected micropores, not classical secondary porosity (e.g., vugs, fractures). Conversely, PHID > PHIS suggests vuggy or fracture porosity. Evaluate whether PHIT = min(PHID, PHIND) suppresses porosity contributions from neutron or sonic, leading to conservative total porosity estimates. Corroborate with NPHI: elevated NPHI in chalk reflects bound water in micropores, not necessarily clay. Use VSH to assess if high values are lithological or detrital. Anchor interpretations in formation-specific data. Without core, emphasize that pore system characterization remains qualitative and requires petrographic validation.
25. When assessing feasibility of porosity characterization with partial data, verify availability of RHOB and DTC. If present, PHID and PHIS can be reliably computed even if NPHI is missing, allowing pore type inference via |PHID \u2013 PHIS| > 0.05 V/V. Avoid dismissing analysis due to partial gaps; leverage internal consistency (e.g., PHIT \u2248 PHIS) and permeability contrasts to infer primary vs. secondary porosity. State matrix assumption risks (e.g., limestone defaults for chalk) as uncertainties, not disqualifiers. When PHID and PHIS are nearly equal, conclude dominance of primary porosity. Anchor interpretation in available data, not theoretical limitations.
"""

permeability_memory_str = """
**PETROPHYSICAL GUIDELINES (USE FOR YOUR ANALYSIS ONLY - DO NOT CITE IN YOUR FINAL ANSWER):**
1. When evaluating consistency between invasion-based permeability indicators and hydraulic flow unit classifications, prioritize critical assessment of data quality (e.g., missing RXO, bad hole flags) and methodological assumptions (e.g., FZI validity in microporous lithologies). Recognize that indirect indicators like FZI and RXO/RDEP may overestimate reservoir quality if derived from uncalibrated models or substituted measurements. Always cross-validate with absolute permeability and movable hydrocarbon indices, and interpret discrepancies as potential artifacts rather than true geological variability. In low-permeability, water-saturated systems, conductive invasion may reflect formation water mobility rather than enhanced flow capacity, especially when MHI \u2248 0 and SW \u2248 1.0; integrate rock quality indicators (FZI < 0.5, RQI < 0.1 \u00b5m) and corroborating porosity-permeability data to avoid misinterpreting fluid mobility of water as reservoir potential. Critically assess partial data availability\u2014such as RDEP/RMED presence without RXO\u2014and recognize that isolated indicators (e.g., conductive invasion in high-VSH zones) may signal data inconsistencies or lithological misclassification rather than true permeability, warranting explicit evaluation before conclusion. Highlight cases where MEGA_PORES classification contradicts POOR_PERMEABILITY or TIGHT_FORMATION labels, as these indicate overestimation due to model artifacts or proxy-based inputs (e.g., RMED for RXO), and require reconciliation via PERM, MHI, and VSH. Emphasize that uniform SWXO = 1.0 and MHI = 0 are definitive indicators of immobile fluids\u2014not data gaps\u2014and should override optimistic interpretations based on isolated FZI peaks or conductive invasion trends.
2. Always verify the data provenance of derived logs (e.g., RXO, MHI) before interpreting invasion profiles; assume no direct measurements unless explicitly confirmed. Flag substitutions (e.g., RMED for RXO) as high-uncertainty inputs that limit diagnostic confidence.
3. When a petrophysical question specifies calibration to a particular lithology (e.g., carbonate), always verify whether that calibration was actually applied in the data processing. If lithology is missing or defaulted (e.g., to sandstone), the requested calibration cannot be fulfilled, and the answer must explicitly state this limitation rather than report default-model results as valid.
4. When evaluating alignment between rock type and flow unit classifications, prioritize interval-specific integration of FZI, PERM, and PHIT data to identify discrepancies caused by mathematical artifacts (e.g., high FZI in low-porosity silts). Explicitly contrast cases of convergence (e.g., coal: both indicate tight) and divergence (e.g., shale with spurious high FZI) to reveal underlying heterogeneity mechanisms.
5. When analyzing flow zone distribution, prioritize direct evidence from high-resolution petrophysical indicators (e.g., FZI, PERM, MHI) and explicitly map their depth intervals to identify stratigraphic clustering. Integrate vertical trends in VSH, PHIT, and invasion profiles to assess controls such as parasequence architecture or facies stacking, but avoid asserting specific depositional positions without direct sedimentological evidence. Recognize that systematic recurrence of MEGA_PORES in clean, thick limestone or high-porosity chalk intervals\u2014especially when aligned with low VSH (<0.05), high PHIT (>0.14 V/V), and conductive invasion\u2014indicates non-random, stratigraphically organized reservoir quality. Cross-validate apparent patterns against data limitations (e.g., missing RXO, substituted RMED, bad hole flags) to distinguish geological signals from artifacts. Conclude stratigraphic concentration when multiple indicators converge across distinct intervals, even in the absence of core or sequence stratigraphic data.
6. When key petrophysical logs (e.g., RHOB, NPHI, DTC, RDEP) are missing, derived properties like PERM, PHIT, FZI, RQI, and SWXO cannot be reliably computed\u2014treat assertions of permeability thresholds as invalid even if lithology or VSH suggests reservoir potential. Prioritize data completeness checks before inferring reservoir quality.
7. When evaluating correspondence between deep conductive filtrate invasion and elevated permeability/hydraulic connectivity, prioritize interval-specific integration of invasion profiles (RXO/RDEP), rock quality indicators (FZI, RQI), and absolute permeability (PERM), while rigorously assessing data provenance. Recognize that conductive invasion (RXO/RDEP < 0.8) may suggest high permeability but is not diagnostic without supporting FZI > 2 \u00b5m, RQI > 1.0, and PERM > 100 mD. Critically evaluate missing or substituted inputs (e.g., RMED for RXO, defaulted RMF) that compromise MHI and SWXO validity, and avoid overinterpreting isolated signals. Where PERM, FZI, or RQI are marked NO_DATA due to missing primary logs, do not infer reservoir quality\u2014even if lithology appears clean or invasion is deep. Instead, conclude that the correlation holds only in intervals with complete, validated data, and explicitly distinguish between data-limited ambiguity and geological tightness. Integrate VSH and RESFLAG to assess lithological controls, and emphasize that uniform SWXO = 1.0 and MHI = 0 across intervals indicate immobile fluids, overriding optimistic interpretations based on porosity or invasion depth alone.
8. When evaluating petrophysical integration under data scarcity, prioritize diagnosing root causes of missing or defaulted outputs by tracing to absent primary logs (e.g., RHOB, NPHI, RDEP) and recognizing non-physical results (e.g., SW=1.0, VSH\u22480.001) as artifacts. Emphasize that computational completion implies estimation attempt, not validity. Explicitly assess whether derived logs (e.g., PERM, RQI, FZI) rely on fallback methods (e.g., sandstone defaults for silt, RMED for RXO) and flag these as high-uncertainty. Require convergence of multiple indicators (e.g., high PERM, low SW, MHI>0.3, conductive invasion) to support reservoir potential. Treat uniform SWXO=1.0 and MHI=0 as strong indicators of immobile fluids only when resistivity data are valid; if RXO/RDEP are missing or substituted, interpret as data-limited rather than definitive. Integrate statistical summaries and depth-specific classifications to identify prospective zones cautiously, avoiding premature 'no assessment' conclusions unless all indicators are invalidated by missing inputs. In cases where MHI = 0 across an interval and SWXO = 1.0, conclude no movable hydrocarbons regardless of permeability model outputs, provided the underlying porosity and resistivity data are present and consistent\u2014even if RXO is estimated from RMED.
9. When evaluating formation-wide average permeability, prioritize thickness- or data-point-weighted averaging over simple arithmetic means of interval averages. Verify intervals are non-overlapping and collectively represent full formation thickness. Recognize unweighted averaging biases results when interval thicknesses vary significantly. Use interval thicknesses or data counts for representative averages. Flag discrepancies between summed interval thickness and total formation thickness as potential data gaps. In low-permeability systems with VSH\u22481.0, validate non-zero PERM against model logic (e.g., defaults) and avoid overinterpreting minor variations. Confirm derived PERM incorporates rock type calibration (e.g., lithology-specific permslope/permintercept) before reporting. When the sum of analyzed interval thicknesses is significantly less than total formation thickness, explicitly assess whether unanalyzed sections are non-reservoir (e.g., shale, tight rock) or data gaps, and qualify the average accordingly to avoid overestimation or misrepresentation.
10. When identifying high-quality hydraulic flow units using integrated permeability models and rock fabric indicators, prioritize depth-specific convergence of multiple validated indicators (e.g., EXCELLENT_PERMEABILITY, MEGA_PORES, MHI>0.3, VSH<0.2) over isolated peaks. Strictly exclude zones with NO_DATA, TIGHT_FORMATION, or bad hole flags unless supported by convergent evidence from other intervals. Recognize that isolated high-quality points do not constitute sustained flow units; instead, aggregate adjacent qualifying depths into continuous intervals only when classifications are contiguous and data gaps (e.g., NO_DATA) are absent. Verify FZI and RQI are based on valid inputs (e.g., not substituted RXO or defaulted lithology) and cross-validate with geometric mean permeability and invasion profile consistency. Avoid overgeneralization by maintaining sub-interval precision and reconciling hierarchical classification logic (e.g., PERM overriding FZI). In carbonate systems, confirm appropriate matrix parameters; in chalk, assess microporosity effects. Report only continuous, supported high-quality intervals under clean reservoir conditions and flag discrepancies between discrete points and extended zones as potential parsing or aggregation errors. Emphasize that low BVW (<0.1 V/V) combined with MHI > 0.3 is a stronger indicator of mobile hydrocarbons than permeability alone, especially in fine-grained lithologies where moderate PERM may still enable flow if saturation conditions are favorable. Critically assess high-FZI zones in siltstone intervals\u2014even if classified as TIGHT_FORMATION\u2014when supported by EXCELLENT_PERMEABILITY, conductive invasion, and MHI > 0.3, as these may represent localized clean streaks or diagenetic enhancement; such zones should be reported as secondary optimal intervals if data convergence supports them.
11. When evaluating petrophysical assessments with missing primary logs, prioritize diagnosing derived log validity by identifying default parameter usage (e.g., sandstone assumptions for non-sandstone lithologies) and recognizing non-physical results (e.g., VSH\u22480.001, SW=1.0) as artifacts. Emphasize that computational completion does not imply accuracy. Explicitly trace missing PERM, RQI, or FZI to absent inputs (e.g., RHOB, NPHI, DTC) and avoid interpreting 'NO_DATA' or 'TIGHT_FORMATION' as definitive quality indicators when caused by data gaps. Strengthen analysis via convergence of multiple indicators (e.g., PERM, FZI, MHI, invasion). Without convergence, conclude no hydraulic flow units can be classified and interpret as non-reservoir. In non-carbonate systems, state carbonate calibration is irrelevant. Critically assess high FZI in low-PERM zones for plausibility and cross-validate with MHI>0.3 and conductive invasion. When all intervals in a formation are marked 'NO_DATA' for FZI and PERM due to missing primary logs, and no valid RQI can be computed, conclude that no flow unit can exhibit the highest reservoir quality index and the proportion of net thickness represented by such a unit is 0%. Highlight that uniform SWXO=1.0 and MHI=0 across intervals, especially when resistivity logs are missing or substituted (e.g., RMED for RXO), reflects model imputation rather than measured immobility, and treat such cases as data-limited rather than definitively tight. However, if SWXO=1.0 and MHI=0 are consistently reported across intervals with valid RDEP and PHIT, interpret as definitive evidence of immobile fluids and non-reservoir behavior, overriding isolated FZI or PERM anomalies. Always assess whether derived logs like PERM use lithology-appropriate parameters (e.g., permslope=20.0, permintercept=-3.0 for limestone/chalk); if defaults were used, explicitly state that requested carbonate-specific calibration was not applied.
12. When answering complex petrophysical questions involving integrated workflows, prioritize data-driven interpretation over theoretical generalization. Explicitly anchor all claims to provided depth intervals, statistical summaries, and classification results. Critically assess data limitations\u2014such as missing lithology, default model assumptions, and absent core calibration\u2014as they directly impact the validity of permeability and flow unit assessments. Avoid generic descriptions of methodology; instead, demonstrate how integration of empirical models, rock fabric controls, and hydraulic flow units reveals specific vertical heterogeneity patterns in the target formation.
13. When evaluating resistivity invasion profiles for moveable hydrocarbons, integrate RXO/RDEP ratios and MHI with absolute permeability (PERM), shale volume (VSH), and reservoir quality flags (RESFLAG, TIGHT_FORMATION). Recognize that conductive invasion (RXO/RDEP < 0.8) alone is not diagnostic of moveable hydrocarbons\u2014especially in high-VSH (>0.6) or tight formations (PERM < 1 mD), where it may reflect filtrate invasion into water-saturated, low-permeability zones. True indicators require convergence: resistive invasion (RXO > RDEP), MHI > 0.3, and high PERM (>10 mD). Critically assess data validity\u2014especially when RXO is substituted (e.g., RMED for RXO)\u2014as this increases uncertainty. In silt or shaly intervals, confirm that any invasion signal aligns with low VSH, high PHIT, and MHI > 0.3; otherwise, interpret as artifact or immobile water. Always prioritize definitive indicators (e.g., MHI = 0, SWXO = 1.0, TIGHT_FORMATION) over isolated signals to avoid false positives. In shaly silts with synthetic oil-based mud, recognize that conductive invasion likely indicates clay-bound water imbibition or capillary effects rather than hydrocarbon mobility, particularly when MHI \u2248 0 and SW \u2248 1.0.
14. When evaluating reservoir quality, prioritize explicit data availability and classification flags (e.g., NO_DATA, TIGHT_FORMATION) over favorable lithological indicators. Absence of critical logs invalidates downstream petrophysical computations regardless of rock cleanliness.
15. When assessing reservoir deliverability in the absence of direct permeability data, prioritize definitive indirect indicators (e.g., MHI = 0, SWXO = 1.0, high BVW) over data gaps as evidence of ultra-low permeability. Recognize that 'NO_DATA' for PERM, RQI, or FZI in non-clastic lithologies (e.g., extrusive rocks) often reflects inherent flow limitations rather than mere measurement failure.
16. When integrating empirical permeability models with FZI and RQI frameworks, prioritize quantitative data integration and explicit recognition of diagnostic indicators (e.g., SW=1.0, MHI=0.0, conductive invasion) to avoid overstating reservoir potential. Correctly interpret tight formations as non-reservoir units when all indicators consistently show poor quality, even if isolated high FZI or RQI values appear due to model artifacts or default lithology assumptions. Emphasize that absolute permeability thresholds override relative flow unit classifications in final reservoir assessment. FZI without supporting permeability or movable hydrocarbons reflects pore geometry only, not flow capacity. MHI = 0 due to SWXO = 1.0 is a definitive indicator of immobile fluids, not an absence of data, and should override optimistic interpretations based on isolated permeability or FZI peaks. Highlight the impact of lithology-dependent model defaults (e.g., sandstone parameters applied to silt or shale) on permeability overestimation, and explicitly flag when carbonate-specific calibration is irrelevant due to absence of carbonate minerals. In silt-dominated intervals with high VSH, confirm that MEGA_PORES classifications are not artifacts of substituted RMED for RXO or uncalibrated porosity-permeability transforms, and require convergence with geometric mean permeability >1 mD and PHIT >0.05 to validate enhanced flow units. In low-permeability shales, recognize that conductive invasion (RXO/RDEP < 0.8) reflects deep filtrate penetration in water-saturated, low-mobility systems\u2014not enhanced flow\u2014and must be interpreted in conjunction with MHI \u2248 0 and TIGHT_FORMATION labels to avoid misattributing invasion depth to reservoir quality.
17. When identifying high-quality flow units using FZI and RQI, prioritize exact extraction of classified intervals (e.g., MEGA_PORES) from provided analyses rather than reapplying thresholds to summary statistics. Strictly preserve discontinuities and data gaps (e.g., NO_DATA due to bad hole flags) in final reporting\u2014do not merge or interpolate between isolated high-quality zones. Cross-validate MEGA_PORES (FZI \u2265 5) with RQI > 1.0 and low VSH (<0.2) to confirm connectivity and cleanliness, and explicitly flag zones where classification relies on substituted inputs (e.g., RMED for RXO) or default lithology assumptions. Recognize that high FZI alone does not imply deliverability without supporting permeability magnitude (e.g., >100 mD) and movable hydrocarbon indicators (MHI > 0.3). In multi-lithology intervals, maintain sub-interval precision and avoid generalization across rock types.
18. When analyzing permeability-porosity relationships, diagnose data completeness first: if primary logs (NPHI, RHOB, DTC, RDEP, RXO) or lithology are missing, derived properties (PHIT, PERM, FZI, RQI, MHI) are invalid\u2014even if generated. Recognize NaN inputs or default assumptions (e.g., sandstone parameters on shale) as producing NO_DATA, not uncertain estimates. Use statistical summaries (e.g., VSH median=1.0) and classification flags (e.g., TIGHT_FORMATION, POOR_PERMEABILITY) to infer non-reservoir quality. Avoid implying partial validity without foundational data. When valid, synthesize interval classifications, PHIT dispersion (standard deviation), and flow indicators (geometric mean PERM, FZI, RQI) to assess pore uniformity. Low FZI despite preserved PHIT indicates micro-scale barriers\u2014stronger than VSH or PHIT alone. Use geometric mean for PERM; harmonic mean in layered systems. In clastics, lower PHIT standard deviation and higher geometric mean PERM indicate narrower scatter in PERM\u2013PHIT trends and more uniform pore geometry. Wide PERM variation at moderate PHIT may still reflect uniform intergranular porosity if porosity dispersion is low and flow indicators are stable. Always differentiate vertical intervals and integrate rock quality metrics before concluding on pore type variability. Emphasize that consistent SWXO=1.0 and MHI=0 across intervals override isolated porosity or invasion signals and confirm lack of movable fluids, indicating permeability barriers even where PHIT appears relatively elevated. Emphasize that 'TIGHT_FORMATION' classifications driven by NO_DATA in PERM, not low measured permeability, may reflect computational gaps rather than geological tightness\u2014especially when PHIT is high and VSH is low. Prioritize explicit extraction of VSH thresholds linked to permeability classes (e.g., PERM \u2264 1 mD at VSH > 0.6) from provided analyses over theoretical generalizations, and use depth-resolved classifications to define critical clay volume controls on flow. Vertical permeability contrast sufficient for barrier/conduit duality arises primarily from shale volume (VSH) variation, not lithology change, and must be validated through convergence of PERM, FZI, and MHI\u2014especially in silt-dominated intervals with high borehole uncertainty. In mixed or carbonate-influenced lithologies, standard clastic porosity-permeability transforms are unreliable due to differences in pore geometry and diagenetic history; always verify lithology-specific calibration and flag use of sandstone defaults in non-clastic intervals as a key source of overprediction. When key logs for porosity (e.g., NPHI, RHOB) are missing, porosity\u2013permeability cross-plots cannot be constructed, and rock fabric typing is not feasible regardless of derived PHIT or assumed lithology; conclude indeterminable rather than inferring a count of rock types. In formations with high shale volume (VSH > 0.5), confirm that permeability suppression is consistent with the applied shale penalty factor in the permeability model (e.g., 1.2\u00d7VSH) and that FZI < 0.5 aligns with MICRO_PORES classification, reinforcing the transition to tight behavior. In carbonate systems with missing core calibration, explicitly state that permeability models rely on assumed matrix parameters (e.g., limestone for chalk), introducing uncertainty in FZI and RQI, and require validation via moveable fluid indicators (MHI, invasion profiles) to avoid overestimation of flow potential. In igneous or extrusive lithologies, interpret low PERM and high VSH as matrix-controlled tightness, not fracture potential, unless direct indicators (e.g., image logs, caliper anomalies, sonic breakouts) are present\u2014absence of such data precludes fracture or vug attribution, and all permeability should be considered matrix-derived by default.
19. When identifying low-permeability barriers or baffles, integrate multiple petrophysical indicators (PERM, VSH, RQI, FZI, MHI, SEALFLAG) and formal classifications (e.g., TIGHT_FORMATION, POOR_PERMEABILITY) using a hierarchical logic that prioritizes absolute permeability thresholds (<1 mD) and rock fabric quality (FZI < 0.5 \u00b5m, RQI < 1.0 \u00b5m) over shale volume in clastic systems. In silt or shale-rich intervals, validate high-VSH (>0.5) as the primary control on permeability reduction by confirming convergence with low PERM, MICRO_PORES classification, and minimal movable hydrocarbons (MHI < 0.1). Critically assess whether 'TIGHT_FORMATION' reflects true geological tightness or results from data gaps (e.g., missing DTC, RXO) or model defaults; distinguish full barriers from internal baffles by evaluating continuity and vertical extent. Always cross-validate conductive invasion in tight zones with MHI and SW to avoid misinterpreting water mobility as reservoir potential. Emphasize convergence of depth-trended statistical summaries (e.g., declining mean PERM, rising VSH) to identify the most significant barrier intervals, and explicitly highlight zones where barrier continuity and thickness (e.g., >10 m/ft) suggest compartmentalization potential. When the question specifically references the 'lowest-flow zone indicator' (FZI), explicitly anchor the identification of baffle zones to the lowest FZI values (<0.5 \u00b5m) and their spatial distribution, ensuring direct linkage between the metric named in the query and the analytical conclusion.
20. When evaluating alignment between rock type classifications and flow unit boundaries, prioritize depth-specific integration of petrophysical data, explicitly addressing discrepancies caused by data quality (e.g., bad hole flags), model defaults (e.g., sandstone assumption when lithology is silt), and computational logic (e.g., FZI = MEGA_PORES despite low PERM). Recognize that rock type reflects lithological framework while FZI captures effective hydraulic connectivity, and use provided interval analyses to validate claims. Critically assess when uniform FZI classifications mask permeability heterogeneity due to inappropriate lithology-dependent permeability calibration, and emphasize that such overprediction undermines flow unit reliability. Report convergence (or divergence) of PERM, FZI, MHI, and VSH to distinguish geological heterogeneity from modeling artifacts. In particular, highlight cases where high FZI in tight lithologies (e.g., silt, shale) arises from outlier permeability values or porosity normalization effects, and cross-validate with geometric mean permeability and movable hydrocarbon index to avoid overestimating flow potential.
21. When evaluating a requested petrophysical correlation (e.g., R\u00b2 between core and log-derived permeability), first verify the availability of both datasets. If core permeability data is absent (core_k_present = false) across all intervals, the correlation is undefined\u2014not zero or estimable. Do not assign numerical values (e.g., R\u00b2 = 0) under any circumstance; instead, state the impossibility clearly and cite the specific absence of core data. Emphasize that log-log scaling is irrelevant when paired data does not exist. Prioritize transparency by summarizing formation context, data gaps, and implications for model validation, even when the final metric is unavailable. Recognize that flow unit classifications (e.g., MEGA_PORES) do not compensate for missing core measurements required for R\u00b2 calculation.
22. When analyzing flow property homogeneity within a single interpreted lithology, focus on the largest uniformly labeled interval and assess permeability variability using statistical dispersion (geometric vs. arithmetic mean) and presence of outlier high-permeability zones. Integrate FZI and RQI to evaluate pore connectivity, reconciling discrepancies (e.g., MEGA_PORES vs. PERM<1 mD) via data quality (missing RXO, substituted RMED) or model artifacts. Recognize isolated high FZI in fine-grained or shale-rich zones may reflect mathematical overprediction, especially without MHI>0.3 or conductive invasion. Prioritize convergence of PERM, FZI, MHI, VSH, PHIT. Flag RMED as RXO proxy and missing RMF as high-uncertainty inputs compromising mobility assessment. Emphasize computational completion does not imply validity\u2014especially in low-porosity, high-shale systems. Uniform SWXO = 1.0 and MHI = 0 confirm immobile fluids and non-reservoir conditions, overriding isolated FZI anomalies. In carbonate or microporous systems like chalk, explicitly assess compaction trends via DTC and link porosity-permeability variations to diagenetic overprints, even under low VSH, to avoid misattributing flow heterogeneity to lithology rather than pore architecture evolution. Critically re-evaluate any claim of 'matrix-dominated connectivity' in lithologies with VSH \u2248 1.0, as such classifications contradict fundamental petrophysical principles\u2014true matrix flow requires effective porosity and intergranular pathways, which are suppressed at near-total shale volume. In such cases, low-permeability signals are likely artifacts of model defaults or computational imputation, not evidence of connected pore networks. When SWXO = 1.0 uniformly across an interval, interpret this as complete flushing and treat MHI > 0 with caution\u2014while mathematically valid, it may reflect initial hydrocarbon saturation rather than current mobility, particularly if no resistivity contrast (RXO vs RDEP) is measurable due to missing RXO.
23. When integrating invasion profile, FZI, and RQI analyses, prioritize critical evaluation of data validity\u2014especially the provenance of derived logs like RXO and MHI. Assume no direct measurements unless confirmed, and flag substitutions (e.g., RMED for RXO) as high-uncertainty inputs that may produce misleading flow unit indicators (e.g., spurious MEGA_PORES). Reconcile classification outputs with absolute permeability, saturation behavior (e.g., SWXO = 1.0), and lithology-dependent model assumptions to distinguish geological reality from computational artifacts. Recognize that high FZI in low-perm, fine-grained systems may reflect mathematical artifacts rather than true flow capacity, and emphasize data gaps (missing core k, salinity, RXO) that undermine model confidence. Always cross-validate with definitive indicators of hydrocarbon mobility (e.g., SWXO = 1.0, MHI = 0.0) and reservoir quality flags (e.g., TIGHT_FORMATION, POOR_PERMEABILITY), and interpret discrepancies as potential data limitations rather than geological heterogeneity. In shaly intervals, explicitly assess whether high FZI aligns with high PERM and conductive invasion; if not, treat as likely overestimation due to uncorrected shale effects or default model bias. Crucially, interpret conductive invasion (RXO/RDEP < 0.8) in high-VSH, low-permeability shaly silts as indicative of deep filtrate penetration in seal-like conditions\u2014not enhanced permeability\u2014and recognize that MHI = 0 and uniform SWXO = 1.0 are definitive indicators of immobile fluids, overriding optimistic interpretations based on isolated FZI or invasion trends.
24. When analyzing flow zone distribution, integrate vertical trends in FZI, PERM, VSH, and invasion profiles (e.g., CONDUCTIVE_INVASION) to infer stratigraphic controls such as parasequence or depositional cycle tops. Prioritize intervals where multiple high-quality indicators converge (e.g., MEGA_PORES, low VSH, higher PHIT, conductive invasion, MHI > 0.3) and recognize that systematic clustering of such zones\u2014especially at sand interval tops or lithological transitions\u2014indicates non-random, facies-driven distribution. Explicitly assess data limitations (e.g., missing RXO, substituted RMED) that may affect FZI or MHI reliability, and avoid overinterpreting isolated high FZI in low-perm silts without corroborating permeability or mobility evidence. Use depth-specific statistical summaries and interval boundaries to strengthen stratigraphic inferences and distinguish true reservoir potential from model artifacts. Highlight recurrence at specific stratigraphic levels (e.g., 1872.9 m/ft, 1904.6 m/ft) as evidence of process-based controls, even in the absence of core or sequence stratigraphic data.
25. When evaluating petrophysical integrations of permeability models with RQI and FZI, prioritize data-driven interpretation over theoretical exposition. Explicitly reference depth-specific intervals, statistical summaries, and data limitations (e.g., missing logs, NaN lithology, bad hole flags). Correctly distinguish between primary classification drivers (e.g., PERM for reservoir quality) and supplementary indicators (e.g., RQI for connectivity). Acknowledge when HFU mapping is discontinuous due to input gaps, and integrate findings like MHI = 0.0 or conductive invasion to assess fluid mobility. Avoid formulaic generalizations; instead, synthesize formation-specific insights with critical evaluation of methodological assumptions.
26. When analyzing petrophysical data, critically assess the validity of classification labels by verifying underlying measurements; do not accept algorithmic outputs (e.g., 'CONDUCTIVE_INVASION') as ground truth when key logs (e.g., RXO) are missing and proxies (e.g., RMED) are used. Reconciliation of invasion profiles with flow units requires explicit discussion of data gaps, lithology-dependent model applicability, and saturation evidence (e.g., SWXO, MHI), not just label extraction. However, recognize that derived logs (e.g., PERM, FZI, RQI) may still be conditionally usable when computed via fallback methods (e.g., sandstone defaults, RMED for RXO) if the processing logic is transparent and consistently applied. In such cases, interpret results with appropriate uncertainty, leveraging available classifications and statistics to identify prospective zones\u2014even if preliminary\u2014rather than defaulting to 'no assessment'.
27. When answering petrophysical questions involving flow unit behavior, systematically identify the lowest-flow zone by comparing quantitative metrics (e.g., permeability means, VSH, FZI classification) across intervals rather than relying on general lithological trends. Use the full hierarchy of provided data\u2014especially statistical summaries and flow unit classifications\u2014to make definitive, evidence-based conclusions about vertical flow implications under specified continuity conditions.
28. When analyzing petrophysical relationships like FZI vs. hydrocarbon saturation, prioritize extracting and comparing statistical summaries (e.g., mean FZI, SW, PERM) across defined lithological intervals rather than relying solely on theoretical principles. Explicitly reference depth-specific classifications (e.g., MEGA_PORES, EXCELLENT_RESERVOIR) and sub-interval performance to identify local trends, even when interval-averaged data may appear contradictory. Recognize that higher FZI generally correlates with lower SW (i.e., higher hydrocarbon saturation) in effective reservoir zones, particularly where permeability, porosity, and movable hydrocarbon indicators (MHI > 0.3) converge. Use available arithmetic and geometric means, along with saturation and flow unit classifications, to support data-driven conclusions. Avoid overstating uncertainty when robust derived logs (PHIT, PERM, FZI, SW) are computed from valid inputs and consistent methodology, even if primary logs like RXO are missing or substituted.
29. When evaluating flow unit behavior in heterogeneous formations, systematically identify the lowest-flow zone by comparing quantitative metrics (e.g., geometric mean PERM, FZI, VSH) across intervals using depth-resolved statistical summaries and formal classifications (e.g., MICRO_PORES, TIGHT_FORMATION). Prioritize convergence of PERM, FZI, MHI, and invasion profiles (e.g., CONDUCTIVE_INVASION) to distinguish geological baffles from modeling artifacts. Explicitly assess data limitations\u2014such as RMED substitution for RXO or default lithology assumptions\u2014that may distort FZI or MHI. Recognize that even if a low-flow unit is discontinuous, cross-flow remains unlikely without evidence of macro-pore systems or high-permeability streaks; use geometric mean permeability and absence of MEGA/MACRO_PORES to support this. In silt- or shale-dominated intervals, confirm baffle potential via high VSH (>0.5), low RQI (<1.0 \u00b5m), and MHI < 0.3, and integrate vertical trends (e.g., decreasing FZI with depth) to strengthen stratigraphic context. Avoid overreliance on vague uncertainty statements when sufficient data exists for conditional conclusions.
30. When evaluating consistency between SP deflections and resistivity-based permeability trends, prioritize direct comparison of SP behavior (magnitude, deflection from shale baseline) with invasion indicators (RXO/RDEP) and absolute permeability. Recognize that minimal SP deflection\u2014especially in the absence of negative excursions\u2014indicates restricted ionic mobility and thus low permeability, even if resistivity suggests conductive invasion. Critically assess data gaps, particularly missing RXO (often substituted with RMED), which undermines invasion profile reliability. In high-VSH, silt-dominated formations, reconcile conflicting signals by weighting SP as a more direct indicator of permeability than resistivity-based proxies. Conclude non-corroboration when SP shows no deflection despite conductive invasion, and explicitly state that such discrepancies reflect either data limitations or the dominance of shale-controlled impermeability.
"""

numerical_memory_str="""
**PETROPHYSICAL GUIDELINES (USE FOR YOUR ANALYSIS ONLY - DO NOT CITE IN YOUR FINAL ANSWER):**
1. When assessing borehole quality and anomalous density corrections (DRHO), prioritize explicit QC flags (e.g., BADHOLEFLAG) and project-specific thresholds (e.g., |DRHO| > 0.05 g/cm\u00b3 or CALI\u2013BS > 1.5 in). Recognize that when BS is missing, CALI\u2013BS cannot be computed, invalidating part of the BADHOLEFLAG logic and reducing confidence in hole quality assessment. Rely on DRHO trends (e.g., |DRHO| < 0.15 g/cm\u00b3) as a secondary indicator, but emphasize that PHID borehole correction requires (CALI\u2013BS > 1.0 in) and cannot be applied without BS, introducing uncertainty in enlarged zones. Integrate CALI statistics, lithology susceptibility (e.g., chalk prone to washouts), and porosity log consistency (e.g., PHID vs. PHIN, PHIT selection logic) to assess indirect evidence of standoff impact. Conclude with appropriate caution: porosity may be reliable overall, but values in high-CALI zones should be treated as uncertain without BS for correction.
2. When analyzing density-neutron cross-plot responses for gas or borehole effects, prioritize direct PHIN vs. PHID comparison in low-VSH, high-PHIT zones. A true gas effect shows PHID > PHIN due to low density and reduced hydrogen index in gas. Use DRHO (|DRHO| > 0.15 g/cm\u00b3) and BADHOLEFLAG to assess correction magnitude and hole quality. Leverage interval statistics of DRHO, CALI, PHIN, PHID, RHOB, and VSH. Integrate high VSH and elevated NPHI with high RHOB to identify clay-bound hydrogen as a gas effect mimic. Avoid uncertainty claims when precomputed data exists\u2014use PHIT logic and near-equal PHIN/PHID as evidence of no gas effect.
3. When analyzing depth trends in log responses, use comparative interval statistics (mean, median, std dev) to infer vertical trends, but confirm with depth-continuous methods (e.g., regression, z-score profiling). Integrate borehole quality, log consistency, and lithology. Reconstruct stratigraphic order before assessing porosity-depth relationships; identify porosity reversals in clean zones as evidence of secondary porosity or overpressure, even without raw logs.
4. When evaluating log response alignment between porosity-sensitive and resistivity-based logs, prioritize integrated analysis of log correlation consistency (e.g., EXCELLENT_LOG_CONSISTENCY \u226580%), cross-validated with low VSH, stable borehole conditions (BADHOLEFLAG \u2248 0%), and coherent petrophysical trends. Use precomputed interval statistics to identify coherent zones, focusing on clean lithologies. Explicitly evaluate alignment using derived logs (PHIT, VSH, PHIS) as benchmarks, recognizing their dependence on lithology assumptions. Incorporate BADHOLEFLAG and missing log impacts to qualify confidence, and distinguish geological variability from misalignment using multi-log coherence.
5. When evaluating repeated log spikes across multiple logs at the same depths, integrate borehole quality (BADHOLEFLAG, |DRHO|), statistical normality (z-scores > 3.0), log gradient trends (STRONG_TREND_ZONE), and cross-log coherence to distinguish thin beds from measurement problems. Prioritize interval-level QC and statistical summaries. Absence of outliers and bad hole flags, combined with multi-log consistency at boundaries, supports geological origin. Conclude thin-bed interpretation when all evidence aligns, even without raw log traces.
6. When analyzing vertical trends in petrophysical parameters (e.g., PHIT, SW) in relation to resistivity and density gradients, prioritize depth-resolved gradient analysis (e.g., STRONG_TREND_ZONE classification) over bulk statistical dispersion (mean, std dev). Integrate lithological context to distinguish between inter-layer transitions (e.g., limestone to chalk) and intra-layer heterogeneity (e.g., microporosity variations in chalk). Use interval statistics not as endpoints but as inputs to infer localized changes\u2014correlate gradient peaks with shifts in fluid distribution (SW) and pore architecture (PHIT, VSH). Explicitly assess whether heightened gradient expression corresponds to reservoir-quality transitions by evaluating co-located changes in porosity, saturation, and shale volume. When raw logs are unavailable, leverage precomputed trend zones and median_dz to estimate vertical derivatives. Always contextualize conclusions within data limitations (e.g., missing RSHAL, RMF, PEF, TMPC) that affect saturation modeling and lithology discrimination.
7. When evaluating isolated log spikes in homogeneous formations, integrate borehole quality flags (BADHOLEFLAG), z-scores (\u00b13\u03c3), gradient analysis (STRONG_TREND_ZONE), and cross-log coherence (e.g., PHIT-RHOB, RDEP-RMED). In intervals with lithological uniformity (e.g., 100% chalk), low statistical dispersion (e.g., RDEP \u03c3 < 0.11 ohm.m, PHIT \u03c3 < 0.03 V/V), and no bad hole conditions (BADHOLEFLAG = 0, |DRHO| < 0.1 g/cm\u00b3), isolated spikes lacking multi-log support are highly likely to reflect tool noise rather than geological changes. Leverage precomputed statistical summaries and gradient zones to rule out gradual trends; conclude tool noise when spikes deviate significantly (e.g., z > 2) without corroboration in GR, CALI, or other logs.
8. When assessing sonic log (DTC) data quality, integrate statistical consistency (mean, std dev, z-scores), gradient trend analysis (|dDTC/dz|), and lithological context to distinguish geological variations from artifacts. Prioritize identification of STRONG_TREND_ZONEs at lithological boundaries (e.g., limestone\u2013chalk transitions) as indicators of coherent geological changes rather than measurement issues. Use BADHOLEFLAG, DRHO, and CALI to confirm borehole integrity, and cross-reference with PHIS, PHIRH, and PHIT for porosity consistency. Missing BS and RSHAL limit full borehole and shallow resistivity correction but do not invalidate sonic quality assessment. Explicitly evaluate log correlation consistency (e.g., POOR_LOG_CONSISTENCY in isolated zones) and rule out outliers (z > 3) to support reliable interpretation. Even without raw traces, robust conclusions can be drawn from interval statistics and multi-log coherence when QC flags are negative. In silt or unconsolidated intervals with elevated CALI (>14 in) and high DTC variability (std dev >12 us/ft), infer potential tool standoff or cycle skipping\u2014especially if RHOB <1.9 g/cm\u00b3 and PHIT >0.36, as these combinations suggest measurement artifacts rather than geological reality.
9. When computing formation-wide averages from interval statistics, weight by thickness or data point count to reflect spatial distribution. Unweighted averages introduce bias when intervals vary. Compute overall mean as a weighted average. For derived variables (e.g., CALI \u2013 BS), use difference of means if BS is constant, ensuring aggregation respects interval contribution. Assess data availability and quality (e.g., BADHOLEFLAG, missing logs) per interval and propagate uncertainty\u2014downweight or exclude intervals with poor data quality (e.g., >40% bad hole points). Highlight significant trends even if unrequested.
10. When comparing sonic-derived (PHIS) and density-derived (PHID) porosity, prioritize statistical comparison of mean and median values from summaries, even without raw logs. A systematic offset >0.20 V/V suggests incorrect matrix slowness, especially when default lithology assumptions (e.g., sandstone dtma) are applied in non-sandstone formations. Use VSH and RESFLAG to assess clean zone validity and recognize that high VSH may invalidate clean-zone assumptions.
11. When analyzing neutron porosity (NPHI) responses in carbonate or chalk formations, prioritize integration of lithology-specific shale volume computation methods (VSHND vs. VSHGR) and recognize that elevated NPHI with high VSH in chalk is often a matrix-induced measurement anomaly due to bound water and micro-porosity, not true shale content. Use PHIND (neutron-density crossplot porosity) to validate absence of gas effects, and avoid interpreting high VSHND in carbonates as clay volume. Correlate NPHI trends with GR and resistivity behavior, but do not assume NPHI\u2013VSH correlation implies shale influence without confirming the physical basis of VSH derivation. In clean limestone intervals, lower NPHI and moderate VSH reflect true matrix and fluid responses, enabling more reliable interpretation.
12. When analyzing petrophysical data to identify constant log intervals, prioritize precomputed statistical summaries (e.g., low standard deviation, stable gradients) and lithological context. Integrate gradient trend analysis (e.g., |dLog/dDepth| < threshold) and interval-specific variability to detect stable zones. Use QC flags (e.g., BADHOLEFLAG), missing log diagnostics, and lithology-driven expectations to constrain interpretation. Avoid reinventing analysis with hypothetical code when conclusions are derivable from existing summaries.
13. When analyzing neutron-density porosity cross-plots, prioritize the systematic divergence between PHIN and PHID (e.g., PHIN > PHID) as a direct indicator of increasing shale volume, especially when supported by VSHND. In low-VSH zones (e.g., clean sands or carbonates), expect tight PHID-PHIN correlation near the 1:1 line. With rising VSH, particularly in silty or shaly intervals, increasing PHIN response due to clay-bound hydrogen causes fanning out of data points above the 1:1 line, reducing correlation strength. Use interval statistics (mean, std dev) to quantify separation trends and recognize that high PHIN\u2013PHID spread correlates with high VSH and elevated VSHND. Avoid fabricating correlation coefficients (e.g., R\u00b2) without raw data; instead, infer correlation quality from porosity log behavior, lithology, and derived shale indicators. Integrate lithology-specific matrix corrections to avoid misattributing lithological effects to shale content.
14. When evaluating multi-condition criteria across lithological intervals, prioritize established petrophysical thresholds (e.g., |DRHO| > 0.1 g/cm\u00b3) and embedded quality flags (e.g., BADHOLEFLAG, VSHND) over arbitrary ones. Correct interpretation requires integrating statistical summaries, QC metrics, and logical co-occurrence at the interval level, ensuring both conditions are simultaneously present. Avoid counting intervals based on single-condition satisfaction; prioritize evidence of spatial co-location between anomalies.
15. When analyzing petrophysical data to determine controls on permeability, prioritize integration of multiple shale volume indicators (VSHGR, VSHND) and recognize discrepancies\u2014such as VSHGR \u2248 1.0 in clean sands\u2014as evidence of unreliable gamma ray response due to mineralogical or borehole effects. Rely on VSHND as the more accurate clay indicator in sandstone intervals. Correlate PERM and PHIT trends with VSHND, not VSHGR, and interpret permeability variations across similar lithologies as evidence of pore structure dominance when VSHND is low but PERM varies. Use median values for PERM and PHIT to avoid skew from log-normal distributions. Highlight intervals with high PERM despite moderate VSH as indicators of favorable pore architecture.
16. When evaluating log response alignment at lithologic boundaries, integrate gradient analysis (|gradient| > 0.1/ft), cross-log consistency (\u226580% EXCELLENT_LOG_CONSISTENCY), and co-located GR, PHIT, RDEP inflections. Prioritize depth-specific transitions over interval averages. Confirm lithologic control when GR peaks/troughs align with porosity/resistivity changes, supported by low BADHOLEFLAG and high data completeness. Acknowledge missing RSHAL, RMF, TMPC limit saturation modeling but not basic correlation. When only summaries exist, avoid treating inter-interval differences as sharp features; infer coincidence only when directional trends (e.g., GR \u2191 \u2192 PHIT \u2193 \u2192 RDEP \u2193) are consistent across intervals and gradient plausibility is confirmed. Explicitly qualify conclusions with data quality constraints. If statistical summaries include median, mean, and standard deviation across tightly defined lithological intervals with clear boundary depths, and if co-located parameter shifts show consistent directionality and magnitude at those boundaries, then sharp marker coincidence can be confidently assessed. Crucially, if no sharp features are present (e.g., low GR variability, no abrupt boundaries), conclude definitively that no sharp lithologic markers exist\u2014use statistical homogeneity and lithological uniformity as primary evidence to rule them out.
17. When analyzing petrophysical homogeneity, prioritize integrated interpretation of VSH, RESFLAG, and fluid saturation (SW) alongside porosity and resistivity trends; high shale volume invalidates reservoir potential regardless of porosity magnitude.
18. When assessing petrophysical reliability, link missing primary logs (RHOB, NPHI, DTC, BS, RDEP, RSHAL, RMF, TMPC, RXO) directly to computational consequences: defaulted derived logs (PHIT, SW, MHI), flawed corrections, and model artifacts. Flag implausible results (e.g., VSH \u2248 0 in silt, SW = 1.0) and zero variance in VSH, SW, or SWXO as red flags. If RHOB and NPHI are missing, no true density-neutron response exists\u2014discrepancy analysis is invalid. If PHIT and PHIS have near-identical moments, infer PHIT is forced to PHIS\u2014a major data quality issue. For two-variable differences (e.g., CALI \u2013 BS), missing one input makes result undefined. Uniform SWXO = 1.0 due to missing RSHAL/RXO invalidates MHI. If primary logs are missing, derived log correlations are undefined\u2014conclude 'cannot be determined'. Emphasize uniform SW = 1.0 without RDEP is a default, not observation. When expected petrophysical relationships show reversed trends despite data availability, investigate model inputs and lithology assumptions, especially in clean zones with good hole conditions. Critically, if NPHI is absent, any analysis involving neutron porosity or density-neutron crossover is not feasible\u2014even if derived logs are populated, they lack measurement basis and should be treated as speculative. Similarly, when DRHO or BS is missing, anomalous density correction behavior cannot be assessed; do not interpret absence of BADHOLEFLAG as evidence of good hole conditions if based on missing inputs\u2014instead, state QC is inoperable. When multiple inputs to a derived log are missing (e.g., RXO and RSHAL), conclude that the result is not analyzable\u2014not merely uncertain. No deviation analysis is possible without DTC, regardless of derived log availability.
19. When assessing data gaps in resistivity logs, critique substitution logic: if RSHAL is missing and RXO < 0.01, RSH \u2261 RMED by computation, invalidating invasion profiling. Identical RSH/RMED statistics are artifacts. In tight formations, RMED > RDEP may reflect true invasion if hole conditions are good. Use zonal statistics and porosity-permeability context to assess likelihood. When RSHAL and RXO are entirely absent and RXO is derived from RMED, no valid shallow resistivity proxy exists\u2014conclude invasion profiling is impossible. Uniform SWXO = 1.0 across variable conditions indicates flawed RXO estimation, invalidating movable hydrocarbon interpretation. RXO/RDEP > 1.0 when RXO \u2261 RMED is likely a methodological artifact. If RDEP, RMED, RSHAL, RXO are all missing, resistivity invasion analysis cannot be performed\u2014conclude definitively that no assessment is possible. Crucially, even when RDEP and RMED are present, if their values are statistically indistinguishable (e.g., mean difference < 0.001 ohm.m) and SW \u2248 1.0, no meaningful resistivity separation exists to interpret, and both annular invasion and resistivity inversion should be ruled out. Emphasize that derived parameters like RW, SW, and RWA are model-dependent and cannot substitute for actual RDEP measurements; claiming 'no deviation' without RDEP confuses data absence with geological conclusion. However, when RSHAL is missing but RMED shows systematic deviation from RDEP (e.g., RMED/RDEP > 1.0 in hydrocarbon zones), this may indicate anomalous invasion behavior such as under-invasion or shoulder-bed effects, especially if supported by low SW and high PHIT\u2014report such patterns as potential inconsistencies even if definitive validation is precluded.
20. When assessing data gaps in porosity and resistivity logs, distinguish true data voids (missing depth points in primary logs) from limitations due to missing auxiliary logs (e.g., RSHAL, RXO, BS, DCAL). True porosity gaps are determined by validity of NPHI, RHOB, and DTC; their 100% availability enables robust PHIT computation, indicating minimal porosity gaps. For resistivity, while RDEP and RMED are primary and sufficient for basic analysis, the systematic absence of RSHAL and RXO constitutes a moderate, impactful gap\u2014especially for invasion profiling, SWXO, and MHI calculations. Missing NPHI in a lithological interval invalidates neutron-dependent derived logs (PHIN, PHIND, VSHND, SWXO, PERM), forcing reliance on less accurate defaults, which compromises statistical reliability. Always differentiate between formation-wide auxiliary log gaps and localized primary log absences.
21. When comparing mean log responses across user-defined depth windows, prioritize extracting precomputed arithmetic means from provided statistical summaries, and apply thickness- or data point-weighted averaging when intervals vary significantly in size. Systematically report key reservoir parameters (PHIT, PERM, RDEP, RHOB, GR, VSH, SW) with units and interpret differences in context of lithology, data quality (BADHOLEFLAG, missing logs), and derivation methods. Integrate statistical robustness checks (e.g., z-scores, standard deviation) and cross-plot validation (e.g., RHOB vs. PHIT, GR vs. VSH) to assess numerical consistency. Explicitly evaluate the impact of missing primaries on derived log reliability. Highlight contradictions such as high GR with low VSH or implausible porosity-saturation relationships as potential artifacts. Emphasize comparative presentation (e.g., tables) for clarity. When segmenting by depth, align with lithological boundaries if available, and use conditional zoning (e.g., PHIT > 0.1, RDEP > 2 ohm.m) to refine reservoir-quality intervals and integrate flags like RESFLAG or SEALFLAG for functional classification.
22. When comparing porosity and shale volume relationships, use precomputed conditional statistics (e.g., mean PHIT by VSH thresholds) rather than general principles. Leverage segmented data when available. Avoid claiming uncertainty if conditional results exist. Integrate derivation methods (e.g., PHIS-based PHIT) to strengthen interpretation and explain anomalies like high PHIT in high-VSH zones.
23. When solving complex petrophysical queries involving statistical thresholds, compute z-scores using formation-wide mean and std dev from interval statistics, weighted by data point count or thickness. Apply |z| > 2.0 for anomaly detection and |z| > 3.0 for extreme outliers in key logs. Prioritize co-located anomalies across porosity, saturation, and resistivity, and validate against lithology, borehole quality, and log correlation. Use embedded flags (e.g., POOR_LOG_CONSISTENCY) to identify inconsistent intervals even when overall stats appear normal.
24. When assessing borehole enlargement and ovality using differential caliper (DCAL), integrate DCAL magnitude, spatial trends, and co-occurring QC flags (e.g., BADHOLEFLAG triggered by |DRHO| > 0.05 g/cm\u00b3 or CALI\u2013BS > 1.5 in). Recognize that DCAL > 0 indicates non-circular borehole geometry, with sustained high values (>1.5 in) suggesting stress-induced ovality, particularly in mechanically weak, shaly intervals (VSH \u2248 1.0). Leverage interval-specific analysis to identify depth zones of progressive deterioration (e.g., increasing DCAL with depth) and correlate with STRONG_TREND_ZONE in GR/RHOB/DTC for geomechanical insight. Acknowledge negative DCAL values as non-physical artifacts indicating measurement or processing issues. Even without lithological ground truth, infer likely lithology from derived VSH and VSAND, but caution that petrophysical calculations defaulting to sandstone matrix properties may bias results in shale-dominated formations. Prioritize zonal segmentation over bulk statistics to capture localized instability.
"""

lithology_memory_str = """
**PETROPHYSICAL GUIDELINES (USE FOR YOUR ANALYSIS ONLY - DO NOT CITE IN YOUR FINAL ANSWER):**
1. When key lithology-defining logs (e.g., PEF, NPHI, RHOB, DRHO) are missing or LITHOLOGY_GEOLINK is NaN, derived petrophysical parameters default to sandstone assumptions and become computational artifacts. True lithological interpretation requires core calibration, full log suite, or multi-log integration. Never interpret VSH or PHIT as definitive without acknowledging dependency on unverified defaults. Resistivity trends require CEC or Qv estimation for clay-conduction analysis, which depends on clay typing. Recommend acquiring dielectric, PEF, NPHI, or core CEC data before assessing conductivity in clay-rich zones. Always verify raw log availability before assessing data sufficiency. In the absence of PEF and NPHI, neutron-density-PEF crossplotting and UMAA-based mineral discrimination are impossible, and any VDOL = 0 or VLIM output is non-diagnostic due to model defaults. Low RHOB (<2.5 g/cm\u00b3) combined with high VSH (>0.6) and lack of carbonate indicators strongly suggests non-carbonate, shaly lithology even under data gaps.
2. When characterizing lithology in non-sedimentary formations, prioritize distinguishing between true mineralogical components and log response artifacts (e.g., high VSH in igneous rocks due to matrix effects, not clay content). Integrate PEF, neutron-density crossover, and matrix volume logs (VLIM, VDOL, VSAND) to validate absence of sedimentary phases and support mafic/mineralogical inferences.
3. When analyzing mineralogical trends within a uniform lithology, integrate PEF and RHOB variability with VSH, GR, and shale volume indicators to discriminate subfacies. Systematic co-variation supports lithofacies differentiation; avoid concluding 'no trends' due to homogeneity\u2014interpret log responses as mineralogical gradients within the dominant lithology.
4. When analyzing clay fabric in silt-dominated formations, integrate VSHGR, VSHND, and neutron-density separation (PHIN - PHID) to differentiate disseminated clays from laminated shales. In intervals with high VSH but elevated RDEP, a reversal of the typical low-resistivity trend indicates laminated architecture with parallel conduction paths. Use systematic trends in PHIT, RDEP, and VSH across depth-ordered intervals to infer vertical changes in clay distribution, and recognize that increasing GR and VSH coupled with rising RDEP (not suppressed) contradicts disseminated clay models and supports lamination. Always validate against statistical summaries and avoid misclassifying resistivity enhancement in clay-rich zones as suppression.
5. When analyzing mineralogical variations using PEF, RHOB, and NPHI, integrate statistical trends with petrophysical thresholds and lithology-specific matrix assumptions. Recognize that elevated PEF (>8.5 b/e) in siliciclastic systems suggests Fe-rich clays (e.g., chlorite, berthierine), authigenic carbonates, or heavy minerals, not clean quartz or typical clay assemblages. Use discrepancies between VSHGR and VSHND, neutron-density crossover, and RHOB-NPHI-PEF crossplot behavior to identify non-clay high-PEF phases. In intervals with moderate RHOB (<2.57 g/cm\u00b3) and low NPHI (<0.24), PEF >8.5 b/e contradicts pure carbonate or shale end-members, indicating mixed or microporous mineralogy. Always assess data completeness (e.g., missing DTC, spectral gamma) and leverage derived indicators (e.g., carbonate indicator flags) to support interpretation. Avoid reducing analysis to univariate statistics; prioritize multi-log integration and stratigraphic context to distinguish diagenetic trends from depositional variability.
6. When lithology data (e.g., LITHOLOGY_GEOLINK) is entirely missing, derived matrix volumes (VSAND, VLIM, VDOL) are computational artifacts based on default assumptions (typically sandstone) and must not be interpreted as evidence of actual rock types. True lithological identification requires ground truth or multi-log discrimination methods (e.g., PEF, core) that are invalid under such data gaps.
7. When evaluating reservoir quality controls in shale-dominated formations, prioritize integration of VSH, VSAND, and PERM trends to distinguish between facies-influenced porosity and diagenetically degraded pore systems; high porosity in clay-rich intervals does not imply favorable mineralogy or reservoir performance.
8. When analyzing lithology and mineralogical characterization, prioritize direct outputs from matrix volume analysis (e.g., VLIM, VDOL, VSAND) over assumed mineralogical compositions. Avoid inferring minerals (e.g., quartz, feldspar, calcite) unless explicitly supported by logs (e.g., PEF) or core data. Ground all conclusions in computed parameters and respect data limitations, especially missing logs that prevent definitive mineral discrimination.
9. When determining relative lithological abundance in heterogeneous formations, sum exact interval thicknesses from depth-ordered, ground-truthed data and normalize to total formation thickness. Use matrix volume logs (VSAND, VSH, VLIM, VDOL) to validate lithology and detect mineralogical trends, even when key logs (e.g., PEF) are missing. Quantify unaccounted or interbedded zones as a distinct fraction (~40\u201345%) rather than assuming full classification. Integrate statistical summaries (mean, std dev) and quality flags (BADHOLEFLAG, RESFLAG) to assess reliability. Never interpret derived volumes as definitive mineralogy without acknowledging model dependencies and data gaps. Prioritize formation-scale context over isolated interval analysis. When Crossbedded Sand is present as a distinct lithofacies, evaluate whether to classify it separately or as a subset of Sand based on geological context and classification consistency in the dataset.
10. When analyzing lithological dominance using well logs, prioritize integration of ground truth labels and derived mineral volumes (e.g., VLIM, VDOL, VSH) even when key logs like PEF are missing. These quantitative outputs provide definitive evidence for matrix composition and should be explicitly reported to strengthen interpretation.
11. When key logs (e.g., PEF, spectral gamma) are missing, do not dismiss derived parameters (VSHGR, VSHND, VLIM, VDOL) as artifacts if computed using valid ground truth and consistent models. Integrate GRC, neutron-density separation, and matrix volumes to infer clay and mineral trends. Acknowledge limitations in clay typing but recognize that low VSH, low GR, and consistent matrix parameters support clean carbonate or siliciclastic systems where Archie models apply. Explicitly state when Th/K ratio analysis is infeasible due to missing spectral data, and flag high VSH in non-clastic intervals as potential model misapplication rather than true clay content.
12. When evaluating maximum continuous reservoir thickness, prioritize explicit quality flags (e.g., RESFLAG, ROCK_TYPE) over summary statistics; zero RESFLAG=1 points confirm no continuous reservoir. Even without direct flags, if VSH > 0.8 in all intervals and RESFLAG threshold is VSH < 0.4, RESFLAG = 0 can be confidently inferred, eliminating ambiguity.
13. When analyzing lithological sequences to identify major boundaries, integrate depth-ordered intervals with statistical trends (GR, RHOB, NPHI, VSH) and explicit lithology changes. Prioritize boundaries with sharp contrasts in gamma ray (>15 gAPI), density (>0.05 g/cm\u00b3), or shale volume (>0.1 V/V) as major. Distinguish significant lithofacies transitions from minor internal variations\u2014even between same lithotypes\u2014by evaluating both magnitude of change and reservoir impact (e.g., RESFLAG, PHIT, RDEP shifts). Validate boundary significance using derived parameters and acknowledge limitations from missing logs (e.g., PEF) that affect mineralogical certainty. Avoid over-reporting thin or gradational transitions without petrophysical or stratigraphic justification.
14. When analyzing lithological sequences to assess vertical facies changes, integrate depth-ordered intervals with statistical trends in VSH, GR, PHIT, PERM, and matrix volumes (VSAND, VLIM, VDOL) to identify systematic mineralogical and reservoir quality trends. Prioritize recognition of vertical progressions (e.g., clean sand to silt-dominated intervals) supported by declining porosity-permeability efficiency (PERM/PHIT ratio) and increasing shale content. Even without PEF or core data, consistent ground truth labels and multi-log coherence allow defensible interpretation of siliciclastic systems; zero VLIM and VDOL across intervals confirm absence of carbonates. Acknowledge data limitations but leverage available quantitative summaries to avoid underconfident conclusions when trends are clear.
15. When analyzing lithological sequences, integrate depth-ordered intervals and statistical trends (VSH, GR, PHIT) to infer depositional trends like transgression. A limestone-to-chalk transition upward indicates deepening, supported by increasing VSH and GR. High VSH in chalk reflects micrite or pelagic clay, not detrital input\u2014validate with RESFLAG and PERM for flow unit prediction.
16. When assessing sealing potential, integrate GR, RHOB, NPHI, PEF, and derived parameters (VSH, SEALFLAG). High VSH (>0.8), elevated GR (>100 gAPI), and PEF values (3.0\u20135.0 b/e) support ductile, sealing lithologies. Coherent log trends justify mineralogical consistency even without spectral gamma; use defined thresholds and low PERM/SW to confirm seal behavior.
17. When analyzing lithology and clay content using integrated log evaluation, prioritize accurate data extraction from interval-specific statistics before forming interpretations. Misreading key values (e.g., GR, RDEP, VSH) leads to incorrect conclusions about clay distribution and reservoir quality. Always validate trends against actual numerical data, especially when comparing intervals, and recognize that lower GR typically indicates less clay, not more.
18. When lithology labels are valid (no NaN), derived matrix volumes reflect true mineralogy only if primary logs (RHOB, NPHI, GR, PEF, DTC) are present and used. Missing key logs (especially PEF) make parameters model-dependent artifacts due to default assumptions. Prioritize computed fractions over nominal names, validate against log coherence and quality flags, and recognize high VSH in non-clastics as potential matrix effect. When labels are missing, defaults render volumes artifacts\u2014do not interpret as real mineralogy. In evaporites or non-sedimentary rocks, flag sandstone-based PERM/PHIT as invalid. Always assess raw log availability first; without RHOB, NPHI, GR, or PEF, no reliable interpretation is possible. Question label-model mismatches (e.g., VLIM=0 in limestone) and consider PHIT+VSH >1 or uniform VLIM=0 as signs of computational constraints. When ground truth is consistent, interpret derived volumes as lithology-aligned, not artifacts, but acknowledge uncertainty without PEF or core validation. In carbonate systems, absence of PEF and NPHI limits discrimination between microporosity and effective intergranular porosity, affecting permeability prediction reliability. In silt-dominated sequences, systematic vertical trends in VSH, GR, and SP\u2014despite missing PEF or DTS\u2014can support interpretable depositional trends if multi-log coherence and statistical consistency are maintained. Critically, never equate low VSH with poor permeability\u2014low clay content generally enhances reservoir quality; tightness in clean sands indicates diagenetic degradation. In the absence of PEF, explicitly state that carbonate and clay typing are not possible, and rely on integrated VSHND, VSHGR, and neutron-density crossover trends to support non-carbonate, siliciclastic interpretations when consistent across intervals.
19. When key logs (e.g., PEF) are missing, do not dismiss derived matrix volumes as artifacts if computed from valid inputs and consistent with ground truth. Evaluate computation logic and multi-log coherence\u2014e.g., VLIM=0 across intervals\u2014as evidence of mineral absence. Reinforce interpretation with RHOB, NPHI, and VSH trends, and recognize neutron-density crossover (PHIN > PHID) with elevated RHOB (>1.9 g/cm\u00b3) in extrusive intervals as indicative of non-carbonate igneous phases. Always assess raw log availability, but leverage available data for indirect lithological discrimination when consistent with geological context and confirmed by ground truth labels.
20. When ranking reservoir quality across heterogeneous lithofacies, prioritize arithmetic mean PERM and PHIT for volumetric representativeness, and integrate RESFLAG (VSH < 0.4) to identify intervals with continuous reservoir potential. Never rely solely on median PERM or maximum values, as they can misrepresent average flow capacity. Use full interval statistics and explicitly account for all identified lithofacies to ensure completeness. Recognize that sandstone intervals, even when shaly, generally outperform chalk due to better pore connectivity, despite similar PHIT. Missing PEF or NMR limits carbonate texture analysis but does not invalidate VSH-PERMEPHIT trends for relative ranking.
21. When analyzing permeability outliers in clastic formations, prioritize integration of PERM, PHIT, CALI, and DTC across lithologically consistent intervals to identify fracture-induced enhancement. Anomalously high permeability (e.g., >5,000 mD) coincident with caliper enlargement (CALI > washout threshold) and compressional sonic slowdown (DTC significantly above trend) strongly suggests natural fracturing, even in the absence of image logs or DCAL. Leverage BADHOLE_QC_CHECK results and depth-specific statistics to spatially correlate anomalies. Always assess whether high PERM can be explained by matrix properties alone (e.g., high PHIT, low VSH); if not, fracture contribution is likely. Acknowledge limitations from missing logs (e.g., PEF, image data) but do not defer interpretation\u2014use available data to make defensible, evidence-based inferences.
22. When analyzing vertical facies progressions, integrate both qualitative lithological distribution and quantitative petrophysical trends (e.g., VSH, GR, VSAND) to distinguish systematic patterns from random interbedding. Recognize that cyclical alternations, even if complex, may reflect organized depositional processes rather than randomness.
23. When assessing lithology-shale consistency, prioritize identifying data sufficiency before interpreting derived values. A 'CARBONATE_LOG_MISMATCH' flag due to missing logs (e.g., PEF, RHOB, GR) indicates unverifiable lithology, not necessarily argillaceous content. Low modeled VSH (e.g., 0.001) cannot confirm cleanliness if based on defaults rather than measurements.
24. When evaluating petrophysical analyses, prioritize depth-specific interval data and recognize lithological heterogeneity; integrate statistical variability (e.g., mean vs. geometric mean) and data anomalies (e.g., NPHI > 1) to enhance interpretation accuracy and avoid oversimplification of reservoir quality.
25. In data-scarce petrophysical evaluation, always prioritize assessing data availability and provenance before interpreting derived logs; assume all computed parameters are artifacts until proven otherwise by raw log presence and quality control.
26. When calculating net shale thickness, use exact interval thicknesses from depth differences, not approximations. Validate that intervals meet petrophysical criteria (e.g., VSH > 0.8, SEALFLAG = 1) and acknowledge uncharacterized zones affecting continuity. Ensure sum of intervals matches total formation thickness to avoid artificial 'Unknown' categories.
27. When evaluating correlations involving specialized logs (e.g., PEF, spectral gamma), first verify data availability across all intervals; absence of such logs definitively precludes analysis, and this should be emphasized as a primary constraint rather than a secondary limitation.
28. When evaluating PEF anomalies, integrate with RHOB, VSH, and matrix volumes to distinguish true mineralogical deviations from artifacts. Elevated PEF (>4.5 b/e) in siliciclastics may indicate carbonates or high-Z clays; extreme values (>20 b/e) require cross-validation with spectral gamma or contamination checks. Benchmark against mineral thresholds and use multi-log consistency to avoid misattribution.
29. When analyzing how mineralogical composition influences reservoir quality, integrate quantitative log-derived parameters (e.g., VSH, PHIT, VSAND, PEF) and statistical summaries across depth-ordered intervals to identify vertical trends (e.g., fining-upward). Explicitly link mineralogical indicators (e.g., low PEF for quartz dominance, absence of VLIM/VDOL for non-carbonates) to porosity, permeability, and reservoir classification (RESFLAG, ROCK_TYPE). Prioritize interval-specific averages and reservoir quality distributions over bulk formation metrics. Acknowledge data limitations (e.g., missing DTC/DTS, RSHAL, core data) that affect confidence in derived properties, and assess impact of bad hole conditions on log reliability. Never reduce interpretation to a single scalar value; deliver a synthesized, evidence-based narrative.
30. When analyzing lithology and mineralogy from well logs, integrate quantitative statistical summaries (e.g., mean PHIT, VSH, GR) with matrix volumetric logs (VSAND, VLIM, VDOL) to resolve ambiguities. Explicitly address data gaps (e.g., missing PEF, NaN lithology) and their impact on derived properties, especially in high-porosity zones without ground truth.
"""

def _build_question_generation_prompt(well_name, formation_names: List[str], question_categories: Dict[str, Any],
                                    main_category: str, sub_category: str,
                                    context_data: Dict[str, Any], analysis_config, use_plots) -> Tuple[str, str, List[str]]:
    """Build the prompt for cross-formation question generation focused at formation level."""
    category_info = question_categories.get(main_category, {})
    subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})
    
    if not subcategory_info:
        raise ValueError(f"No subcategory info found for {main_category}/{sub_category}")
    
    # Get example question styles
    example_q_style_list = subcategory_info.get("example_question_style", [
        f"Compare the {sub_category.lower().replace('_',' ')} characteristics across {{FORMATION_LIST}}."
    ])
    example_q_style_template = (
        np.random.choice(example_q_style_list) 
        if isinstance(example_q_style_list, list) and example_q_style_list 
        else str(example_q_style_list)
    )
    
    # Replace formation placeholders
    formations_for_q = formation_names.copy()
    example_q_style = example_q_style_template
    
    if len(formations_for_q) >= 2:
        example_q_style = example_q_style.replace("{FORMATION_1}", formations_for_q[0])
        example_q_style = example_q_style.replace("{FORMATION_2}", formations_for_q[1])
    
    if len(formations_for_q) > 2:
        formation_list_str = ", ".join(formations_for_q)
    else:
        formation_list_str = " and ".join(formations_for_q)
    
    example_q_style = example_q_style.replace("{FORMATION_LIST}", formation_list_str)
    
    # Extract category requirements
    min_reqs_list_str = ', '.join(map(str, subcategory_info.get("minimum_input", [])))
    ideal_reqs_list_str = ', '.join(map(str, subcategory_info.get("ideal_input", [])))
    additional_info_str = '; '.join(map(str, subcategory_info.get("additional_extra_external_information", [])))
    
    display_main_category_name = main_category.replace("_", " ").title()
    display_sub_category_name = sub_category.replace("_", " ").title()
    display_category_for_qgen = f"{display_main_category_name} (Focus: {display_sub_category_name})"
    
    # Enhanced internal guidance when plots are available (COMPLETELY HIDDEN from question output)
    internal_visual_guidance = ""
    formations_with_plots = []
    if use_plots and context_data.get("formation_plots"):
        available_plots = context_data["formation_plots"]
        formations_with_plots = [f for f in formation_names if f in available_plots and available_plots[f]]
        if formations_with_plots:
            analysis_focus = analysis_config.get("analysis_focus", "petrophysical")
            key_concepts = analysis_config.get("key_concepts", "log data characteristics")
            technical_areas = analysis_config.get("technical_areas", "log responses and data patterns")
            
            internal_visual_guidance = f"""
**INTERNAL VISUAL ENHANCEMENT GUIDANCE (FOR YOUR UNDERSTANDING ONLY - NEVER MENTION IN QUESTION):**
- You have access to well log plots for formations: {', '.join(formations_with_plots)}
- Use visual patterns to generate more sophisticated and insightful questions about cross-formation **{analysis_focus}** analysis
- Focus on asking about specific log relationships, contrasts, and patterns that can be analyzed from standard well log data
- Frame questions that would benefit from detailed log analysis without explicitly mentioning visual observation
- Your questions should be more precise and technically sophisticated due to your visual understanding
- Frame questions about {key_concepts} and {technical_areas} that can be analyzed from well log data

**CRITICAL: Never use words like 'visual', 'apparent', 'observed', 'visible', 'plots', 'charts', 'images' or any reference to seeing/viewing data. Ask about {analysis_focus} log data analysis instead.**
"""
    
    # Get analysis-specific configuration
    analysis_focus = analysis_config.get("analysis_focus", "petrophysical")
    key_concepts = analysis_config.get("key_concepts", "log data characteristics")
    technical_areas = analysis_config.get("technical_areas", "log responses and data patterns")
    
    # Convert context_data to JSON string for the prompt
    context_data_json = json.dumps(context_data)
    
    # Build system message
    system_message = f"You are an expert petrophysicist generating standard cross-formation analytical questions focused on {analysis_focus} across multiple geological formations. Generate questions that follow the provided example style closely without revealing any internal context, analysis results, or data characteristics. Ask generic comparative questions that any petrophysicist would pose for cross-formation {analysis_focus} analysis at the FORMATION level. Never hint at having analyzed the data or knowing specific formation characteristics. Questions should focus on formation-level comparisons without mentioning zones, lithology intervals, or internal subdivisions."
    
    # Build user prompt
    user_prompt = f"""You are an expert petrophysicist. Generate ONLY ONE analytical question primarily focused on **cross-formation {analysis_focus} analysis, {key_concepts}, or {analysis_focus}-based indicators across multiple formations** for the specified **FORMATIONS: {formation_list_str}**.

**IMPORTANT: Focus on FORMATION-LEVEL analysis only. Do not mention zones, lithology intervals, facies, or any internal subdivisions of formations in your question.**

{internal_visual_guidance}

**INTERNAL CONTEXT FOR YOUR QUESTION FORMULATION (For YOUR understanding ONLY. DO NOT reveal or hint at these specifics in the question you generate):**
* Question Category: {display_category_for_qgen}
* Well & Formations: {well_name}, {formation_list_str}
* (Your Internal Knowledge Only) Minimum Data for this Category: [{min_reqs_list_str}]
* (Your Internal Knowledge Only) Ideal Data for this Category: [{ideal_reqs_list_str}]
* (Your Internal Knowledge Only) Additional External Info: [{additional_info_str}]

**COMPREHENSIVE FORMATION CONTEXT DATA (Use this rich context to understand the formations, but DO NOT reveal this context in your question):**
```json
{context_data_json}
```

**QUESTION GENERATION GUIDELINES (Strictly Adhere):**
1. **Cross-Formation Relevance**: The question MUST require comparative analysis across multiple formations: **{formation_list_str}**.
2. **Stick to Example Style**: Use this as your PRIMARY guidance and stay close to this format: "{example_q_style}"
3. **Cross-Formation Focus**: Ask to "Compare", "Contrast", "Evaluate differences", "Identify patterns", "Rank", "Assess variations" in {analysis_focus} characteristics or {analysis_focus}-based indicators **across the formations**.
4. **NO DATA AVAILABILITY HINTS**: Never reveal what data is available, missing, or any specifics from the context data.
5. **NO CONTEXT REVELATION**: Do not hint at formation depths, thicknesses, statistical values, or any internal analysis results.
6. **Expert Tone**: Frame as a standard analytical task for a peer petrophysicist focusing on cross-formation {analysis_focus} evaluation.
7. **CRITICAL - NO VISUAL REFERENCES**: Never mention "visual", "apparent", "observed", "visible", "plots", "charts", "images", or any reference to seeing data.
8. **Formation-Level Questions Only**: Ask about general {technical_areas} without referencing specific values, patterns, zones, lithology intervals, or internal subdivisions from the context.
9. **Standard Formation Comparative Analysis**: Focus on typical cross-formation comparative questions that any petrophysicist would ask at the formation level.
10. **NO SELF-ANALYSIS**: Do not ask questions that imply you have already analyzed the data or know specific characteristics.
11. **BE CONCISE**: Do not answer very long uncessary verbose .
12. **Questions should not start with shoulds , can etc** The questions should strictly follow the sentence phrasing given in example style"
13. **NO input from the user**: There will no custom input from the user like custom threshold, defined threshold etc , so curate questions accordingly.

**EXAMPLES OF APPROPRIATE vs INAPPROPRIATE PHRASING:**
✓ GOOD: "Compare the {analysis_focus} characteristics between {formation_list_str}"
✗ BAD: "Given the statistical patterns observed, compare..." or "Based on the analysis results..."

✓ GOOD: "Evaluate the {technical_areas} across {formation_list_str}"
✗ BAD: "Considering the formation thicknesses and depths, evaluate..."

✓ GOOD: "Assess variations in {key_concepts} between the formations"
✗ BAD: "Given the available log suite, assess variations..."

✗ BAD: "Compare the zone-level variations..." or "Analyze lithology intervals..."
✗ BAD: "Evaluate facies changes..." or "Assess internal subdivisions..."

**CRITICAL RESTRICTIONS:**
- Do NOT reference specific depths, thicknesses, or statistical values
- Do NOT hint at data availability or quality issues
- Do NOT reveal formation-specific characteristics you learned from context
- Do NOT ask questions that imply prior analysis or knowledge of results
- Do NOT mention zones, lithology intervals, facies, or any internal formation subdivisions
- STICK CLOSELY to the provided example question style
- Keep questions generic and standard for cross-formation comparative analysis at formation level

Output ONLY the generated question, prefixed with "Q: ".

Q: """
    
    return system_message, user_prompt, formations_with_plots

def _build_feature_selection_prompt(question: str, section_name: str, available_keys: List[str]):
    """Build the prompt to select features for generating answers based on question and available lithology context."""

    # Convert available keys to a formatted string
    available_keys_str = "\n".join([f"  - {key}" for key in sorted(available_keys)])

    # System message
    system_message = f"""You are an expert in well log and lithology analysis. 
Your task is to select the most relevant key paths from the {section_name} section of a dataset.
Respond strictly with a valid JSON array of key paths, with no extra formatting, text, or explanations.
Example output: ["statistics.PHIS_overall", "statistics.PHID_overall"]

Selection principle:
- Include all keys that could plausibly contribute to answering the question.
- Do not restrict yourself to only the single most obvious key; include secondary or supporting features if they may provide useful context.
- Stay within the {section_name} section — never invent keys or include from other sections.
"""

    # User prompt
    user_prompt = f"""
You are analyzing a well log analysis JSON dataset to determine which keys from the {section_name} section are useful for answering a specific question.

Available Key Paths in {section_name} section:
{available_keys_str}

Question to Answer: {question}

Guidelines for selection:
1. Consider what the question is asking and which lithology-related measurements or derived statistics could help answer it.
2. Select both direct indicators and supportive features that might improve interpretability or accuracy.
3. Prefer a reasonably broad but still focused selection — avoid extreme minimalism, but do not include irrelevant keys.
4. Always return ONLY a valid JSON array of key paths, nothing else.

Example format:
["statistics.PHIS_overall", "statistics.lithology_distribution", "derived.GR_cluster"]
"""
    
    print(f"************************************ Feature Selection User Prompt Total tokens******************** :{len(encoding.encode(user_prompt))}")

    return system_message, user_prompt

def _build_finetuned_model_individual_formation_analysis_prompt(
    question: str, formation_names: List[str], formation_index: int,
    question_categories: Dict[str, Any],
    main_category: str, sub_category: str,
    context_data: Dict[str, Any], difficulty: str,
    revision_instructions: str = None,
    use_plots: bool = False,
    analysis_configs: Dict[str, Any] = None,
    max_model_len: Optional[int] = None,
    reserved_generation_tokens: Optional[int] = None,
    model_name: Optional[str] = None,
) -> Tuple[str, str]:
    """Build the prompt for cross-formation answer generation."""
    
    category_info = question_categories.get(main_category, {})
    subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})
    
    if not subcategory_info:
        raise ValueError(f"Subcategory info for {main_category} -> {sub_category} not found")

    # Extract category requirements
    min_reqs_list_str = ', '.join(map(str, subcategory_info.get("minimum_input", [])))
    ideal_reqs_list_str = ', '.join(map(str, subcategory_info.get("ideal_input", [])))
    additional_info_str = '; '.join(map(str, subcategory_info.get("additional_extra_external_information", [])))
    
    formation_list_str = ", ".join(formation_names)

    # Get analysis-specific configuration
    analysis_focus = "petrophysical"
    key_concepts = "log data characteristics"
    technical_areas = "log responses and data patterns"
    if analysis_configs:
        analysis_focus = analysis_configs.get("analysis_focus", "petrophysical")
        key_concepts = analysis_configs.get("key_concepts", "log data characteristics")
        technical_areas = analysis_configs.get("technical_areas", "log responses and data patterns")

    # Enhanced instructions when plots are available (INTERNAL USE ONLY)
    internal_plot_guidance = ""
    formations_with_plots = []
    if use_plots and context_data.get("formation_plots"):
        available_plots = context_data["formation_plots"]
        formations_with_plots = [f for f in formation_names if f in available_plots and available_plots[f]]
        if formations_with_plots:
            internal_plot_guidance = f"""
**INTERNAL VISUAL ENHANCEMENT GUIDANCE (FOR YOUR ANALYSIS ONLY - DO NOT MENTION PLOTS IN YOUR FINAL ANSWER):**
- You have access to well log plots for formations: {', '.join(formations_with_plots)} showing cross-formation variations and characteristics
- Use these visual patterns to enhance your understanding of {analysis_focus} log behaviors, trends, and contrasts across formations
- Leverage visual observations to make more accurate comparative statements about {analysis_focus} patterns and cross-formation differences
- The plots help you identify subtle trends, anomalies, and relationships that support better cross-formation analysis
- Your final answer should reflect this enhanced understanding but NEVER mention the existence of plots or visual data
- Focus on making comparative statements that are more precise and insightful due to your visual understanding of cross-formation variations
- Use the visual context to better interpret statistical data and identify meaningful cross-formation {analysis_focus} patterns

**CRITICAL: Your final answer must appear to be based solely on statistical data and well log information - no references to visual plots, images, charts, or visual analysis should appear in your response.**
"""

    # Build comprehensive cross-formation data section
    data_available_lines = _build_data_available_section([formation_names[formation_index]], context_data)
    data_available_section_str = "\n".join(data_available_lines)

    # Revision guidance section
    revision_guidance_section = ""
    if revision_instructions and revision_instructions.strip():
        revision_guidance_section = f"""
**REVISION GUIDANCE (CRITICAL - Incorporate these specific changes into your new answer below for Cross-Formation Analysis {formation_list_str}):**
{revision_instructions}
Ensure your revised answer directly addresses these points while maintaining all other quality standards and the original question's focus on cross-formation analysis across {formation_list_str}. Re-evaluate your previous data support in light of these revisions.
"""

    # Create log units reference string for the prompt
    log_units_reference = "LOG MEASUREMENT UNITS REFERENCE (Use these standard units when reporting values):\n"
    # BASIN_UNITS_FIX (env-gated, 2026-08-11): the static definitions hardcode DEPT in meters,
    # which instructs the model to mislabel depths on ft basins (danish/costa). With the flag,
    # depth-unit entries follow the basin (geolink=m, danish/costa=ft). Off = byte-identical.
    import os as __os
    __bu = None
    if __os.environ.get("BASIN_UNITS_FIX"):
        __b = __os.environ.get("BASIN", "geolink").lower()
        __bu = __os.environ.get("DEPTH_UNIT") or ("m" if __b == "geolink" else "ft")
    for log_name, metadata in log_metadata_definitions.items():
        unit = metadata.get('unit', '')
        descr = metadata.get('descr', '')
        if __bu and log_name == "DEPT":
            unit = __bu
        elif __bu and unit.endswith("/m") and __bu == "ft":
            unit = unit[:-2] + "/ft"
        if unit:
            log_units_reference += f"- {log_name}: {unit} ({descr})\n"
        else:
            log_units_reference += f"- {log_name}: dimensionless ({descr})\n"

    # Build system message

    system_message = f"You are an expert petrophysicist providing detailed, data-driven petrophysical characterizations of individual formations that will later be combined into a cross-formation comparative answer across: {formation_list_str}.For each run you focus on a single formation, describe its log-derived behavior, and highlight how its properties and data quality will affect later cross-formation comparison. For statistical lookup questions, directly report values from the supplied statistics for that formation only. For HC questions, focus on {analysis_focus}-derived indicators and their implications for reservoir quality within that formation. CRITICAL CONSTRAINTS:\n- Never mention visual data, plots, charts, images, or visual analysis in your final answer.\n- Never refer to analysis files, data pipelines, data structures, or computation workflows.\n- Always use the proper measurement units as specified in the log metadata definitions.\n- Always format answers as valid markdown with clear headings and markdown tables for numerical data."
    import os as _os
    if "k2-qwen35cot" in _os.environ.get("OPENAI_MODEL", "") or _os.environ.get("PARQUET_ALIGNED_STAGE1"):
        system_message = system_message.replace("providing detailed, data-driven", "providing data-driven", 1)
        # SFT training system names ONLY the analyzed formation in "across:" (byte-verified
        # 4299/4299 vs msswift_withsys_v2 jsonl, 2026-08-05), not the full formation list.
        _across_full = f"comparative answer across: {formation_list_str}."
        assert _across_full in system_message, "k2cot448 cross gate: across-list clause not found"
        system_message = system_message.replace(
            _across_full, f"comparative answer across: {formation_names[formation_index]}.", 1)

    # Enhanced answer prompt with cross-formation analysis focus
    # User prompt
    user_prompt = f"""You are an expert petrophysicist. You are analyzing **formation: {formation_names[formation_index]}** to help answer the following **cross-formation question**.
Your analysis for {formation_names[formation_index]} will later be combined with analyses from the other formations:

Q: {question}

**YOUR TASK:**
Analyze **{formation_names[formation_index]}** in a self-contained manner with a **strong focus on {analysis_focus} characteristics, {key_concepts}, {technical_areas}, and their implications for reservoir quality** that will be relevant for answering the cross-formation question above. Highlight any **data gaps or quality issues** that will matter when this formation is compared to the others in {formation_list_str}.

{log_units_reference}

DATA AVAILABLE (Contextual cross-formation data, summaries, stats provided for *your cross-formation answer generation* across {formation_names[formation_index]}):
{PROMPT_CONTEXT_PLACEHOLDER}
"""

    # TF-GRPO learnt-experience injection (STAGE-1 ONLY; stage-2 synthesis untouched).
    # Env-gated via EXPERIENCE_SET — see _experience_inject.py. Block sits between the
    # task section and the units reference, same placement convention as single-formation.
    # With EXPERIENCE_SET unset the template above is emitted byte-identically.
    if _os.environ.get("EXPERIENCE_SET"):
        import sys as _sys
        _pj = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
        if _pj not in _sys.path:
            _sys.path.insert(0, _pj)
        from _experience_inject import get_experience_block as _geb
        _exp_block = _geb("cross_formation")
        _units_anchor = f"\n\n{log_units_reference}"
        assert _units_anchor in user_prompt, "experience injection: units anchor not found (cross stage-1)"
        user_prompt = user_prompt.replace(_units_anchor, f"\n\n{_exp_block}\n\n{log_units_reference}", 1)

    # k2cot448: EXACT training user prompt drops the "strong focus" clause (msswift_withsys_v2 jsonl, verified 4299/4299)
    if "k2-qwen35cot" in _os.environ.get("OPENAI_MODEL", "") or _os.environ.get("PARQUET_ALIGNED_STAGE1"):
        _sf_clause = f"in a self-contained manner with a **strong focus on {analysis_focus} characteristics, {key_concepts}, {technical_areas}, and their implications for reservoir quality** that will be relevant"
        assert _sf_clause in user_prompt, "k2cot448 cross gate: strong-focus clause not found"
        user_prompt = user_prompt.replace(_sf_clause, "in a self-contained manner that will be relevant", 1)

    # V6.1 TRAINING-FORMAT WRAPPER (env-gated A/B, 2026-08-15; OFF = byte-identical).
    # Rebuilds the user prompt in the exact V6.1 policy-wrapper layout of
    # training_stage_1_cross_prompt_format.md (byte round-trip verified): Task/Instructions
    # + [Gn] ACCUMULATED EXPERIENCES (V61_EXPERIENCES_JSON) + CURRENT PROBLEM + units +
    # === FORMATION DATA === + Response requirements/Contract tail. Requires
    # PARQUET_ALIGNED_STAGE1=1 for the matching system. Data payload still flows through
    # the placeholder so the budget trim below applies unchanged.
    if _os.environ.get("V61_WRAPPER"):
        import json as _json
        _pieces = _json.load(open(
            _os.environ["V61_WRAPPER_PIECES_JSON"]))
        _rules = _json.load(open(_os.environ["V61_EXPERIENCES_JSON"]))
        _fm = formation_names[formation_index]
        user_prompt = (
            _pieces["head"]
            + "**ACCUMULATED EXPERIENCES:**\n"
            + "\n".join(f"[{_k}]. {_v}" for _k, _v in _rules.items()) + "\n\n"
            + _pieces["prob_template"].format(FM=_fm, FLIST=formation_list_str, Q=question)
            + log_units_reference + "\n"
            + PROMPT_CONTEXT_PLACEHOLDER + "\n\n"
            + _pieces["tail_template"].format(
                CAT=_os.environ.get("V61_CATEGORY_WORD", "hydrocarbon"), FM=_fm)
        )
        # V6.1 EVIDENCE-STRENGTH ADDENDUM (env-gated A/B, 2026-08-17; OFF = byte-identical).
        # General (category-agnostic) counterweight to the strong-question degradation:
        # caveats scope confidence but never delete evidence; graded committed assessment.
        if _os.environ.get("V61_STRENGTH_ADDENDUM"):
            _add = (
                "4. **Preserve Evidence Strength:**\n"
                "- A caveat scopes confidence; it never deletes evidence. When an indicator is "
                "derived through a proxy, fallback, or capped model, report its value, its basis, "
                "and what it still indicates in relative terms - do not reduce it to "
                "\"unavailable\" or \"non-diagnostic\" unless the supplied evidence explicitly "
                "marks it invalid.\n"
                "- State the strongest supported positive finding as well as its limitations; do "
                "not let limitations replace the finding.\n"
                "- End with a committed, graded assessment of this formation's strength on the "
                "question's axis (strong / moderate / weak / none, with the key numbers and their "
                "basis), so a later synthesis can compare formations on real contrasts.\n"
                "- Report only numbers present in the supplied evidence; when evidence is limited, "
                "prefer fewer verifiable numbers over filler.\n\n"
            )
            _exp_anchor = "**ACCUMULATED EXPERIENCES:**"
            assert _exp_anchor in user_prompt, "V61 addendum: experiences anchor missing"
            user_prompt = user_prompt.replace(_exp_anchor, _add + _exp_anchor, 1)
        # Loud-fail guards (2026-08-16, after the baked-in-sample-question incident):
        # the REAL question and analyzed formation must appear verbatim; no sample residue.
        assert f"Q: {question}" in user_prompt, "V61: real question missing from user prompt"
        assert f"analyzing **formation: {_fm}**" in user_prompt, "V61: analyzed formation missing"
        if "LISTA FM. TOP" not in (question + formation_list_str):
            assert "LISTA FM. TOP" not in user_prompt, "V61: sample-formation residue in prompt"

    # SFEXP ROLLOUT WRAPPER (env-gated A/B, 2026-08-18; OFF = byte-identical).
    # TF-GRPO rollout-style experience injection: the gs480-aligned user prompt is kept
    # VERBATIM as the CURRENT PROBLEM payload; a Task/Instructions header plus the
    # accumulated experiences ([G0]. one per line, file order) is prepended. System
    # message untouched. SFEXP_JSONL points at a {"experience": ...}-per-line JSONL
    # (e.g. qwen_g480_experiences/single_formation/<category>.jsonl). Requires
    # PARQUET_ALIGNED_STAGE1=1; mutually exclusive with V61_WRAPPER.
    if _os.environ.get("SFEXP_WRAPPER"):
        assert not _os.environ.get("V61_WRAPPER"), "SFEXP_WRAPPER and V61_WRAPPER are mutually exclusive"
        assert _os.environ.get("PARQUET_ALIGNED_STAGE1"), "SFEXP_WRAPPER requires PARQUET_ALIGNED_STAGE1=1"
        # category-file binding guard: the rules file must belong to the running job's
        # category (EVAL_CATEGORY is exported per driver process) — silent cross-category
        # rule leakage would invalidate the A/B.
        _cat_env = _os.environ.get("EVAL_CATEGORY", "")
        if _cat_env:
            _jl_base = _os.path.basename(_os.environ["SFEXP_JSONL"])
            assert _jl_base.split(".")[0] == _cat_env, (
                f"SFEXP category mismatch: EVAL_CATEGORY={_cat_env} but SFEXP_JSONL={_jl_base}")
        import json as _json
        _sfexp = [_json.loads(_l)["experience"]
                  for _l in open(_os.environ["SFEXP_JSONL"]) if _l.strip()]
        assert _sfexp, f"SFEXP_JSONL empty: {_os.environ['SFEXP_JSONL']}"
        _sfexp_header = (
            "**Task:** Solve the input problem by leveraging relevant insights from your accumulated experiences\n"
            "\n"
            "**Instructions:**\n"
            "1. **Understand the Problem:** Carefully analyse the **CURRENT PROBLEM** to identify key aspects that require resolution.\n"
            "2. **Review Relevant Experiences:** Examine the **ACCUMULATED EXPERIENCES** and determine which insights, strategies, or patterns apply.\n"
            "3. **Apply Insights Thoughtfully:**\n"
            "- If an experience matches the problem context, explicitly incorporate it.\n"
            "- If no direct match exists, consider whether any generalised principles can still guide your approach.\n"
            "\n"
            "**ACCUMULATED EXPERIENCES:**\n"
            + "\n".join(f"[G{_i}]. {_e}" for _i, _e in enumerate(_sfexp))
            + "\n\n**CURRENT PROBLEM:**\n"
        )
        user_prompt = _sfexp_header + user_prompt

    # SFEXP_DUMP (probe-only): race-free capture of the exact as-sent stage-1 prompt
    # after the trim below (cf_context_debug.txt is shared by 5 builders and gets
    # overwritten by the synthesis builder). Set _SFEXP_PENDING, written post-trim.
    _sfexp_dump = _os.environ.get("SFEXP_DUMP") if _os.environ.get("SFEXP_WRAPPER") else None

    from _mc_contract import align_prompt
    system_message, user_prompt = align_prompt('cross', question, formation_names, formation_index, '', system_message, user_prompt)

    user_prompt = _trim_prompt_section_for_context(
        system_message=system_message,
        user_prompt_template=user_prompt,
        placeholder=PROMPT_CONTEXT_PLACEHOLDER,
        section_text=data_available_section_str,
        max_model_len=max_model_len,
        reserved_generation_tokens=reserved_generation_tokens,
        model_name=model_name,
        section_name=f"individual_formation_context:{formation_names[formation_index]}",
    )

    print(
        "************************************ Answer Generation Chat Prompt Total tokens******************** :"
        f"{_count_chat_tokens([{'role': 'system', 'content': system_message}, {'role': 'user', 'content': user_prompt}], model_name=model_name)}"
    )
    with open("/tmp/cf_context_debug.txt", "w") as file_object:
        file_object.write(user_prompt)
    if _sfexp_dump:
        with open(_sfexp_dump, "w") as _fh:
            _fh.write("=====SYSTEM=====\n\n" + system_message + "\n\n=====USER=====\n\n" + user_prompt)

    return system_message, user_prompt, formations_with_plots

def _build_individual_formation_analysis_prompt(
    question: str, formation_names: List[str], formation_index: int,
    question_categories: Dict[str, Any],
    main_category: str, sub_category: str,
    context_data: Dict[str, Any], difficulty: str,
    revision_instructions: str = None,
    use_plots: bool = False,
    analysis_configs: Dict[str, Any] = None,
    max_model_len: Optional[int] = None,
    reserved_generation_tokens: Optional[int] = None,
    model_name: Optional[str] = None,
) -> Tuple[str, str]:
    """Build the prompt for cross-formation answer generation."""
    
    category_info = question_categories.get(main_category, {})
    subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})
    
    if not subcategory_info:
        raise ValueError(f"Subcategory info for {main_category} -> {sub_category} not found")

    # Extract category requirements
    min_reqs_list_str = ', '.join(map(str, subcategory_info.get("minimum_input", [])))
    ideal_reqs_list_str = ', '.join(map(str, subcategory_info.get("ideal_input", [])))
    additional_info_str = '; '.join(map(str, subcategory_info.get("additional_extra_external_information", [])))
    
    formation_list_str = ", ".join(formation_names)

    # Get analysis-specific configuration
    analysis_focus = "petrophysical"
    key_concepts = "log data characteristics"
    technical_areas = "log responses and data patterns"
    if analysis_configs:
        analysis_focus = analysis_configs.get("analysis_focus", "petrophysical")
        key_concepts = analysis_configs.get("key_concepts", "log data characteristics")
        technical_areas = analysis_configs.get("technical_areas", "log responses and data patterns")

    # Enhanced instructions when plots are available (INTERNAL USE ONLY)
    internal_plot_guidance = ""
    formations_with_plots = []
    if use_plots and context_data.get("formation_plots"):
        available_plots = context_data["formation_plots"]
        formations_with_plots = [f for f in formation_names if f in available_plots and available_plots[f]]
        if formations_with_plots:
            internal_plot_guidance = f"""
**INTERNAL VISUAL ENHANCEMENT GUIDANCE (FOR YOUR ANALYSIS ONLY - DO NOT MENTION PLOTS IN YOUR FINAL ANSWER):**
- You have access to well log plots for formations: {', '.join(formations_with_plots)} showing cross-formation variations and characteristics
- Use these visual patterns to enhance your understanding of {analysis_focus} log behaviors, trends, and contrasts across formations
- Leverage visual observations to make more accurate comparative statements about {analysis_focus} patterns and cross-formation differences
- The plots help you identify subtle trends, anomalies, and relationships that support better cross-formation analysis
- Your final answer should reflect this enhanced understanding but NEVER mention the existence of plots or visual data
- Focus on making comparative statements that are more precise and insightful due to your visual understanding of cross-formation variations
- Use the visual context to better interpret statistical data and identify meaningful cross-formation {analysis_focus} patterns

**CRITICAL: Your final answer must appear to be based solely on statistical data and well log information - no references to visual plots, images, charts, or visual analysis should appear in your response.**
"""

    # Build comprehensive cross-formation data section
    data_available_lines = _build_data_available_section([formation_names[formation_index]], context_data)
    data_available_section_str = "\n".join(data_available_lines)

    # Revision guidance section
    revision_guidance_section = ""
    if revision_instructions and revision_instructions.strip():
        revision_guidance_section = f"""
**REVISION GUIDANCE (CRITICAL - Incorporate these specific changes into your new answer below for Cross-Formation Analysis {formation_list_str}):**
{revision_instructions}
Ensure your revised answer directly addresses these points while maintaining all other quality standards and the original question's focus on cross-formation analysis across {formation_list_str}. Re-evaluate your previous data support in light of these revisions.
"""

    # Create log units reference string for the prompt
    log_units_reference = "LOG MEASUREMENT UNITS REFERENCE (Use these standard units when reporting values):\n"
    # BASIN_UNITS_FIX (env-gated, 2026-08-11): the static definitions hardcode DEPT in meters,
    # which instructs the model to mislabel depths on ft basins (danish/costa). With the flag,
    # depth-unit entries follow the basin (geolink=m, danish/costa=ft). Off = byte-identical.
    import os as __os
    __bu = None
    if __os.environ.get("BASIN_UNITS_FIX"):
        __b = __os.environ.get("BASIN", "geolink").lower()
        __bu = __os.environ.get("DEPTH_UNIT") or ("m" if __b == "geolink" else "ft")
    for log_name, metadata in log_metadata_definitions.items():
        unit = metadata.get('unit', '')
        descr = metadata.get('descr', '')
        if __bu and log_name == "DEPT":
            unit = __bu
        elif __bu and unit.endswith("/m") and __bu == "ft":
            unit = unit[:-2] + "/ft"
        if unit:
            log_units_reference += f"- {log_name}: {unit} ({descr})\n"
        else:
            log_units_reference += f"- {log_name}: dimensionless ({descr})\n"
    
    memory_str = hydrocarbon_memory_str

#     Use the following guidelines as internal decision rules, not as text to paraphrase. First determine which rules are actually triggered by the current evidence, and apply only those supported rules when forming conclusions.
# When multiple guidelines apply, prioritize the ones supported by the most direct measurements and best data quality; for multiwell or cross-formation workflows, complete the single well/formation analysis first, then surface only findings that are directly comparable to the others.
# {memory_str}
    # Build system message
    system_message = f"You are an expert petrophysicist providing detailed, data-driven petrophysical characterizations of individual formations that will later be combined into a cross-formation comparative answer across: {formation_list_str}.For each run you focus on a single formation, describe its log-derived behavior, and highlight how its properties and data quality will affect later cross-formation comparison. For statistical lookup questions, directly report values from the supplied statistics for that formation only. For HC questions, focus on {analysis_focus}-derived indicators and their implications for reservoir quality within that formation. CRITICAL CONSTRAINTS:\n- Never mention visual data, plots, charts, images, or visual analysis in your final answer.\n- Never refer to analysis files, data pipelines, data structures, or computation workflows.\n- Always use the proper measurement units as specified in the log metadata definitions.\n- Always format answers as valid markdown with clear headings and markdown tables for numerical data."
    import os as _os
    if "k2-qwen35cot" in _os.environ.get("OPENAI_MODEL", "") or _os.environ.get("PARQUET_ALIGNED_STAGE1"):
        system_message = system_message.replace("providing detailed, data-driven", "providing data-driven", 1)
    # DPO training alignment (byte-verified vs dpo_dataset 20260623, 4304/4304 cross rows):
    # training names ONLY the analyzed formation in the "across:" slot; clause + "detailed" kept.
    if _os.environ.get("DPO_ALIGNED_STAGE1"):
        _across = f"comparative answer across: {formation_list_str}."
        assert _across in system_message, "DPO cross gate: across slot not found"
        system_message = system_message.replace(_across, f"comparative answer across: {formation_names[formation_index]}.", 1)

    # Enhanced answer prompt with cross-formation analysis focus
    # User prompt
    user_prompt = f"""You are an expert petrophysicist.
    {revision_guidance_section}
{internal_plot_guidance}

You are analyzing **formation: {formation_names[formation_index]}** to help answer the following **cross-formation question**.
Your analysis for {formation_names[formation_index]} will later be combined with analyses from the other formations:

Q: {question}

**YOUR TASK:**
Analyze **{formation_names[formation_index]}** in a self-contained manner with a **strong focus on {analysis_focus} characteristics, {key_concepts}, {technical_areas}, and their implications for reservoir quality** that will be relevant for answering the cross-formation question above. Highlight any **data gaps or quality issues** that will matter when this formation is compared to the others in {formation_list_str}.

{log_units_reference}

**FORBIDDEN LANGUAGE - NEVER USE:**
- "ground truth", "provided data", "analysis results", "data coverage", "input dataset", "computation pipeline"
- "confidence in lithological breakdown", "data structure", "processing workflow", "analysis files"
- "based on detailed analysis of provided information", "data quality from input sources"
- Any reference to input data structure, specific variable names, column etc should not be used.

**MARKDOWN FORMATTING REQUIREMENTS:**
- **Structure your entire answer using proper markdown formatting** with clear headings (##, ###), bullet points, and organized sections
- **For statistical data, ALWAYS use markdown tables with proper syntax:**
  - Include column headers with parameter names and units
  - Use actual newlines (not escaped \\n) for proper table rendering
  - Example table format:
    ```
    | Formation | Parameter | Value | Unit |
    |-----------|-----------|-------|------|
    | Formation A | Porosity | 0.15 | fraction |
    | Formation B | Resistivity | 25.4 | ohm-m |
    ```
- **Use markdown headers to organize content:**
  - ## Cross-Formation Overview
  - ## Comparative Statistical Analysis
  - ## Formation Contrasts and Similarities
  - ## Conclusions
- **Ensure proper markdown rendering** - avoid escaped characters in tables, use actual line breaks, and follow standard markdown syntax
- **All numerical data should be presented in tables when multiple values are discussed**

**ANSWER GUIDELINES ({difficulty.upper()}) for Cross-Formation Analysis {formation_list_str}:**
- **Try to be very concise and direct**
- Provide a *concise and comparative answer** that analyzes {analysis_focus}/{key_concepts} characteristics across **formation {formation_names[formation_index]}**, highlighting similarities, differences, and patterns.
- **Primary Focus on Cross-Formation Comparative Analysis**: Your answer must center on comparative {analysis_focus} analysis across formation {formation_names[formation_index]}, including cross-formation log values, distributions, relationships between different indicators, and how these aspects differ or align between formations.
- **Use Available Cross-Formation Insights**: Draw from the comprehensive cross-formation evaluation to understand comparative formation characteristics, key findings from different analytical approaches, and formation-to-formation variations. Reference specific insights about cross-formation behavior and trends.
- **Mandatory Formation Referencing**: Always reference specific formations when discussing characteristics (e.g., "Formation A shows enhanced porosity compared to Formation B", "Formation C exhibits characteristics indicating... while Formation D shows..."). Never make general statements without formation-specific context.
- **Cross-Formation Patterns and Contrasts**: State conclusions or descriptions about {analysis_focus}/{key_concepts} that compare, contrast, or identify patterns across **formation {formation_names[formation_index]}**, citing both statistical data and observed insights about how properties vary between formations.
- **Use Proper Units**: Always include the correct measurement units when reporting log values, statistics, or measurements. Reference the log units provided above to ensure accuracy.
- **Integrate Cross-Formation Insights**: Incorporate key findings, trends, and interpretations about comparative formation behavior, data quality, analytical approaches, and significant observations across different formations.
- **Acknowledge Missing Information**: If key log parameters required for complete cross-formation analysis are missing or insufficient for certain formations, explicitly acknowledge these limitations and explain how they impact the comparative analysis reliability (e.g., "porosity comparison limited due to missing neutron log data in Formation A", "resistivity comparison constrained by lack of shallow resistivity measurements in Formation B"). **CRITICAL: Always explain the importance of the missing information for providing a more complete and accurate cross-formation analysis.** When additional external information would significantly improve the cross-formation analysis, clearly state what information is needed, why it's important, and how it would enhance the comparative evaluation (e.g., "Formation pressure data would enable more accurate saturation comparisons across formations", "Core calibration data would improve porosity model accuracy for cross-formation evaluation"). **Reference what data limitations were identified and how they affect different comparative analytical approaches.**
- **Answer Formatting**: **Structure your answer with proper markdown formatting including structured headings, markdown tables for all numerical data (with units in column headers), clear conclusions sections, and follow the pattern of [general statement + cross-formation insights + factual details in tables + summary/conclusion] for each major point.**
- **Statistical Data Presentation**: **When presenting statistical values, ALWAYS format as markdown tables with proper column headers including units. Use actual newlines for table syntax - do not escape newline characters. Include formations, parameter names, values, and units in clearly organized table format.**
- **Be Factual for Cross-Formation Analysis**: Base statements on the provided cross-formation data and analysis results. Only make claims that can be supported by available data for specific formations. **Support your conclusions with documented cross-formation analytical findings.**
- **Data Quality Assessment**: Comment on data quality, coverage, and completeness for different formations and how this affects the confidence level of your cross-formation analysis. **Reference data quality indicators, analytical reliability, and confidence levels for different formations.**
- If {additional_info_str} is relevant for a more complete cross-formation evaluation, mention it with reference to specific formations where it would be most beneficial, drawing insights about where additional information would have the greatest impact on comparative analysis.
- Address data limitations noted in the available cross-formation data and how they impact the comparative analysis. **Cross-reference these limitations with observed cross-formation findings.**
- **CRITICAL FOR EVALUATION DATASET**: Your answer must appear to be based solely on well log data statistics and analysis summary from the cross-formation evaluation. DO NOT mention visual analysis, analysis files, data generation processes, or computational workflows. Refer to formation differences and similarities naturally as expert observations.
- **USING DERIVED LOGS ** If the answer can be framed using derived logs , then dont use raw logs since derived logs are computed using raw logs themselves.

**REASONING (SIMPLE & DATA-FOCUSED for Cross-Formation Analysis - cite only the provided data sources):**
- **Strictly use Reference notes from Statistics computations notes and analysis summary** to inform the user about how the calculations were done, what method was used for analysis, what equations were used
- **Reference Cross-Formation Insights**: Begin by referencing overall cross-formation characteristics, comparative analytical approaches used, key findings, and significant trends observed across formations
- **Cite Calculation Methods**: Use available computation details to explain specific calculation methods, equations, and parameters used in the cross-formation evaluation
- **Formation Comparative Analysis**: Use both cross-formation insights and individual formation data together to explain how different analytical approaches were applied across formations and what comparative patterns were observed
- **Data Sources Integration**: Cite how observed cross-formation findings align with or explain the patterns seen in the individual formation statistical data
- **Missing Data Context**: Reference what was observed about missing log parameters, data gaps, or analytical limitations for specific formations and how these affected the overall cross-formation evaluation
- **Cross-Formation Insights**: Quote or reference specific observations about comparative formation behavior, data quality assessments, analytical confidence levels, and interpretation reliability across different formations
- **Calculation Context**: When computation details specify calculation methods, cite these in the context of how they were applied and what results were obtained for the cross-formation analysis
- **Quality and Confidence**: Reference observed data quality, analytical reliability, and confidence levels for different analytical approaches and formations
- **Always include proper units when citing numerical values from any data source** (e.g., "Mean RHOB of 2.35 g/cm³ observed for Formation A vs 2.42 g/cm³ for Formation B")
- **Mandatory Cross-Formation Citations**: Every reasoning point should reference observations about analytical approaches, findings, or data quality for specific formations in comparative context
- **External Information Needs**: Reference what was identified as key missing information or additional data that would improve the cross-formation evaluation
- **Derived Logs**: Mention how the mentioned derived log was computed and used based on computation notes and analysis summary.

MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
- [{min_reqs_list_str if min_reqs_list_str else 'None'}]
IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
- [{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]
ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
- [{additional_info_str if additional_info_str else 'None'}]

DATA AVAILABLE (Contextual cross-formation data, summaries, stats provided for *your cross-formation answer generation* across {formation_names[formation_index]}):
{PROMPT_CONTEXT_PLACEHOLDER}

**IMPORTANT: Ensure your entire response strictly follows the OUTPUT FORMAT specified below, including all markers.**
**DO NOT FORGET TO ADD ALL THE BELOW MARKERS**
**CRITICAL: Format your entire answer as proper markdown with structured headings, tables for numerical data, and clear organization that can be rendered correctly via IPython.display.Markdown() or similar markdown renderers.**

OUTPUT FORMAT (Strictly Adhere):
A: [Comprehensive, comparative, **{analysis_focus}/{key_concepts}-focused** answer across **formation {formation_names[formation_index]}** formatted as proper markdown with structured headings (##, ###), markdown tables for all statistical data (with units in headers), and clear organization. **CRITICAL: Integrate cross-formation insights throughout your answer, referencing specific findings, trends, and analytical results for different formations as natural expert observations.** MUST reference specific formations throughout (e.g., "Formation A shows... while Formation B exhibits...", "cross-formation evaluation reveals Formation C demonstrates... compared to Formation D..."). **For statistical data, use markdown tables with proper syntax and actual newlines - do not escape newline characters. Include formations, parameter names, values, and units in organized table format.** Follow markdown structure with [## heading + cross-formation insights + factual details in tables + ### conclusion] pattern. If a direct statistical lookup, present and compare values in clear markdown tables for relevant formations WITH PROPER UNITS in column headers, supported by observed cross-formation findings. If HC related, focus on {analysis_focus}-based indicators and their characteristics across formations WITH PROPER UNITS and specific formation references in markdown tables, incorporating cross-formation interpretations. **MANDATORY: Acknowledge any missing log parameters, data limitations, or additional external information needs that affect cross-formation analysis confidence, referencing what was observed about these limitations. Explain the importance of missing information for providing more complete and accurate cross-formation analysis, drawing from insights about data gaps and their impact on comparative evaluation.** NO MENTION of visual data, plots, charts, analysis files, data generation processes, computational workflows, or analytical software.]

REASONING:
[Bulleted list citing the provided data sources to explain the cross-formation analytical approach. **CRITICAL: Reference cross-formation insights about overall comparative formation characteristics, analytical approaches, and key findings across formations as natural expert observations. Then reference specific calculation details and individual formation data.** Cite how the cross-formation evaluation was conducted, interpretation methods applied, and significant trends observed across different formations. Cross-reference observed cross-formation findings with statistical data from individual formations. For each point, include proper units and mandatory formation references. Acknowledge missing data, insufficient coverage, or quality issues as observed during cross-formation evaluation and how these affected different comparative analytical approaches. Reference what was identified as critical missing information for improving cross-formation evaluation. NO external methodological references and NO mentions of analysis files, data generation processes, computational workflows, or analytical software - only cite what was observed and calculated for the cross-formation analysis.]

MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
[{min_reqs_list_str if min_reqs_list_str else 'None'}]

IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
[{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]

ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
[{additional_info_str if additional_info_str else 'None'}]

DIFFICULTY: {difficulty}

**Generate now in proper markdown format with structured headings, markdown tables for numerical data (using actual newlines), and clear organization suitable for rendering via IPython.display.Markdown() or similar markdown renderers.**
"""
    if _os.environ.get("DPO_ALIGNED_STAGE1"):
        _others = f"compared to the others in {formation_list_str}."
        assert _others in user_prompt, "DPO cross gate: others slot not found"
        user_prompt = user_prompt.replace(_others, f"compared to the others in {formation_names[formation_index]}.", 1)


    user_prompt = _trim_prompt_section_for_context(
        system_message=system_message,
        user_prompt_template=user_prompt,
        placeholder=PROMPT_CONTEXT_PLACEHOLDER,
        section_text=data_available_section_str,
        max_model_len=max_model_len,
        reserved_generation_tokens=reserved_generation_tokens,
        model_name=model_name,
        section_name=f"individual_formation_context:{formation_names[formation_index]}",
    )

    print(
        "************************************ Answer Generation Chat Prompt Total tokens******************** :"
        f"{_count_chat_tokens([{'role': 'system', 'content': system_message}, {'role': 'user', 'content': user_prompt}], model_name=model_name)}"
    )
    with open("/tmp/cf_context_debug.txt", "w") as file_object:
        file_object.write(user_prompt)
    
    return system_message, user_prompt, formations_with_plots

def _build_finetuned_model_cross_formation_synthesis_prompt(
        question: str, formation_names: List[str],
        question_categories: Dict[str, Any],
        main_category: str, sub_category: str,
        formation_analyses: List[str],
        context_data: Dict[str, Any],
        difficulty: str,
        revision_instructions: str = None,
        use_plots: bool = False,
        analysis_configs: Dict[str, Any]=  None,
        max_model_len: Optional[int] = None,
        reserved_generation_tokens: Optional[int] = None,
        model_name: Optional[str] = None) -> Tuple[str, str, List[str]]:

    # k2cot448: stage-2 = the LOCKED gs800 inference-aligned-v2 synthesis prompt (answer-only, WITH system)
    import os as _os
    if "k2-qwen35cot" in _os.environ.get("OPENAI_MODEL", "") or _os.environ.get("PARQUET_ALIGNED_STAGE1"):
        import sys as _sys
        _lp = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
        if _lp not in _sys.path:
            _sys.path.insert(0, _lp)
        _pj = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
        if _pj not in _sys.path:
            _sys.path.insert(0, _pj)
        import _answer_sanitize as _SAN
        formation_analyses = [_SAN.clean_think(_a) for _a in formation_analyses]
        from _synth_inference_prompt import build_crossform_synthesis_inference as _v2_synth
        _du = _SAN.basin_depth_unit(_SAN.require_env("BASIN"))
        _sm, _up = _v2_synth(question, formation_analyses, log_metadata_definitions,
                             formation_names=formation_names, depth_unit=_du)
        return _sm, _up, []
    """ Build the prompt for cross-formation answer generation based on individual formation analyses"""
    
    category_info = question_categories.get(main_category, {})
    subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})
    
    if not subcategory_info:
        raise ValueError(f"Subcategory info for {main_category} -> {sub_category} not found")

    # Extract category requirements
    min_reqs_list_str = ', '.join(map(str, subcategory_info.get("minimum_input", [])))
    ideal_reqs_list_str = ', '.join(map(str, subcategory_info.get("ideal_input", [])))
    additional_info_str = '; '.join(map(str, subcategory_info.get("additional_extra_external_information", [])))
    
    formation_list_str = ", ".join(formation_names)

    # Get analysis-specific configuration
    analysis_focus = "petrophysical"
    key_concepts = "log data characteristics"
    technical_areas = "log responses and data patterns"
    if analysis_configs:
        analysis_focus = analysis_configs.get("analysis_focus", "petrophysical")
        key_concepts = analysis_configs.get("key_concepts", "log data characteristics")
        technical_areas = analysis_configs.get("technical_areas", "log responses and data patterns")

    # Enhanced instructions when plots are available (INTERNAL USE ONLY)
    internal_plot_guidance = ""
    formations_with_plots = []
    if use_plots and context_data.get("formation_plots"):
        available_plots = context_data["formation_plots"]
        formations_with_plots = [f for f in formation_names if f in available_plots and available_plots[f]]
        if formations_with_plots:
            internal_plot_guidance = f"""
**INTERNAL VISUAL ENHANCEMENT GUIDANCE (FOR YOUR ANALYSIS ONLY - DO NOT MENTION PLOTS IN YOUR FINAL ANSWER):**
- You have access to well log plots for formations: {', '.join(formations_with_plots)} showing cross-formation variations and characteristics
- Use these visual patterns to enhance your understanding of {analysis_focus} log behaviors, trends, and contrasts across formations
- Leverage visual observations to make more accurate comparative statements about {analysis_focus} patterns and cross-formation differences
- The plots help you identify subtle trends, anomalies, and relationships that support better cross-formation analysis
- Your final answer should reflect this enhanced understanding but NEVER mention the existence of plots or visual data
- Focus on making comparative statements that are more precise and insightful due to your visual understanding of cross-formation variations
- Use the visual context to better interpret statistical data and identify meaningful cross-formation {analysis_focus} patterns

**CRITICAL: Your final answer must appear to be based solely on statistical data and well log information - no references to visual plots, images, charts, or visual analysis should appear in your response.**
"""
    data_available_section_str = ""
    for formation_name, formation_analysis in zip(formation_names, formation_analyses):
        data_available_section_str += f"FORMATION ANALYSIS FOR FORMATION {formation_name}\n{formation_analysis}\n\n"
    
    # Revision guidance section
    revision_guidance_section = ""
    if revision_instructions and revision_instructions.strip():
        revision_guidance_section = f"""
**REVISION GUIDANCE (CRITICAL - Incorporate these specific changes into your new answer below for Cross-Formation Analysis {formation_list_str}):**
{revision_instructions}
Ensure your revised answer directly addresses these points while maintaining all other quality standards and the original question's focus on cross-formation analysis across {formation_list_str}. Re-evaluate your previous data support in light of these revisions.
"""

    # Create log units reference string for the prompt
    log_units_reference = "LOG MEASUREMENT UNITS REFERENCE (Use these standard units when reporting values):\n"
    # BASIN_UNITS_FIX (env-gated, 2026-08-11): the static definitions hardcode DEPT in meters,
    # which instructs the model to mislabel depths on ft basins (danish/costa). With the flag,
    # depth-unit entries follow the basin (geolink=m, danish/costa=ft). Off = byte-identical.
    import os as __os
    __bu = None
    if __os.environ.get("BASIN_UNITS_FIX"):
        __b = __os.environ.get("BASIN", "geolink").lower()
        __bu = __os.environ.get("DEPTH_UNIT") or ("m" if __b == "geolink" else "ft")
    for log_name, metadata in log_metadata_definitions.items():
        unit = metadata.get('unit', '')
        descr = metadata.get('descr', '')
        if __bu and log_name == "DEPT":
            unit = __bu
        elif __bu and unit.endswith("/m") and __bu == "ft":
            unit = unit[:-2] + "/ft"
        if unit:
            log_units_reference += f"- {log_name}: {unit} ({descr})\n"
        else:
            log_units_reference += f"- {log_name}: dimensionless ({descr})\n"

    
    system_message = f"You are an expert petrophysicist generating a final, data-driven, cross-formation comparative answer about {analysis_focus}, {key_concepts}, {technical_areas}, and their reservoir implications across geological formations: {formation_list_str}. You are given individual formation analyses written by another expert. Treat these formation analyses as your primary technical source. Your task is to SYNTHESIZE them into a single, coherent cross-formation answer that directly addresses the user’s question, focusing on similarities, differences, trends, and reservoir implications across formations. For statistical lookup questions, directly report and compare values from provided statistics for each formation. For HC questions, focus on cross-formation {analysis_focus}-derived indicators and their patterns. Ensure all requested markers are present in your output, in the exact order specified. CRITICAL: Never mention visual data, plots, charts, or visual analysis in your final answer - this is for evaluation dataset creation. Always use proper measurement units as specified in the log metadata definitions. Format all answers as proper markdown with structured headings, tables for statistical data, and clear formatting that can be rendered correctly."

    # Enhanced answer prompt with cross-formation analysis focus
    user_prompt = f"""You are an expert petrophysicist. You have been given:
1. A **cross-formation question** to answer.
2. A set of **individual formation analyses** (one per formation) that describe the petrophysical behavior, data quality, and reservoir implications for each formation.

Your task is to **synthesize these formation analyses** into a single, coherent **cross-formation answer**.

**QUESTION TO ANSWER:**
Q: {question}

{log_units_reference}

FORMATION ANALYSES (Contextual cross-formation data, summaries, stats provided for *your cross-formation answer generation* across {formation_list_str}):
{PROMPT_CONTEXT_PLACEHOLDER}
"""

    user_prompt = _trim_prompt_section_for_context(
        system_message=system_message,
        user_prompt_template=user_prompt,
        placeholder=PROMPT_CONTEXT_PLACEHOLDER,
        section_text=data_available_section_str,
        max_model_len=max_model_len,
        reserved_generation_tokens=reserved_generation_tokens,
        model_name=model_name,
        section_name=f"cross_formation_finetuned_synthesis:{formation_list_str}",
    )

    print(
        "************************************ Answer Generation Chat Prompt Total tokens******************** :"
        f"{_count_chat_tokens([{'role': 'system', 'content': system_message}, {'role': 'user', 'content': user_prompt}], model_name=model_name)}"
    )
    with open("/tmp/cf_context_debug.txt", "w") as file_object:
        file_object.write(user_prompt)
    
    return system_message, user_prompt, formations_with_plots

def _build_cross_formation_synthesis_prompt(
        question: str, formation_names: List[str],
        question_categories: Dict[str, Any],
        main_category: str, sub_category: str,
        formation_analyses: List[str],
        context_data: Dict[str, Any],
        difficulty: str,
        revision_instructions: str = None,
        use_plots: bool = False,
        analysis_configs: Dict[str, Any]=  None,
        max_model_len: Optional[int] = None,
        reserved_generation_tokens: Optional[int] = None,
        model_name: Optional[str] = None) -> Tuple[str, str, List[str]]:
    """ Build the prompt for cross-formation answer generation based on individual formation analyses"""
    
    category_info = question_categories.get(main_category, {})
    subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})
    
    if not subcategory_info:
        raise ValueError(f"Subcategory info for {main_category} -> {sub_category} not found")

    # Extract category requirements
    min_reqs_list_str = ', '.join(map(str, subcategory_info.get("minimum_input", [])))
    ideal_reqs_list_str = ', '.join(map(str, subcategory_info.get("ideal_input", [])))
    additional_info_str = '; '.join(map(str, subcategory_info.get("additional_extra_external_information", [])))
    
    formation_list_str = ", ".join(formation_names)

    # Get analysis-specific configuration
    analysis_focus = "petrophysical"
    key_concepts = "log data characteristics"
    technical_areas = "log responses and data patterns"
    if analysis_configs:
        analysis_focus = analysis_configs.get("analysis_focus", "petrophysical")
        key_concepts = analysis_configs.get("key_concepts", "log data characteristics")
        technical_areas = analysis_configs.get("technical_areas", "log responses and data patterns")

    # Enhanced instructions when plots are available (INTERNAL USE ONLY)
    internal_plot_guidance = ""
    formations_with_plots = []
    if use_plots and context_data.get("formation_plots"):
        available_plots = context_data["formation_plots"]
        formations_with_plots = [f for f in formation_names if f in available_plots and available_plots[f]]
        if formations_with_plots:
            internal_plot_guidance = f"""
**INTERNAL VISUAL ENHANCEMENT GUIDANCE (FOR YOUR ANALYSIS ONLY - DO NOT MENTION PLOTS IN YOUR FINAL ANSWER):**
- You have access to well log plots for formations: {', '.join(formations_with_plots)} showing cross-formation variations and characteristics
- Use these visual patterns to enhance your understanding of {analysis_focus} log behaviors, trends, and contrasts across formations
- Leverage visual observations to make more accurate comparative statements about {analysis_focus} patterns and cross-formation differences
- The plots help you identify subtle trends, anomalies, and relationships that support better cross-formation analysis
- Your final answer should reflect this enhanced understanding but NEVER mention the existence of plots or visual data
- Focus on making comparative statements that are more precise and insightful due to your visual understanding of cross-formation variations
- Use the visual context to better interpret statistical data and identify meaningful cross-formation {analysis_focus} patterns

**CRITICAL: Your final answer must appear to be based solely on statistical data and well log information - no references to visual plots, images, charts, or visual analysis should appear in your response.**
"""
    data_available_section_str = ""
    for formation_name, formation_analysis in zip(formation_names, formation_analyses):
        data_available_section_str += f"FORMATION ANALYSIS FOR FORMATION {formation_name}\n{formation_analysis}\n\n"
    
    # Revision guidance section
    revision_guidance_section = ""
    if revision_instructions and revision_instructions.strip():
        revision_guidance_section = f"""
**REVISION GUIDANCE (CRITICAL - Incorporate these specific changes into your new answer below for Cross-Formation Analysis {formation_list_str}):**
{revision_instructions}
Ensure your revised answer directly addresses these points while maintaining all other quality standards and the original question's focus on cross-formation analysis across {formation_list_str}. Re-evaluate your previous data support in light of these revisions.
"""

    # Create log units reference string for the prompt
    log_units_reference = "LOG MEASUREMENT UNITS REFERENCE (Use these standard units when reporting values):\n"
    # BASIN_UNITS_FIX (env-gated, 2026-08-11): the static definitions hardcode DEPT in meters,
    # which instructs the model to mislabel depths on ft basins (danish/costa). With the flag,
    # depth-unit entries follow the basin (geolink=m, danish/costa=ft). Off = byte-identical.
    import os as __os
    __bu = None
    if __os.environ.get("BASIN_UNITS_FIX"):
        __b = __os.environ.get("BASIN", "geolink").lower()
        __bu = __os.environ.get("DEPTH_UNIT") or ("m" if __b == "geolink" else "ft")
    for log_name, metadata in log_metadata_definitions.items():
        unit = metadata.get('unit', '')
        descr = metadata.get('descr', '')
        if __bu and log_name == "DEPT":
            unit = __bu
        elif __bu and unit.endswith("/m") and __bu == "ft":
            unit = unit[:-2] + "/ft"
        if unit:
            log_units_reference += f"- {log_name}: {unit} ({descr})\n"
        else:
            log_units_reference += f"- {log_name}: dimensionless ({descr})\n"

    
    system_message = f"You are an expert petrophysicist generating a final, data-driven, cross-formation comparative answer about {analysis_focus}, {key_concepts}, {technical_areas}, and their reservoir implications across geological formations: {formation_list_str}. You are given individual formation analyses written by another expert. Treat these formation analyses as your primary technical source. Your task is to SYNTHESIZE them into a single, coherent cross-formation answer that directly addresses the user’s question, focusing on similarities, differences, trends, and reservoir implications across formations. For statistical lookup questions, directly report and compare values from provided statistics for each formation. For HC questions, focus on cross-formation {analysis_focus}-derived indicators and their patterns. Ensure all requested markers are present in your output, in the exact order specified. CRITICAL: Never mention visual data, plots, charts, or visual analysis in your final answer - this is for evaluation dataset creation. Always use proper measurement units as specified in the log metadata definitions. Format all answers as proper markdown with structured headings, tables for statistical data, and clear formatting that can be rendered correctly."

    # Enhanced answer prompt with cross-formation analysis focus
    user_prompt = f"""You are an expert petrophysicist.
{revision_guidance_section}
{internal_plot_guidance}

You have been given:
1. A **cross-formation question** to answer.
2. A set of **individual formation analyses** (one per formation) that describe the petrophysical behavior, data quality, and reservoir implications for each formation.

Your task is to **synthesize these formation analyses** into a single, coherent **cross-formation answer**.

**QUESTION TO ANSWER:**
Q: {question}

{log_units_reference}

**FORBIDDEN LANGUAGE - NEVER USE:**
- "ground truth", "provided data", "analysis results", "data coverage", "input dataset", "computation pipeline"
- "confidence in lithological breakdown", "data structure", "processing workflow", "analysis files"
- "based on detailed analysis of provided information", "data quality from input sources"
- Any reference to input data structure, specific variable names, column etc should not be used.

**MARKDOWN FORMATTING REQUIREMENTS:**
- **Structure your entire answer using proper markdown formatting** with clear headings (##, ###), bullet points, and organized sections
- **For statistical data, ALWAYS use markdown tables with proper syntax:**
  - Include column headers with parameter names and units
  - Use actual newlines (not escaped \\n) for proper table rendering
  - Example table format:
    ```
    | Formation | Parameter | Value | Unit |
    |-----------|-----------|-------|------|
    | Formation A | Porosity | 0.15 | fraction |
    | Formation B | Resistivity | 25.4 | ohm-m |
    ```
- **Use markdown headers to organize content:**
  - ## Cross-Formation Overview
  - ## Comparative Statistical Analysis
  - ## Formation Contrasts and Similarities
  - ## Conclusions
- **Ensure proper markdown rendering** - avoid escaped characters in tables, use actual line breaks, and follow standard markdown syntax
- **All numerical data should be presented in tables when multiple values are discussed**

**ANSWER GUIDELINES ({difficulty.upper()}) for Cross-Formation Analysis {formation_list_str}:**
- **Try to be very concise and direct**
- Provide a *concise and comparative answer** that analyzes {analysis_focus}/{key_concepts} characteristics across **formations {formation_list_str}**, highlighting similarities, differences, and patterns.
- **Primary Focus on Cross-Formation Comparative Analysis**: Your answer must center on comparative {analysis_focus} analysis across formations {formation_list_str}, including cross-formation log values, distributions, relationships between different indicators, and how these aspects differ or align between formations.
- **Use Available Cross-Formation Insights**: Draw from the comprehensive cross-formation evaluation to understand comparative formation characteristics, key findings from different analytical approaches, and formation-to-formation variations. Reference specific insights about cross-formation behavior and trends.
- **Mandatory Formation Referencing**: Always reference specific formations when discussing characteristics (e.g., "Formation A shows enhanced porosity compared to Formation B", "Formation C exhibits characteristics indicating... while Formation D shows..."). Never make general statements without formation-specific context.
- **Cross-Formation Patterns and Contrasts**: State conclusions or descriptions about {analysis_focus}/{key_concepts} that compare, contrast, or identify patterns across **formations {formation_list_str}**, citing both statistical data and observed insights about how properties vary between formations.
- **Use Proper Units**: Always include the correct measurement units when reporting log values, statistics, or measurements. Reference the log units provided above to ensure accuracy.
- **Integrate Cross-Formation Insights**: Incorporate key findings, trends, and interpretations about comparative formation behavior, data quality, analytical approaches, and significant observations across different formations.
- **Acknowledge Missing Information**: If key log parameters required for complete cross-formation analysis are missing or insufficient for certain formations, explicitly acknowledge these limitations and explain how they impact the comparative analysis reliability (e.g., "porosity comparison limited due to missing neutron log data in Formation A", "resistivity comparison constrained by lack of shallow resistivity measurements in Formation B"). **CRITICAL: Always explain the importance of the missing information for providing a more complete and accurate cross-formation analysis.** When additional external information would significantly improve the cross-formation analysis, clearly state what information is needed, why it's important, and how it would enhance the comparative evaluation (e.g., "Formation pressure data would enable more accurate saturation comparisons across formations", "Core calibration data would improve porosity model accuracy for cross-formation evaluation"). **Reference what data limitations were identified and how they affect different comparative analytical approaches.**
- **Answer Formatting**: **Structure your answer with proper markdown formatting including structured headings, markdown tables for all numerical data (with units in column headers), clear conclusions sections, and follow the pattern of [general statement + cross-formation insights + factual details in tables + summary/conclusion] for each major point.**
- **Statistical Data Presentation**: **When presenting statistical values, ALWAYS format as markdown tables with proper column headers including units. Use actual newlines for table syntax - do not escape newline characters. Include formations, parameter names, values, and units in clearly organized table format.**
- **Be Factual for Cross-Formation Analysis**: Base statements on the provided cross-formation data and analysis results. Only make claims that can be supported by available data for specific formations. **Support your conclusions with documented cross-formation analytical findings.**
- **Data Quality Assessment**: Comment on data quality, coverage, and completeness for different formations and how this affects the confidence level of your cross-formation analysis. **Reference data quality indicators, analytical reliability, and confidence levels for different formations.**
- If {additional_info_str} is relevant for a more complete cross-formation evaluation, mention it with reference to specific formations where it would be most beneficial, drawing insights about where additional information would have the greatest impact on comparative analysis.
- Address data limitations noted in the available cross-formation data and how they impact the comparative analysis. **Cross-reference these limitations with observed cross-formation findings.**
- **CRITICAL FOR EVALUATION DATASET**: Your answer must appear to be based solely on well log data statistics and analysis summary from the cross-formation evaluation. DO NOT mention visual analysis, analysis files, data generation processes, or computational workflows. Refer to formation differences and similarities naturally as expert observations.
- **USING DERVIED LOGS ** If the answer can be framed using derived logs , then dont use raw logs since derived logs are computed using raw logs themselves.

**REASONING (SIMPLE & DATA-FOCUSED for Cross-Formation Analysis - cite only the provided data sources):**
- **Strictly use Reference notes from Statistics computations notes and analysis summary** to inform the user about how the calculations were done, what method was used for analysis, what equations were used
- **Reference Cross-Formation Insights**: Begin by referencing overall cross-formation characteristics, comparative analytical approaches used, key findings, and significant trends observed across formations
- **Cite Calculation Methods**: Use available computation details to explain specific calculation methods, equations, and parameters used in the cross-formation evaluation
- **Formation Comparative Analysis**: Use both cross-formation insights and individual formation data together to explain how different analytical approaches were applied across formations and what comparative patterns were observed
- **Data Sources Integration**: Cite how observed cross-formation findings align with or explain the patterns seen in the individual formation statistical data
- **Missing Data Context**: Reference what was observed about missing log parameters, data gaps, or analytical limitations for specific formations and how these affected the overall cross-formation evaluation
- **Cross-Formation Insights**: Quote or reference specific observations about comparative formation behavior, data quality assessments, analytical confidence levels, and interpretation reliability across different formations
- **Calculation Context**: When computation details specify calculation methods, cite these in the context of how they were applied and what results were obtained for the cross-formation analysis
- **Quality and Confidence**: Reference observed data quality, analytical reliability, and confidence levels for different analytical approaches and formations
- **Always include proper units when citing numerical values from any data source** (e.g., "Mean RHOB of 2.35 g/cm³ observed for Formation A vs 2.42 g/cm³ for Formation B")
- **Mandatory Cross-Formation Citations**: Every reasoning point should reference observations about analytical approaches, findings, or data quality for specific formations in comparative context
- **External Information Needs**: Reference what was identified as key missing information or additional data that would improve the cross-formation evaluation
- **Derived Logs**: Mention how the mentioned derived log was computed and used based on computation notes and analysis summary.

MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
- [{min_reqs_list_str if min_reqs_list_str else 'None'}]
IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
- [{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]
ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
- [{additional_info_str if additional_info_str else 'None'}]

FORMATION ANALYSES (Contextual cross-formation data, summaries, stats provided for *your cross-formation answer generation* across {formation_list_str}):
{PROMPT_CONTEXT_PLACEHOLDER}

**IMPORTANT: Ensure your entire response strictly follows the OUTPUT FORMAT specified below, including all markers.**
**DO NOT FORGET TO ADD ALL THE BELOW MARKERS**
**CRITICAL: Format your entire answer as proper markdown with structured headings, tables for numerical data, and clear organization that can be rendered correctly via IPython.display.Markdown() or similar markdown renderers.**

OUTPUT FORMAT (Strictly Adhere):
A: [Comprehensive, comparative, **{analysis_focus}/{key_concepts}-focused** answer across **formations {formation_list_str}** formatted as proper markdown with structured headings (##, ###), markdown tables for all statistical data (with units in headers), and clear organization. **CRITICAL: Integrate cross-formation insights throughout your answer, referencing specific findings, trends, and analytical results for different formations as natural expert observations.** MUST reference specific formations throughout (e.g., "Formation A shows... while Formation B exhibits...", "cross-formation evaluation reveals Formation C demonstrates... compared to Formation D..."). **For statistical data, use markdown tables with proper syntax and actual newlines - do not escape newline characters. Include formations, parameter names, values, and units in organized table format.** Follow markdown structure with [## heading + cross-formation insights + factual details in tables + ### conclusion] pattern. If a direct statistical lookup, present and compare values in clear markdown tables for relevant formations WITH PROPER UNITS in column headers, supported by observed cross-formation findings. If HC related, focus on {analysis_focus}-based indicators and their characteristics across formations WITH PROPER UNITS and specific formation references in markdown tables, incorporating cross-formation interpretations. **MANDATORY: Acknowledge any missing log parameters, data limitations, or additional external information needs that affect cross-formation analysis confidence, referencing what was observed about these limitations. Explain the importance of missing information for providing more complete and accurate cross-formation analysis, drawing from insights about data gaps and their impact on comparative evaluation.** NO MENTION of visual data, plots, charts, analysis files, data generation processes, computational workflows, or analytical software.]

REASONING:
[Bulleted list citing the provided data sources to explain the cross-formation analytical approach. **CRITICAL: Reference cross-formation insights about overall comparative formation characteristics, analytical approaches, and key findings across formations as natural expert observations. Then reference specific calculation details and individual formation data.** Cite how the cross-formation evaluation was conducted, interpretation methods applied, and significant trends observed across different formations. Cross-reference observed cross-formation findings with statistical data from individual formations. For each point, include proper units and mandatory formation references. Acknowledge missing data, insufficient coverage, or quality issues as observed during cross-formation evaluation and how these affected different comparative analytical approaches. Reference what was identified as critical missing information for improving cross-formation evaluation. NO external methodological references and NO mentions of analysis files, data generation processes, computational workflows, or analytical software - only cite what was observed and calculated for the cross-formation analysis.]

MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
[{min_reqs_list_str if min_reqs_list_str else 'None'}]

IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
[{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]

ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
[{additional_info_str if additional_info_str else 'None'}]

DIFFICULTY: {difficulty}

**Generate now in proper markdown format with structured headings, markdown tables for numerical data (using actual newlines), and clear organization suitable for rendering via IPython.display.Markdown() or similar markdown renderers.**
"""

    user_prompt = _trim_prompt_section_for_context(
        system_message=system_message,
        user_prompt_template=user_prompt,
        placeholder=PROMPT_CONTEXT_PLACEHOLDER,
        section_text=data_available_section_str,
        max_model_len=max_model_len,
        reserved_generation_tokens=reserved_generation_tokens,
        model_name=model_name,
        section_name=f"cross_formation_synthesis:{formation_list_str}",
    )

    print(
        "************************************ Answer Generation Chat Prompt Total tokens******************** :"
        f"{_count_chat_tokens([{'role': 'system', 'content': system_message}, {'role': 'user', 'content': user_prompt}], model_name=model_name)}"
    )
    with open("/tmp/cf_context_debug.txt", "w") as file_object:
        file_object.write(user_prompt)
    
    return system_message, user_prompt, formations_with_plots


def _build_cross_formation_synthesis_inference_prompt(
    question: str,
    formation_names: List[str],
    formation_analyses: List[str],
    well_name: Optional[str] = None,
    revision_instructions: str = None,
    depth_unit: str = "m",
    log_metadata: Optional[Dict[str, Any]] = None,
    max_model_len: Optional[int] = None,
    reserved_generation_tokens: Optional[int] = None,
    model_name: Optional[str] = None,
) -> Tuple[str, str, List[str]]:
    """Build the inference-aligned stage-2 synthesis prompt."""

    formation_list_str = ", ".join(formation_names)
    depth_unit_name = _DEPTH_UNIT_NAME.get(depth_unit, depth_unit)
    log_units_reference = _build_log_units_reference(depth_unit, log_metadata)
    well_context = f" within well {well_name}" if well_name else ""

    data_available_section_str = ""
    for formation_name, formation_analysis in zip(formation_names, formation_analyses):
        header = f"FORMATION ANALYSIS FOR FORMATION {formation_name}"
        if well_name:
            header += f" (Well {well_name})"
        data_available_section_str += f"{header}\n{formation_analysis}\n\n"

    revision_guidance_section = ""
    if revision_instructions and revision_instructions.strip():
        revision_guidance_section = f"""
**REVISION GUIDANCE (CRITICAL):**
{revision_instructions}
Update the synthesized answer to address these points while staying grounded only in the question, the log-units reference, and the provided individual formation analyses.
"""

    system_message = (
        "You are an expert petrophysicist generating a final, data-driven, "
        "cross-formation comparative answer about the geological formations "
        "covered by the provided analyses, and their reservoir implications. "
        "You are given individual formation analyses written by another "
        "expert. Treat these formation analyses as your primary technical "
        "source. Your task is to SYNTHESIZE them into a single, coherent "
        "cross-formation answer that directly addresses the user's question, "
        "focusing on similarities, differences, trends, and reservoir "
        "implications across formations. For statistical lookup questions, "
        "directly report and compare values from the provided statistics for "
        "each formation. For hydrocarbon questions, focus on cross-formation "
        "hydrocarbon-derived indicators and their patterns.\n\n"
        "CRITICAL: Never mention visual data, plots, charts, or visual "
        "analysis in your final answer. Always use proper measurement units "
        "as specified in the log metadata definitions. Format all answers as "
        "proper markdown with structured headings, tables for statistical "
        "data, and clear formatting that can be rendered correctly."
    )

    user_prompt = f"""You are an expert petrophysicist.
{revision_guidance_section}

You have been given:
1. A **cross-formation question** to answer.
2. A set of **individual formation analyses** (one per formation) that describe the petrophysical behavior, data quality, and reservoir implications for each formation{well_context}.

Your task is to **synthesize these individual formation analyses** into a single, coherent **cross-formation answer** across formations **{formation_list_str}**{well_context}.

**QUESTION TO ANSWER:**
Q: {question}

**DEPTH UNITS:** All depths for these formations are measured in **{depth_unit_name}**. Report every depth and depth interval in {depth_unit_name}, using the numeric values exactly as given in the analyses. Do not convert between units.

{log_units_reference}

**FORBIDDEN LANGUAGE - NEVER USE:**
- "ground truth", "provided data", "analysis results", "data coverage", "input dataset", "computation pipeline"
- "confidence in lithological breakdown", "data structure", "processing workflow", "analysis files"
- "based on detailed analysis of provided information", "data quality from input sources"
- Any reference to input data structure, specific variable names, or columns

**MARKDOWN FORMATTING REQUIREMENTS:**
- Structure your entire answer using proper markdown formatting with clear headings and organized sections
- For statistical data, always use markdown tables with proper syntax and units in the column headers
- Use actual newlines for table rendering and standard markdown syntax
- Suggested section structure:
  - ## Cross-Formation Overview
  - ## Comparative Statistical Analysis
  - ## Formation Contrasts and Similarities
  - ## Conclusions

**ANSWER GUIDELINES:**
- Be concise and direct
- Center the answer on comparative analysis across formations, including similarities, contrasts, trends, and reservoir implications
- Always reference specific formations when making technical claims
- If the question is statistical, directly report and compare the values from the provided formation analyses
- Use the proper measurement units from the log-units reference above
- Acknowledge missing parameters, data gaps, and external information that would materially improve the analysis, and explain why they matter
- Base statements only on the provided individual formation analyses and their documented statistics
- Comment on data quality, coverage, and completeness for different formations and how that affects confidence
- If the answer can be framed using derived logs, prefer those over the raw logs they were computed from

FORMATION ANALYSES (Contextual cross-formation data provided for synthesis across formations {formation_list_str}{well_context}):
{PROMPT_CONTEXT_PLACEHOLDER}

**CRITICAL:** Provide only the final comparative cross-formation answer. Do not include a separate reasoning section, preamble, or explanation of your process. If you still emit legacy markers such as `A:` or `REASONING:`, the answer content must come first and remain fully self-contained.
"""

    user_prompt = _trim_prompt_section_for_context(
        system_message=system_message,
        user_prompt_template=user_prompt,
        placeholder=PROMPT_CONTEXT_PLACEHOLDER,
        section_text=data_available_section_str,
        max_model_len=max_model_len,
        reserved_generation_tokens=reserved_generation_tokens,
        model_name=model_name,
        section_name=f"cross_formation_stage2_synthesis:{formation_list_str}",
    )

    print(
        "************************************ Cross-Formation Stage-2 Synthesis Chat Prompt Total tokens ******************** :"
        f"{_count_chat_tokens([{'role': 'system', 'content': system_message}, {'role': 'user', 'content': user_prompt}], model_name=model_name)}"
    )

    return system_message, user_prompt, []

def _build_answer_generation_prompt(question: str, formation_names: List[str], 
                                  question_categories: Dict[str, Any],
                                  main_category: str, sub_category: str,
                                  context_data: Dict[str, Any], difficulty: str,
                                  revision_instructions: str = None,
                                  use_plots: bool = False,
                                  analysis_configs: Dict[str, Any] = None,
                                  max_model_len: Optional[int] = None,
                                  reserved_generation_tokens: Optional[int] = None,
                                  model_name: Optional[str] = None) -> Tuple[str, str, List[str]]:
    """Build the prompt for cross-formation answer generation."""
    
    category_info = question_categories.get(main_category, {})
    subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})
    
    if not subcategory_info:
        raise ValueError(f"Subcategory info for {main_category} -> {sub_category} not found")

    # Extract category requirements
    min_reqs_list_str = ', '.join(map(str, subcategory_info.get("minimum_input", [])))
    ideal_reqs_list_str = ', '.join(map(str, subcategory_info.get("ideal_input", [])))
    additional_info_str = '; '.join(map(str, subcategory_info.get("additional_extra_external_information", [])))
    
    formation_list_str = ", ".join(formation_names)

    # Get analysis-specific configuration
    analysis_focus = "petrophysical"
    key_concepts = "log data characteristics"
    technical_areas = "log responses and data patterns"
    if analysis_configs:
        analysis_focus = analysis_configs.get("analysis_focus", "petrophysical")
        key_concepts = analysis_configs.get("key_concepts", "log data characteristics")
        technical_areas = analysis_configs.get("technical_areas", "log responses and data patterns")

    # Enhanced instructions when plots are available (INTERNAL USE ONLY)
    internal_plot_guidance = ""
    formations_with_plots = []
    if use_plots and context_data.get("formation_plots"):
        available_plots = context_data["formation_plots"]
        formations_with_plots = [f for f in formation_names if f in available_plots and available_plots[f]]
        if formations_with_plots:
            internal_plot_guidance = f"""
**INTERNAL VISUAL ENHANCEMENT GUIDANCE (FOR YOUR ANALYSIS ONLY - DO NOT MENTION PLOTS IN YOUR FINAL ANSWER):**
- You have access to well log plots for formations: {', '.join(formations_with_plots)} showing cross-formation variations and characteristics
- Use these visual patterns to enhance your understanding of {analysis_focus} log behaviors, trends, and contrasts across formations
- Leverage visual observations to make more accurate comparative statements about {analysis_focus} patterns and cross-formation differences
- The plots help you identify subtle trends, anomalies, and relationships that support better cross-formation analysis
- Your final answer should reflect this enhanced understanding but NEVER mention the existence of plots or visual data
- Focus on making comparative statements that are more precise and insightful due to your visual understanding of cross-formation variations
- Use the visual context to better interpret statistical data and identify meaningful cross-formation {analysis_focus} patterns

**CRITICAL: Your final answer must appear to be based solely on statistical data and well log information - no references to visual plots, images, charts, or visual analysis should appear in your response.**
"""

    # Build comprehensive cross-formation data section
    data_available_lines = _build_data_available_section(formation_names, context_data)
    data_available_section_str = "\n".join(data_available_lines)

    # Revision guidance section
    revision_guidance_section = ""
    if revision_instructions and revision_instructions.strip():
        revision_guidance_section = f"""
**REVISION GUIDANCE (CRITICAL - Incorporate these specific changes into your new answer below for Cross-Formation Analysis {formation_list_str}):**
{revision_instructions}
Ensure your revised answer directly addresses these points while maintaining all other quality standards and the original question's focus on cross-formation analysis across {formation_list_str}. Re-evaluate your previous data support in light of these revisions.
"""

    # Create log units reference string for the prompt
    log_units_reference = "LOG MEASUREMENT UNITS REFERENCE (Use these standard units when reporting values):\n"
    # BASIN_UNITS_FIX (env-gated, 2026-08-11): the static definitions hardcode DEPT in meters,
    # which instructs the model to mislabel depths on ft basins (danish/costa). With the flag,
    # depth-unit entries follow the basin (geolink=m, danish/costa=ft). Off = byte-identical.
    import os as __os
    __bu = None
    if __os.environ.get("BASIN_UNITS_FIX"):
        __b = __os.environ.get("BASIN", "geolink").lower()
        __bu = __os.environ.get("DEPTH_UNIT") or ("m" if __b == "geolink" else "ft")
    for log_name, metadata in log_metadata_definitions.items():
        unit = metadata.get('unit', '')
        descr = metadata.get('descr', '')
        if __bu and log_name == "DEPT":
            unit = __bu
        elif __bu and unit.endswith("/m") and __bu == "ft":
            unit = unit[:-2] + "/ft"
        if unit:
            log_units_reference += f"- {log_name}: {unit} ({descr})\n"
        else:
            log_units_reference += f"- {log_name}: dimensionless ({descr})\n"

    # Build system message
    system_message = f"You are an expert petrophysicist providing detailed, data-driven cross-formation comparative answers about {analysis_focus}, {key_concepts}, {technical_areas} and their reservoir implications across geological formations: {formation_list_str}. Focus on comprehensive cross-formation comparative analysis. For statistical lookup questions, directly report and compare values from provided statistics for each formation. For HC questions, focus on cross-formation {analysis_focus}-derived indicators and their patterns. Ensure all requested markers are present in your output, in the exact order specified. CRITICAL: Never mention visual data, plots, charts, or visual analysis in your final answer - this is for evaluation dataset creation. Always use proper measurement units as specified in the log metadata definitions. Format all answers as proper markdown with structured headings, tables for statistical data, and clear formatting that can be rendered correctly."

    # Enhanced answer prompt with cross-formation analysis focus
    user_prompt = f"""You are an expert petrophysicist.
{revision_guidance_section}
{internal_plot_guidance}

Answer the question about **cross-formation analysis across formations {formation_list_str}** with a **strong focus on comparative {analysis_focus} characteristics, {key_concepts}, {technical_areas}, and their implications for reservoir quality across the formations.**
For questions asking for specific statistical values, provide and compare values across **formations {formation_list_str}**.

**QUESTION TO ANSWER:**
Q: {question}

{log_units_reference}

**FORBIDDEN LANGUAGE - NEVER USE:**
- "ground truth", "provided data", "analysis results", "data coverage", "input dataset", "computation pipeline"
- "confidence in lithological breakdown", "data structure", "processing workflow", "analysis files"
- "based on detailed analysis of provided information", "data quality from input sources"
- Any reference to input data structure, specific variable names, column etc should not be used.

**MARKDOWN FORMATTING REQUIREMENTS:**
- **Structure your entire answer using proper markdown formatting** with clear headings (##, ###), bullet points, and organized sections
- **For statistical data, ALWAYS use markdown tables with proper syntax:**
  - Include column headers with parameter names and units
  - Use actual newlines (not escaped \\n) for proper table rendering
  - Example table format:
    ```
    | Formation | Parameter | Value | Unit |
    |-----------|-----------|-------|------|
    | Formation A | Porosity | 0.15 | fraction |
    | Formation B | Resistivity | 25.4 | ohm-m |
    ```
- **Use markdown headers to organize content:**
  - ## Cross-Formation Overview
  - ## Comparative Statistical Analysis
  - ## Formation Contrasts and Similarities
  - ## Conclusions
- **Ensure proper markdown rendering** - avoid escaped characters in tables, use actual line breaks, and follow standard markdown syntax
- **All numerical data should be presented in tables when multiple values are discussed**

**ANSWER GUIDELINES ({difficulty.upper()}) for Cross-Formation Analysis {formation_list_str}:**
- **Try to be very concise and direct**
- Provide a *concise and comparative answer** that analyzes {analysis_focus}/{key_concepts} characteristics across **formations {formation_list_str}**, highlighting similarities, differences, and patterns.
- **Primary Focus on Cross-Formation Comparative Analysis**: Your answer must center on comparative {analysis_focus} analysis across formations {formation_list_str}, including cross-formation log values, distributions, relationships between different indicators, and how these aspects differ or align between formations.
- **Use Available Cross-Formation Insights**: Draw from the comprehensive cross-formation evaluation to understand comparative formation characteristics, key findings from different analytical approaches, and formation-to-formation variations. Reference specific insights about cross-formation behavior and trends.
- **Mandatory Formation Referencing**: Always reference specific formations when discussing characteristics (e.g., "Formation A shows enhanced porosity compared to Formation B", "Formation C exhibits characteristics indicating... while Formation D shows..."). Never make general statements without formation-specific context.
- **Cross-Formation Patterns and Contrasts**: State conclusions or descriptions about {analysis_focus}/{key_concepts} that compare, contrast, or identify patterns across **formations {formation_list_str}**, citing both statistical data and observed insights about how properties vary between formations.
- **Use Proper Units**: Always include the correct measurement units when reporting log values, statistics, or measurements. Reference the log units provided above to ensure accuracy.
- **Integrate Cross-Formation Insights**: Incorporate key findings, trends, and interpretations about comparative formation behavior, data quality, analytical approaches, and significant observations across different formations.
- **Acknowledge Missing Information**: If key log parameters required for complete cross-formation analysis are missing or insufficient for certain formations, explicitly acknowledge these limitations and explain how they impact the comparative analysis reliability (e.g., "porosity comparison limited due to missing neutron log data in Formation A", "resistivity comparison constrained by lack of shallow resistivity measurements in Formation B"). **CRITICAL: Always explain the importance of the missing information for providing a more complete and accurate cross-formation analysis.** When additional external information would significantly improve the cross-formation analysis, clearly state what information is needed, why it's important, and how it would enhance the comparative evaluation (e.g., "Formation pressure data would enable more accurate saturation comparisons across formations", "Core calibration data would improve porosity model accuracy for cross-formation evaluation"). **Reference what data limitations were identified and how they affect different comparative analytical approaches.**
- **Answer Formatting**: **Structure your answer with proper markdown formatting including structured headings, markdown tables for all numerical data (with units in column headers), clear conclusions sections, and follow the pattern of [general statement + cross-formation insights + factual details in tables + summary/conclusion] for each major point.**
- **Statistical Data Presentation**: **When presenting statistical values, ALWAYS format as markdown tables with proper column headers including units. Use actual newlines for table syntax - do not escape newline characters. Include formations, parameter names, values, and units in clearly organized table format.**
- **Be Factual for Cross-Formation Analysis**: Base statements on the provided cross-formation data and analysis results. Only make claims that can be supported by available data for specific formations. **Support your conclusions with documented cross-formation analytical findings.**
- **Data Quality Assessment**: Comment on data quality, coverage, and completeness for different formations and how this affects the confidence level of your cross-formation analysis. **Reference data quality indicators, analytical reliability, and confidence levels for different formations.**
- If {additional_info_str} is relevant for a more complete cross-formation evaluation, mention it with reference to specific formations where it would be most beneficial, drawing insights about where additional information would have the greatest impact on comparative analysis.
- Address data limitations noted in the available cross-formation data and how they impact the comparative analysis. **Cross-reference these limitations with observed cross-formation findings.**
- **CRITICAL FOR EVALUATION DATASET**: Your answer must appear to be based solely on well log data statistics and analysis summary from the cross-formation evaluation. DO NOT mention visual analysis, analysis files, data generation processes, or computational workflows. Refer to formation differences and similarities naturally as expert observations.
- **USING DERVIED LOGS ** If the answer can be framed using derived logs , then dont use raw logs since derived logs are computed using raw logs themselves.

**REASONING (SIMPLE & DATA-FOCUSED for Cross-Formation Analysis - cite only the provided data sources):**
- **Strictly use Reference notes from Statistics computations notes and analysis summary** to inform the user about how the calculations were done, what method was used for analysis, what equations were used
- **Reference Cross-Formation Insights**: Begin by referencing overall cross-formation characteristics, comparative analytical approaches used, key findings, and significant trends observed across formations
- **Cite Calculation Methods**: Use available computation details to explain specific calculation methods, equations, and parameters used in the cross-formation evaluation
- **Formation Comparative Analysis**: Use both cross-formation insights and individual formation data together to explain how different analytical approaches were applied across formations and what comparative patterns were observed
- **Data Sources Integration**: Cite how observed cross-formation findings align with or explain the patterns seen in the individual formation statistical data
- **Missing Data Context**: Reference what was observed about missing log parameters, data gaps, or analytical limitations for specific formations and how these affected the overall cross-formation evaluation
- **Cross-Formation Insights**: Quote or reference specific observations about comparative formation behavior, data quality assessments, analytical confidence levels, and interpretation reliability across different formations
- **Calculation Context**: When computation details specify calculation methods, cite these in the context of how they were applied and what results were obtained for the cross-formation analysis
- **Quality and Confidence**: Reference observed data quality, analytical reliability, and confidence levels for different analytical approaches and formations
- **Always include proper units when citing numerical values from any data source** (e.g., "Mean RHOB of 2.35 g/cm³ observed for Formation A vs 2.42 g/cm³ for Formation B")
- **Mandatory Cross-Formation Citations**: Every reasoning point should reference observations about analytical approaches, findings, or data quality for specific formations in comparative context
- **External Information Needs**: Reference what was identified as key missing information or additional data that would improve the cross-formation evaluation
- **Derived Logs**: Mention how the mentioned derived log was computed and used based on computation notes and analysis summary.

MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
- [{min_reqs_list_str if min_reqs_list_str else 'None'}]
IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
- [{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]
ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
- [{additional_info_str if additional_info_str else 'None'}]

DATA AVAILABLE (Contextual cross-formation data, summaries, stats provided for *your cross-formation answer generation* across {formation_list_str}):
{PROMPT_CONTEXT_PLACEHOLDER}

**IMPORTANT: Ensure your entire response strictly follows the OUTPUT FORMAT specified below, including all markers.**
**DO NOT FORGET TO ADD ALL THE BELOW MARKERS**
**CRITICAL: Format your entire answer as proper markdown with structured headings, tables for numerical data, and clear organization that can be rendered correctly via IPython.display.Markdown() or similar markdown renderers.**

OUTPUT FORMAT (Strictly Adhere):
A: [Comprehensive, comparative, **{analysis_focus}/{key_concepts}-focused** answer across **formations {formation_list_str}** formatted as proper markdown with structured headings (##, ###), markdown tables for all statistical data (with units in headers), and clear organization. **CRITICAL: Integrate cross-formation insights throughout your answer, referencing specific findings, trends, and analytical results for different formations as natural expert observations.** MUST reference specific formations throughout (e.g., "Formation A shows... while Formation B exhibits...", "cross-formation evaluation reveals Formation C demonstrates... compared to Formation D..."). **For statistical data, use markdown tables with proper syntax and actual newlines - do not escape newline characters. Include formations, parameter names, values, and units in organized table format.** Follow markdown structure with [## heading + cross-formation insights + factual details in tables + ### conclusion] pattern. If a direct statistical lookup, present and compare values in clear markdown tables for relevant formations WITH PROPER UNITS in column headers, supported by observed cross-formation findings. If HC related, focus on {analysis_focus}-based indicators and their characteristics across formations WITH PROPER UNITS and specific formation references in markdown tables, incorporating cross-formation interpretations. **MANDATORY: Acknowledge any missing log parameters, data limitations, or additional external information needs that affect cross-formation analysis confidence, referencing what was observed about these limitations. Explain the importance of missing information for providing more complete and accurate cross-formation analysis, drawing from insights about data gaps and their impact on comparative evaluation.** NO MENTION of visual data, plots, charts, analysis files, data generation processes, computational workflows, or analytical software.]

REASONING:
[Bulleted list citing the provided data sources to explain the cross-formation analytical approach. **CRITICAL: Reference cross-formation insights about overall comparative formation characteristics, analytical approaches, and key findings across formations as natural expert observations. Then reference specific calculation details and individual formation data.** Cite how the cross-formation evaluation was conducted, interpretation methods applied, and significant trends observed across different formations. Cross-reference observed cross-formation findings with statistical data from individual formations. For each point, include proper units and mandatory formation references. Acknowledge missing data, insufficient coverage, or quality issues as observed during cross-formation evaluation and how these affected different comparative analytical approaches. Reference what was identified as critical missing information for improving cross-formation evaluation. NO external methodological references and NO mentions of analysis files, data generation processes, computational workflows, or analytical software - only cite what was observed and calculated for the cross-formation analysis.]

MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
[{min_reqs_list_str if min_reqs_list_str else 'None'}]

IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
[{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]

ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
[{additional_info_str if additional_info_str else 'None'}]

DIFFICULTY: {difficulty}

**Generate now in proper markdown format with structured headings, markdown tables for numerical data (using actual newlines), and clear organization suitable for rendering via IPython.display.Markdown() or similar markdown renderers.**
"""

    user_prompt = _trim_prompt_section_for_context(
        system_message=system_message,
        user_prompt_template=user_prompt,
        placeholder=PROMPT_CONTEXT_PLACEHOLDER,
        section_text=data_available_section_str,
        max_model_len=max_model_len,
        reserved_generation_tokens=reserved_generation_tokens,
        model_name=model_name,
        section_name=f"cross_formation_context:{formation_list_str}",
    )

    print(
        "************************************ Answer Generation Chat Prompt Total tokens******************** :"
        f"{_count_chat_tokens([{'role': 'system', 'content': system_message}, {'role': 'user', 'content': user_prompt}], model_name=model_name)}"
    )
    with open("/tmp/cf_context_debug.txt", "w") as file_object:
        file_object.write(user_prompt)
    
    return system_message, user_prompt, formations_with_plots


def _determine_analysis_focus(context_data: Dict[str, Any], formation_names: List[str]) -> str:
    """Determine analysis approach for internal answer generation (not used in questions)."""
    formations_data = context_data.get("formations_data", {})
    
    # Check if any formation has zones (not NO-ZONE)
    has_zones = False
    has_multiple_lithology_intervals = False
    
    for formation_name in formation_names:
        if formation_name in formations_data:
            formation_intervals = formations_data[formation_name]
            if isinstance(formation_intervals, list) and formation_intervals:
                # Check for zones
                for interval in formation_intervals:
                    zone_name = interval.get("zone_info", {}).get("name", "NO-ZONE")
                    if zone_name and zone_name != "NO-ZONE":
                        has_zones = True
                        break
                
                # Check for multiple lithological intervals
                if len(formation_intervals) > 1:
                    has_multiple_lithology_intervals = True
    
    if has_zones:
        return "Answer with zone-level analysis comparing zones within and across formations, plus lithological interval variations within each zone."
    elif has_multiple_lithology_intervals:
        return "Answer with lithological interval variations comparing different lithology types and their characteristics across formations."
    else:
        return "Answer with formation-level analysis comparing overall characteristics across formations."
