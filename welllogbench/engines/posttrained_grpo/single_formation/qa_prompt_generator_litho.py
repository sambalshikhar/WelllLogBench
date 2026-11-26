from typing import Dict, List, Any, Union, Tuple
from typing import Optional
import os
import json
import time
import random
import traceback
import numpy as np
import threading
from typing import Dict, List, Any, Union, Tuple
from .utils import  _build_lithology_interval_data_section, load_lithology_group_data,extract_formation_and_well_from_context

from typing import Dict, List, Any, Union, Tuple
import os
import json
import time
import random
import traceback
import numpy as np
from typing import Dict, List, Any, Union, Tuple
from .utils import  _build_lithology_interval_data_section, load_lithology_group_data,extract_formation_and_well_from_context
from .log_definitions import log_metadata_definitions
import tiktoken

DEFAULT_TIKTOKEN_MODEL = "gpt-4o-mini"
DEFAULT_TIKTOKEN_ENCODING = "o200k_base"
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

        # Tokenizer initialization happens inside a lock because prompt counting
        # runs in a ThreadPoolExecutor; we want one deterministic initialization
        # instead of racing between HF and tiktoken fallbacks.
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
                    fallback_encoding_name = os.environ.get("TIKTOKEN_ENCODING", DEFAULT_TIKTOKEN_ENCODING)
                    cached_encoding = tiktoken.get_encoding(fallback_encoding_name)
                    _warn_tokenizer_once(
                        ("tiktoken-fallback", tiktoken_model_name),
                        "Warning: tiktoken does not have a registered encoding for "
                        f"model '{tiktoken_model_name}'. Falling back to '{fallback_encoding_name}'.",
                    )
                _TOKENIZER_CACHE[cache_key] = cached_encoding
    return "tiktoken", cached_encoding, tiktoken_model_name

LITHOLOGY_INTERVAL_DATA_PLACEHOLDER = "__LITHOLOGY_INTERVAL_DATA_SECTION__"
LITHOLOGY_TRUNCATION_NOTICE = (
    "\n\n[TRUNCATED: lithological interval data shortened to fit the model context budget.]\n"
)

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

def _trim_lithology_interval_section_for_context(
    system_message: str,
    user_prompt_template: str,
    lithology_interval_data_section_str: str,
    max_model_len: Optional[int],
    reserved_generation_tokens: Optional[int],
    model_name: Optional[str],
) -> str:
    """Trim only the lithology interval section so the chat request keeps output room."""
    resolved_max_model_len = max_model_len or _safe_int(os.environ.get("MAX_MODEL_LEN"))
    if not resolved_max_model_len or LITHOLOGY_INTERVAL_DATA_PLACEHOLDER not in user_prompt_template:
        return user_prompt_template.replace(
            LITHOLOGY_INTERVAL_DATA_PLACEHOLDER,
            lithology_interval_data_section_str,
        )

    resolved_reserved_tokens = _resolve_reserved_generation_tokens(reserved_generation_tokens, model_name)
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
    fixed_user_prompt = user_prompt_template.replace(LITHOLOGY_INTERVAL_DATA_PLACEHOLDER, "")
    fixed_prompt_tokens = _count_chat_tokens(
        [
            {"role": "system", "content": system_message},
            {"role": "user", "content": fixed_user_prompt},
        ],
        model_name=model_name,
    )
    available_for_lithology = prompt_budget_limit - fixed_prompt_tokens

    original_lithology_tokens = _count_prompt_tokens(lithology_interval_data_section_str, model_name)
    lithology_tokens = _encode_prompt_text(lithology_interval_data_section_str, model_name)
    total_lithology_tokens = len(lithology_tokens)

    def build_prompt_from_budget(token_budget: int) -> Tuple[str, str, int]:
        trimmed_lithology_section = _decode_prompt_tokens(
            lithology_tokens[:token_budget],
            model_name,
        )
        if token_budget < total_lithology_tokens:
            trimmed_lithology_section = (
                f"{trimmed_lithology_section}{LITHOLOGY_TRUNCATION_NOTICE}"
            )
        candidate_user_prompt = user_prompt_template.replace(
            LITHOLOGY_INTERVAL_DATA_PLACEHOLDER,
            trimmed_lithology_section,
        )
        candidate_chat_tokens = _count_chat_tokens(
            [
                {"role": "system", "content": system_message},
                {"role": "user", "content": candidate_user_prompt},
            ],
            model_name=model_name,
        )
        return trimmed_lithology_section, candidate_user_prompt, candidate_chat_tokens

    full_lithology_section, full_user_prompt, full_chat_tokens = build_prompt_from_budget(
        total_lithology_tokens
    )
    if full_chat_tokens <= prompt_budget_limit:
        print(
            "Prompt budget: "
            f"chat_fixed={fixed_prompt_tokens}, lithology={original_lithology_tokens}, "
            f"chat_total={full_chat_tokens}, budget_limit={prompt_budget_limit}, "
            f"reserve={resolved_reserved_tokens}, safety={safety_margin}, max={resolved_max_model_len}"
        )
        return full_user_prompt

    low = 0
    high = total_lithology_tokens
    best_lithology_section = ""
    best_user_prompt = user_prompt_template.replace(
        LITHOLOGY_INTERVAL_DATA_PLACEHOLDER,
        "",
    )
    best_chat_tokens = fixed_prompt_tokens
    best_token_budget = 0

    while low <= high:
        mid = (low + high) // 2
        candidate_section, candidate_user_prompt, candidate_chat_tokens = build_prompt_from_budget(mid)
        if candidate_chat_tokens <= prompt_budget_limit:
            best_lithology_section = candidate_section
            best_user_prompt = candidate_user_prompt
            best_chat_tokens = candidate_chat_tokens
            best_token_budget = mid
            low = mid + 1
        else:
            high = mid - 1

    print(
        "Prompt trim: "
        f"chat_fixed={fixed_prompt_tokens}, lithology_original={original_lithology_tokens}, "
        f"lithology_used={_count_prompt_tokens(best_lithology_section, model_name)}, "
        f"lithology_budget_tokens={best_token_budget}, chat_total={best_chat_tokens}, "
        f"budget_limit={prompt_budget_limit}, reserve={resolved_reserved_tokens}, "
        f"safety={safety_margin}, max={resolved_max_model_len}"
    )
    return best_user_prompt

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

def _build_single_formation_finetuned_model_answer_generation_prompt_lithology_basis(question: str, formation_name: str, 
                                                   question_categories: Dict[str, Any],
                                                   main_category: str, sub_category: str,
                                                   context_data: Dict[str, Any], difficulty: str,
                                                   revision_instructions: str = None,
                                                   use_plots: bool = False,
                                                   analysis_configs: Dict[str, Any] = None,
                                                   selected_lithology_features: List[str] = None,
                                                   use_lithology: bool = True,
                                                   max_model_len: Optional[int] = None,
                                                   reserved_generation_tokens: Optional[int] = None,
                                                   lithology_files_path: Optional[str] = None,
                                                   model_name: Optional[str] = None) -> Tuple[str, str, bool]:
    """Build the prompt for single-formation answer generation with lithology-based depth interval analysis for finetuned models."""
    # Extract formation name and well name from context data
    extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
    if extracted_formation_name:
        formation_name = extracted_formation_name
    
    if not well_name:
        raise ValueError("Could not extract well_name from context_data. Please check the context data structure.")
    
    print(f"Formation: {extracted_formation_name}, Well: {well_name}")
    
    # Load all lithology group data for this formation
    if use_lithology:
        if not selected_lithology_features:
            lithology_group_data = load_lithology_group_data(
                formation_name,
                main_category,
                well_name,
                lithology_files_path=lithology_files_path,
            )
        else:
            lithology_group_data = selected_lithology_features
    else:
        lithology_group_data = []
    
    category_info = question_categories.get(main_category, {})
    subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})
    
    if not subcategory_info:
        raise ValueError(f"Subcategory info for {main_category} -> {sub_category} not found")
    
    # Get analysis-specific configuration
    analysis_focus = "petrophysical"
    key_concepts = "log data characteristics"
    technical_areas = "log responses and data patterns"
    if analysis_configs:
        analysis_focus = analysis_configs.get("analysis_focus", "petrophysical")
        key_concepts = analysis_configs.get("key_concepts", "log data characteristics")
        technical_areas = analysis_configs.get("technical_areas", "log responses and data patterns")
    
    # Extract category requirements
    min_reqs_list_str = ', '.join(map(str, subcategory_info.get("minimum_input", [])))
    ideal_reqs_list_str = ', '.join(map(str, subcategory_info.get("ideal_input", [])))
    additional_info_str = '; '.join(map(str, subcategory_info.get("additional_extra_external_information", [])))
    
    internal_plot_guidance = ""
    formation_with_plots = False
    if use_plots and context_data.get("formation_plots"):
        available_plots = context_data["formation_plots"]
        formation_with_plots = formation_name in available_plots and available_plots[formation_name]
        if formation_with_plots:
            internal_plot_guidance = f"""
**INTERNAL VISUAL ENHANCEMENT GUIDANCE (FOR YOUR ANALYSIS ONLY - DO NOT MENTION PLOTS IN YOUR FINAL ANSWER):**
- You have access to well log plots for formation: {formation_name} showing lithological variations with depth
- Use these visual patterns to enhance your understanding of {analysis_focus} log behaviors, trends, and characteristics across different lithology intervals
- Leverage visual observations to make more accurate statements about {analysis_focus} patterns and lithological variations within the formation
- The plots help you identify subtle trends, anomalies, and relationships that support better formation analysis considering lithological heterogeneity
- Your final answer should reflect this enhanced understanding but NEVER mention the existence of plots or visual data
- Focus on making analytical statements that are more precise and insightful due to your visual understanding of lithological transitions
- Use the visual context to better interpret statistical data and identify meaningful {analysis_focus} patterns across different depth intervals with varying lithology

**CRITICAL: Your final answer must appear to be based solely on statistical data and well log information - no references to visual plots, images, charts, or visual analysis should appear in your response.**
"""
    
    revision_guidance_section = ""
    if revision_instructions and revision_instructions.strip():
        revision_guidance_section = f"""
**REVISION GUIDANCE (CRITICAL - Incorporate these specific changes into your new answer below for Formation Analysis {formation_name}):**
{revision_instructions}
Ensure your revised answer directly addresses these points while maintaining all other quality standards and the original question's focus on formation-level analysis of {formation_name} considering lithological depth intervals. Re-evaluate your previous data support in light of these revisions.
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
    
    # Build comprehensive lithology-based depth interval data section
    if use_lithology:
        lithology_interval_data_lines = _build_lithology_interval_data_section(
            lithology_group_data,
            formation_name,
            depth_unit=context_data.get("depth_unit", "m"),
        )
        lithology_interval_data_section_str = "\n".join(lithology_interval_data_lines)
        lithology_interval_data_section_str = f"""
        LITHOLOGICAL INTERVAL DATA AVAILABLE (Contextual lithological depth interval data, summaries, stats provided for *your formation-level answer generation* for {formation_name}):
        {lithology_interval_data_section_str}
        """
    else:
        lithology_interval_data_section_str = ""
    
    # system_message = f"You are an expert petrophysicist providing detailed, data-driven analytical answers about {analysis_focus}, {key_concepts}, {technical_areas} and their reservoir implications for geological formation: {formation_name}. Focus on comprehensive formation-level analysis considering lithological variations with depth. For statistical lookup questions, directly report values from provided statistics for each relevant depth interval. For HC questions, focus on {analysis_focus}-derived indicators and their patterns across different lithological intervals within the formation. Ensure all requested markers are present in your output, in the exact order specified. CRITICAL: Never mention visual data, plots, charts, or visual analysis in your final answer - this is for evaluation dataset creation. Always use proper measurement units as specified in the log metadata definitions. Format all answers as proper markdown with structured headings, tables for statistical data, and clear formatting that can be rendered correctly."

    # memory_str = permeability_memory_str
    # memory_str = porosity_memory_str
    # memory_str = lithology_memory_str
    # memory_str = hydrocarbon_memory_str
    # memory_str = numerical_memory_str
    # memory_str = saturation_memory_str
    # {memory_str}
    system_message = "You are an expert petrophysicist providing detailed, data-driven analytical answers about formation evaluation, key petrophysical concepts, and relevant technical areas, and their reservoir implications for the geological formation under study. Focus on comprehensive formation-level analysis considering lithological variations with depth. For statistical lookup questions, directly report values from provided statistics for each relevant depth interval. For hydrocarbon (HC) questions, focus on formation-evaluation-derived indicators and their patterns across different lithological intervals within the formation. Ensure all requested markers are present in your output, in the exact order specified. Always use proper measurement units as specified in the log metadata definitions. Format all answers as proper markdown with structured headings, tables for statistical data, and clear formatting that can be rendered correctly."
    # k2cot448 (K2V2 SFT on withsys_v2 CoT data): use the EXACT training system prompt (msswift_withsys_v2 jsonl)
    # PARQUET_ALIGNED_STAGE1 (2026-08-17): same training-specific system for parquet-trained
    # models (k2gs720 lesson — generic system was a train/eval mismatch; explicit env flag per
    # Gate B.2, printed in LAUNCH_CONTRACT; user layout stays default gs480 format).
    import os as _os
    if "k2-qwen35cot" in _os.environ.get("OPENAI_MODEL", "") or _os.environ.get("PARQUET_ALIGNED_STAGE1"):
        system_message = f"You are an expert petrophysicist providing data-driven analytical answers about {analysis_focus}, {key_concepts}, {technical_areas} and their reservoir implications for geological formation: {formation_name}. Focus on formation-level analysis considering lithological variations with depth. For statistical lookup questions, directly report values from provided statistics for each relevant depth interval. For HC questions, focus on {analysis_focus}-derived indicators and their patterns across different lithological intervals within the formation. Ensure all requested markers are present in your output, in the exact order specified. CRITICAL: Never mention visual data, plots, charts, or visual analysis in your final answer - this is for evaluation dataset creation. Always use proper measurement units as specified in the log metadata definitions. Format all answers as proper markdown with structured headings, tables for statistical data, and clear formatting that can be rendered correctly."

    # system_message = "You are an expert petrophysicist providing detailed, data-driven analytical answers about formation evaluation, key petrophysical concepts, and relevant technical areas, and their reservoir implications for the geological formation under study. Focus on comprehensive formation-level analysis considering lithological variations with depth. Prioritize direct, evidence-based answering. Use the provided data, statistics, markers, log metadata, and depth intervals as the primary basis for the response. Avoid unnecessary background theory, generic explanations, repeated statements, or speculative interpretation unless explicitly requested. For statistical lookup questions, directly report values from provided statistics for each relevant depth interval. Do not perform additional interpretation beyond what is needed to answer the question. For hydrocarbon (HC) questions, focus on formation-evaluation-derived indicators and their patterns across different lithological intervals within the formation. Keep interpretations tied to the strongest available evidence and avoid exhaustive discussion of secondary possibilities unless requested. Ensure all requested markers are present in your output, in the exact order specified. Always use proper measurement units as specified in the log metadata definitions. Format all answers as proper markdown with structured headings, tables for statistical data, and clear formatting that can be rendered correctly."

    user_prompt = f"""
    {question}

    {log_units_reference}

    {LITHOLOGY_INTERVAL_DATA_PLACEHOLDER}
    """

    # TF-GRPO learnt-experience injection (env-gated via EXPERIENCE_SET; see
    # _experience_inject.py). Block goes AHEAD of the units reference + context,
    # framed as internal decision rules. With EXPERIENCE_SET unset the prompt above
    # is emitted byte-identically (baseline untouched).
    if _os.environ.get("EXPERIENCE_SET"):
        import sys as _sys
        _pj = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
        if _pj not in _sys.path:
            _sys.path.insert(0, _pj)
        from _experience_inject import get_experience_block as _geb
        _exp_block = _geb("single_formation")
        user_prompt = f"""
    {question}

{_exp_block}

    {log_units_reference}

    {LITHOLOGY_INTERVAL_DATA_PLACEHOLDER}
    """

    # k2cot448: EXACT training user-prompt layout (msswift_withsys_v2 jsonl, verified 5562/5562)
    if "k2-qwen35cot" in _os.environ.get("OPENAI_MODEL", ""):
        if use_lithology:
            lithology_interval_data_section_str = (
                f"LITHOLOGICAL INTERVAL DATA AVAILABLE (Contextual lithological depth interval data, summaries, stats provided for *your formation-level answer generation* for {formation_name}):\n    "
                + "\n".join(lithology_interval_data_lines)
            )
        user_prompt = f"{question}\n\n{log_units_reference}\n    {LITHOLOGY_INTERVAL_DATA_PLACEHOLDER}\n    "

    # PARQUET_EXACT_GLUE (2026-08-17, gs720 end-to-end alignment): assemble the user prompt in
    # the training parquet's EXACT form — f"{q}\n\n{units}\n\n\n\n{data_block}" with the
    # unindented data header and depth-sorted section (SORT_LITH_FILES). Placeholder retained so
    # the budget trim below operates unchanged. OFF = byte-identical historical template.
    if _os.environ.get("PARQUET_EXACT_GLUE") and use_lithology:
        _hdr = ("LITHOLOGICAL INTERVAL DATA AVAILABLE (Contextual lithological depth "
                "interval data, summaries, stats provided for *your formation-level answer "
                f"generation* for {formation_name}):")
        user_prompt = (f"{question}\n\n{log_units_reference.rstrip()}\n\n\n\n"
                       f"{_hdr}\n{LITHOLOGY_INTERVAL_DATA_PLACEHOLDER}")
        lithology_interval_data_section_str = "\n".join(lithology_interval_data_lines)

    user_prompt = _trim_lithology_interval_section_for_context(
        system_message=system_message,
        user_prompt_template=user_prompt,
        lithology_interval_data_section_str=lithology_interval_data_section_str,
        max_model_len=max_model_len,
        reserved_generation_tokens=reserved_generation_tokens,
        model_name=model_name,
    )

    print(
        "************************************ Answer Generation Chat Prompt Total tokens******************** :"
        f"{_count_chat_tokens([{'role': 'system', 'content': system_message}, {'role': 'user', 'content': user_prompt}], model_name=model_name)}"
    )

    return system_message, user_prompt, formation_with_plots

def _build_single_formation_answer_generation_prompt_lithology_basis(question: str, formation_name: str, 
                                                   question_categories: Dict[str, Any],
                                                   main_category: str, sub_category: str,
                                                   context_data: Dict[str, Any], difficulty: str,
                                                   revision_instructions: str = None,
                                                   use_plots: bool = False,
                                                   analysis_configs: Dict[str, Any] = None,
                                                   selected_lithology_features: List[str] = None,
                                                   use_lithology: bool = True,
                                                   max_model_len: Optional[int] = None,
                                                   reserved_generation_tokens: Optional[int] = None,
                                                   lithology_files_path: Optional[str] = None,
                                                   model_name: Optional[str] = None) -> Tuple[str, str, bool]:
    """Build the prompt for single-formation answer generation with lithology-based depth interval analysis."""
    
    # Extract formation name and well name from context data
    extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
    if extracted_formation_name:
        formation_name = extracted_formation_name
    
    if not well_name:
        raise ValueError("Could not extract well_name from context_data. Please check the context data structure.")
    
    print(f"Formation: {extracted_formation_name}, Well: {well_name}")
    
    # Load all lithology group data for this formation
    if use_lithology:
        if not selected_lithology_features:
            lithology_group_data = load_lithology_group_data(
                formation_name,
                main_category,
                well_name,
                lithology_files_path=lithology_files_path,
            )
        else:
            lithology_group_data = selected_lithology_features
    else:
        lithology_group_data = []
    
    category_info = question_categories.get(main_category, {})
    subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})
    
    if not subcategory_info:
        raise ValueError(f"Subcategory info for {main_category} -> {sub_category} not found")

    # Extract category requirements
    min_reqs_list_str = ', '.join(map(str, subcategory_info.get("minimum_input", [])))
    ideal_reqs_list_str = ', '.join(map(str, subcategory_info.get("ideal_input", [])))
    additional_info_str = '; '.join(map(str, subcategory_info.get("additional_extra_external_information", [])))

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
    formation_with_plots = False
    if use_plots and context_data.get("formation_plots"):
        available_plots = context_data["formation_plots"]
        formation_with_plots = formation_name in available_plots and available_plots[formation_name]
        if formation_with_plots:
            internal_plot_guidance = f"""
**INTERNAL VISUAL ENHANCEMENT GUIDANCE (FOR YOUR ANALYSIS ONLY - DO NOT MENTION PLOTS IN YOUR FINAL ANSWER):**
- You have access to well log plots for formation: {formation_name} showing lithological variations with depth
- Use these visual patterns to enhance your understanding of {analysis_focus} log behaviors, trends, and characteristics across different lithology intervals
- Leverage visual observations to make more accurate statements about {analysis_focus} patterns and lithological variations within the formation
- The plots help you identify subtle trends, anomalies, and relationships that support better formation analysis considering lithological heterogeneity
- Your final answer should reflect this enhanced understanding but NEVER mention the existence of plots or visual data
- Focus on making analytical statements that are more precise and insightful due to your visual understanding of lithological transitions
- Use the visual context to better interpret statistical data and identify meaningful {analysis_focus} patterns across different depth intervals with varying lithology

**CRITICAL: Your final answer must appear to be based solely on statistical data and well log information - no references to visual plots, images, charts, or visual analysis should appear in your response.**
"""

    # Build comprehensive lithology-based depth interval data section
    if use_lithology:
        lithology_interval_data_lines = _build_lithology_interval_data_section(
            lithology_group_data,
            formation_name,
            depth_unit=context_data.get("depth_unit", "m"),
        )
        lithology_interval_data_section_str = "\n".join(lithology_interval_data_lines)
        lithology_interval_data_section_str = f"""
        LITHOLOGICAL INTERVAL DATA AVAILABLE (Contextual lithological depth interval data, summaries, stats provided for *your formation-level answer generation* for {formation_name}):
        {lithology_interval_data_section_str}
        """
    else:
        lithology_interval_data_section_str = ""

    # Revision guidance section
    revision_guidance_section = ""
    if revision_instructions and revision_instructions.strip():
        revision_guidance_section = f"""
**REVISION GUIDANCE (CRITICAL - Incorporate these specific changes into your new answer below for Formation Analysis {formation_name}):**
{revision_instructions}
Ensure your revised answer directly addresses these points while maintaining all other quality standards and the original question's focus on formation-level analysis of {formation_name} considering lithological depth intervals. Re-evaluate your previous data support in light of these revisions.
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
    system_message = f"You are an expert petrophysicist providing detailed, data-driven analytical answers about {analysis_focus}, {key_concepts}, {technical_areas} and their reservoir implications for geological formation: {formation_name}. Focus on comprehensive formation-level analysis considering lithological variations with depth. For statistical lookup questions, directly report values from provided statistics for each relevant depth interval. For HC questions, focus on {analysis_focus}-derived indicators and their patterns across different lithological intervals within the formation. Ensure all requested markers are present in your output, in the exact order specified. CRITICAL: Never mention visual data, plots, charts, or visual analysis in your final answer - this is for evaluation dataset creation. Always use proper measurement units as specified in the log metadata definitions. Format all answers as proper markdown with structured headings, tables for statistical data, and clear formatting that can be rendered correctly."

    # Enhanced answer prompt with formation-level analysis considering lithological depth intervals
    user_prompt = f"""You are an expert petrophysicist.
{revision_guidance_section}
{internal_plot_guidance}

Answer the question about **formation {formation_name}** with a **strong focus on {analysis_focus} characteristics, {key_concepts}, {technical_areas}, and their implications for reservoir quality across the formation, considering lithological variations with depth.**
For questions asking for specific statistical values, provide values for different depth intervals within **formation {formation_name}** where lithology changes occur.

**IMPORTANT: After your answer, include a separate step-by-step reasoning section explaining how you arrived at your answer, referencing the data, methods, and analysis used. Present the reasoning as its own section after the answer, following the reasoning guidelines provided below.**

**QUESTION TO ANSWER:**
Q: {question}

{log_units_reference}

**FORBIDDEN LANGUAGE - NEVER USE:**
- "ground truth", "provided data", "analysis results", "data coverage", "input dataset", "computation pipeline"
- "confidence in lithological breakdown", "data structure", "processing workflow", "analysis files"
- "based on detailed analysis of provided information", "data quality from input sources"
- Any reference to input data structure , specific variable names , column etc should not be used.  

**MARKDOWN FORMATTING REQUIREMENTS:**
- **Structure your entire answer using proper markdown formatting** with clear headings (##, ###), bullet points, and organized sections
- **For statistical data, ALWAYS use markdown tables with proper syntax:**
  - Include column headers with parameter names and units
  - Use actual newlines (not escaped \\n) for proper table rendering
  - Example table format:
    ```
    | Depth Interval (m/ft) | Parameter | Value | Unit |
    |---------------------|-----------|-------|------|
    | 8,245-8,390 | Porosity | 0.15 | fraction |
    | 8,390-8,620 | Resistivity | 25.4 | ohm-m |
    ```
- **Use markdown headers to organize content:**
  - ## Formation Overview
  - ## Statistical Analysis
  - ## Lithological Variations
  - ## Conclusions
- **Ensure proper markdown rendering** - avoid escaped characters in tables, use actual line breaks, and follow standard markdown syntax
- **All numerical data should be presented in tables when multiple values are discussed**

**ANSWER GUIDELINES ({difficulty.upper()}) for Formation Analysis {formation_name}:**
- **Try to be very concise and direct**
- Provide a **concise and analytical answer** that analyzes {analysis_focus}/{key_concepts} characteristics for **formation {formation_name}** as a whole, considering how lithology varies with depth.
- **Primary Focus on Formation-Level Analysis**: Your answer must center on {analysis_focus} analysis of formation {formation_name}, including formation-wide log values, distributions, relationships between different indicators, and how these aspects vary with depth due to lithological changes.
- **Use Available Insights**: Draw from the comprehensive formation evaluation to understand overall formation characteristics, key findings from different analytical approaches, and depth-based variations. Reference specific insights about formation behavior and trends.
- **Mandatory Depth Interval Referencing**: Always reference specific depth intervals when discussing formation characteristics (e.g., "the upper sandstone interval from 8,245-8,390 m/ft shows enhanced porosity", "the limestone section from 8,450-8,620 m/ft exhibits characteristics indicating..."). Never make general statements without depth context.
- **Formation-Wide Patterns and Variations**: State conclusions or descriptions about {analysis_focus}/{key_concepts} that characterize the entire formation {formation_name}, citing both statistical data and observed insights about how properties vary with depth due to lithological changes.
- **Use Proper Units**: Always include the correct measurement units when reporting log values, statistics, or measurements. Reference the log units provided above to ensure accuracy.
- **Integrate Formation Insights**: Incorporate key findings, trends, and interpretations about formation behavior, data quality, analytical approaches, and significant observations across different depth intervals.
- **Acknowledge Missing Information**: If key log parameters required for complete analysis are missing or insufficient for certain depth intervals, explicitly acknowledge these limitations and explain how they impact the analysis reliability (e.g., "porosity analysis limited due to missing neutron log data in the 8,300-8,400 m/ft interval", "resistivity interpretation constrained by lack of shallow resistivity measurements"). **CRITICAL: Always explain the importance of the missing information for providing a more complete and accurate analysis.** When additional external information would significantly improve the analysis, clearly state what information is needed, why it's important, and how it would enhance the formation evaluation for specific depth intervals (e.g., "Formation pressure data would enable more accurate saturation calculations", "Core calibration data would improve porosity model accuracy"). **Reference what data limitations were identified and how they affect different analytical approaches.**
- **Answer Formatting**: **Structure your answer with proper markdown formatting including structured headings, markdown tables for all numerical data (with units in column headers), clear conclusions sections, and follow the pattern of [general statement + factual details in tables + summary/conclusion] for each major point.**
- **Statistical Data Presentation**: **When presenting statistical values, ALWAYS format as markdown tables with proper column headers including units. Use actual newlines for table syntax - do not escape newline characters. Include depth intervals, parameter names, values, and units in clearly organized table format.**
- **Be Factual for Formation Analysis**: Base statements on the provided lithological interval data and analysis results from across the formation. Only make claims that can be supported by available data for specific depth intervals. **Support your conclusions with documented analytical findings.**
- **Data Quality Assessment**: Comment on data quality, coverage, and completeness for different depth intervals and how this affects the confidence level of your analysis. **Reference data quality indicators, analytical reliability, and confidence levels for different depth ranges.**
- If {additional_info_str} is relevant for a more complete formation evaluation considering lithological variations, mention it with reference to specific depth intervals where it would be most beneficial, drawing insights about where additional information would have the greatest impact.
- Address data limitations noted in the available lithological interval data and how they impact the formation analysis for specific depth ranges. **Cross-reference these limitations with observed findings.**
- **CRITICAL FOR EVALUATION DATASET**: Your answer must appear to be based solely on well log data statistics and analysis summary from the formation. DO NOT mention lithology group names, group classifications, visual analysis, analysis files, data generation processes, or computational workflows. Refer to lithological variations by depth intervals and rock types naturally as expert observations.
- **USING DERVIED LOGS ** If the answer can be framed using derived logs , then dont use raw logs since derived logs are computed using raw logs themselves.

**REASONING (SIMPLE & DATA-FOCUSED for Formation Analysis - cite only the provided data sources):**
- **Stictly Reference notes from Statistics computations notes and analysis summary** to inform the user about how the calculations were done , what method was used for analysis , what equations were used 
- **Reference Formation Insights**: Begin by referencing overall formation characteristics, analytical approaches used, key findings, and significant trends observed across depth intervals
- **Strictly Cite Calculation Methods used from the notes given only**: Use available computation details to explain specific calculation methods, equations, and parameters used in the formation evaluation
- **Depth Interval Analysis**: Use both formation insights and lithological interval data together to explain how different analytical approaches were applied across various depth ranges and what patterns were observed
- **Data Sources Integration**: Cite how observed findings align with or explain the patterns seen in the lithological interval statistical data
- **Missing Data Context**: Reference what was observed about missing log parameters, data gaps, or analytical limitations for specific depth intervals and how these affected the overall formation evaluation
- **Formation Insights**: Quote or reference specific observations about formation behavior, data quality assessments, analytical confidence levels, and interpretation reliability across different depth ranges
- **Calculation Context**: When computation details specify calculation methods, cite these in the context of how they were applied.
- **Quality and Confidence**: Reference observed data quality, analytical reliability, and confidence levels for different analytical approaches and depth intervals
- **Always include proper units when citing numerical values from any data source** (e.g., "Mean RHOB of 2.35 g/cm³ observed for interval X")
- **Mandatory Formation Citations**: Every reasoning point should reference observations about analytical approaches, findings, or data quality for specific depth intervals
- **External Information Needs**: Reference what was identified as key missing information or additional data that would improve the formation evaluation for specific depth ranges
- **Derived Logs**: Mention how the mentioned derived log was computed and used.

MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
- [{min_reqs_list_str if min_reqs_list_str else 'None'}]
IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
- [{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]
ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
- [{additional_info_str if additional_info_str else 'None'}]

{LITHOLOGY_INTERVAL_DATA_PLACEHOLDER}

**IMPORTANT: Ensure your entire response strictly follows the OUTPUT FORMAT specified below, including all markers.**
**DO NOT FORGET TO ADD ALL THE BELOW MARKERS**
**CRITICAL: Format your entire answer as proper markdown with structured headings, tables for numerical data, and clear organization that can be rendered correctly via IPython.display.Markdown() or similar markdown renderers.**

OUTPUT FORMAT (Strictly Adhere):
A: [Comprehensive, analytical, **{analysis_focus}/{key_concepts}-focused** answer for **formation {formation_name}** formatted as proper markdown with structured headings (##, ###), markdown tables for all statistical data (with units in headers), and clear organization. **CRITICAL: Integrate formation insights throughout your answer, referencing specific findings, trends, and analytical results for different depth intervals as natural expert observations.** MUST reference specific depth intervals throughout (e.g., "the 8,245-8,390 m/ft interval shows...", "formation evaluation reveals the limestone section from 8,450-8,620 m/ft exhibits..."). **For statistical data, use markdown tables with proper syntax and actual newlines - do not escape newline characters. Include depth intervals, parameter names, values, and units in organized table format.** Follow markdown structure with [## heading + formation insights + factual details in tables + ### conclusion] pattern. If a direct statistical lookup, present values in clear markdown tables for relevant depth intervals WITH PROPER UNITS in column headers, supported by observed findings. If HC related, focus on {analysis_focus}-based indicators and their characteristics across different lithological intervals WITH PROPER UNITS and specific depth references in markdown tables, incorporating formation interpretations. **MANDATORY: Acknowledge any missing log parameters, data limitations, or additional external information needs that affect analysis confidence for specific depth ranges, referencing what was observed about these limitations. Explain the importance of missing information for providing more complete and accurate analysis, drawing from insights about data gaps and their impact.** NO MENTION of lithology group names, group classifications, visual data, plots, charts, analysis files, data generation processes, computational workflows, or analytical software.]

REASONING:
[Bulleted list citing the provided data sources to explain the analytical approach. **CRITICAL: Reference formation insights about overall formation characteristics, analytical approaches, and key findings across depth intervals as natural expert observations. Then reference specific calculation details and lithological interval data.** Cite how the formation was evaluated, interpretation methods applied, and significant trends observed across different depth ranges. Cross-reference observed findings with statistical data from lithological intervals. For each point, include proper units and mandatory depth interval references. Acknowledge missing data, insufficient coverage, or quality issues as observed during formation evaluation and how these affected different analytical approaches. Reference what was identified as critical missing information for improving formation evaluation. NO external methodological references and NO mentions of analysis files, data generation processes, computational workflows, or analytical software - only cite what was observed and calculated.]

MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
[{min_reqs_list_str if min_reqs_list_str else 'None'}]

IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
[{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]

ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
[{additional_info_str if additional_info_str else 'None'}]

DIFFICULTY: {difficulty}

**Generate now in proper markdown format with structured headings, markdown tables for numerical data (using actual newlines), and clear organization suitable for rendering via IPython.display.Markdown() or similar markdown renderers.**
"""

    user_prompt = _trim_lithology_interval_section_for_context(
        system_message=system_message,
        user_prompt_template=user_prompt,
        lithology_interval_data_section_str=lithology_interval_data_section_str,
        max_model_len=max_model_len,
        reserved_generation_tokens=reserved_generation_tokens,
        model_name=model_name,
    )
    
    print(
        "************************************ Answer Generation Chat Prompt Total tokens******************** :"
        f"{_count_chat_tokens([{'role': 'system', 'content': system_message}, {'role': 'user', 'content': user_prompt}], model_name=model_name)}"
    )

    with open("/tmp/context_test.txt", "w") as f:
        f.write(user_prompt)
    
    # TD3_GS480_ALIGN (2026-09-15): reproduce the k2-think GRPO training parquet layout EXACTLY using the parquet
    # builder's own code (qwen3_8b_grpo_gen/scripts/convert_luna_gpt56_to_gs480_grpo.py): gs480 category system with
    # the formation substituted + bare question + gs480 units block + "\n\n\n\n" + the standard-template DATA block
    # (header/first line dedented by 4, cut at the OUTPUT FORMAT marker). Env-gated; OFF = byte-identical standard prompt.
    import os as _os
    if _os.environ.get("TD3_GS480_ALIGN"):
        import sys as _sys
        _sp = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))
        if _sp not in _sys.path: _sys.path.insert(0, _sp)
        import _td3_assets as _core   # frozen GRPO-training templates (data/assets/td3_gs480_prompt_assets.json)
        global _TD3_ALIGN_ASSETS
        try: _TD3_ALIGN_ASSETS
        except NameError:
            _TD3_ALIGN_ASSETS = _core.load_reference_assets()
        _systems, _units, _ = _TD3_ALIGN_ASSETS
        _cat = _os.environ.get("EVAL_CATEGORY", "").strip().lower()
        _key = ("single", _cat)
        if _key not in _systems:
            raise RuntimeError(f"TD3_GS480_ALIGN: no reference system for {_key}; set EVAL_CATEGORY")
        _q = _core.normalize_spaces(question)
        _data = _core.extract_data_block(user_prompt, "single")
        system_message = _systems[_key].format(formation=formation_name, unit="")
        user_prompt = f"{_q}\n\n{_units[_key]}\n\n\n\n{_data}"
        print(f"[TD3_GS480_ALIGN] applied: cat={_cat} formation={formation_name} user_chars={len(user_prompt)}")
        if _os.environ.get("GS320_GRCO") == "1":
            from _grco_experience import inject
            _grco_sel = None
            if _os.environ.get("MWEXP_INLINE_SELECT") == "1":   # K2H gs200 GRCO selection arm: ids parsed from the statistics selection call
                with MWEXP_INLINE_LOCK:
                    _grco_sel = MWEXP_INLINE_SELECTIONS.get(" ".join(str(question).split()))
            user_prompt = inject(system_message, user_prompt, _q, _units[_key], _data,
                formation_name, model_name, max_model_len, reserved_generation_tokens,
                _count_chat_tokens, _trim_lithology_interval_section_for_context,
                LITHOLOGY_INTERVAL_DATA_PLACEHOLDER, selected_ids=_grco_sel)

    return system_message, user_prompt, formation_with_plots


# def _build_single_formation_answer_generation_prompt_lithology_basis(question: str, formation_name: str, 
#                                                    question_categories: Dict[str, Any],
#                                                    main_category: str, sub_category: str,
#                                                    context_data: Dict[str, Any], difficulty: str,
#                                                    revision_instructions: str = None,
#                                                    use_plots: bool = False,
#                                                    analysis_configs: Dict[str, Any] = None,
#                                                    selected_lithology_features: List[str] = None,
#                                                    use_lithology: bool = True) -> Tuple[str, str, bool]:
#     """Build the prompt for single-formation answer generation with lithology-based depth interval analysis."""
    
#     # Extract formation name and well name from context data
#     extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
#     if extracted_formation_name:
#         formation_name = extracted_formation_name
    
#     if not well_name:
#         raise ValueError("Could not extract well_name from context_data. Please check the context data structure.")
    
#     print(f"Formation: {extracted_formation_name}, Well: {well_name}")
    
#     # Load all lithology group data for this formation
#     if use_lithology:
#         if not selected_lithology_features:
#             lithology_group_data = load_lithology_group_data(formation_name, main_category, well_name)
#         else:
#             lithology_group_data = selected_lithology_features
#     else:
#         lithology_group_data = []
    
#     category_info = question_categories.get(main_category, {})
#     subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})
    
#     if not subcategory_info:
#         raise ValueError(f"Subcategory info for {main_category} -> {sub_category} not found")

#     # Extract category requirements
#     min_reqs_list_str = ', '.join(map(str, subcategory_info.get("minimum_input", [])))
#     ideal_reqs_list_str = ', '.join(map(str, subcategory_info.get("ideal_input", [])))
#     additional_info_str = '; '.join(map(str, subcategory_info.get("additional_extra_external_information", [])))

#     # Get analysis-specific configuration
#     analysis_focus = "petrophysical"
#     key_concepts = "log data characteristics"
#     technical_areas = "log responses and data patterns"
#     if analysis_configs:
#         analysis_focus = analysis_configs.get("analysis_focus", "petrophysical")
#         key_concepts = analysis_configs.get("key_concepts", "log data characteristics")
#         technical_areas = analysis_configs.get("technical_areas", "log responses and data patterns")

#     # Enhanced instructions when plots are available (INTERNAL USE ONLY)
#     internal_plot_guidance = ""
#     formation_with_plots = False
#     if use_plots and context_data.get("formation_plots"):
#         available_plots = context_data["formation_plots"]
#         formation_with_plots = formation_name in available_plots and available_plots[formation_name]
#         if formation_with_plots:
#             internal_plot_guidance = f"""
# **INTERNAL VISUAL ENHANCEMENT GUIDANCE (FOR YOUR ANALYSIS ONLY - DO NOT MENTION PLOTS IN YOUR FINAL ANSWER):**
# - You have access to well log plots for formation: {formation_name} showing lithological variations with depth
# - Use these visual patterns to enhance your understanding of {analysis_focus} log behaviors, trends, and characteristics across different lithology intervals
# - Leverage visual observations to make more accurate statements about {analysis_focus} patterns and lithological variations within the formation
# - The plots help you identify subtle trends, anomalies, and relationships that support better formation analysis considering lithological heterogeneity
# - Your final answer should reflect this enhanced understanding but NEVER mention the existence of plots or visual data
# - Focus on making analytical statements that are more precise and insightful due to your visual understanding of lithological transitions
# - Use the visual context to better interpret statistical data and identify meaningful {analysis_focus} patterns across different depth intervals with varying lithology

# **CRITICAL: Your final answer must appear to be based solely on statistical data and well log information - no references to visual plots, images, charts, or visual analysis should appear in your response.**
# """

#     # Build comprehensive lithology-based depth interval data section
#     if use_lithology:
#         lithology_interval_data_lines = _build_lithology_interval_data_section(lithology_group_data, formation_name)
#         lithology_interval_data_section_str = "\n".join(lithology_interval_data_lines)
#         lithology_interval_data_section_str = f"""
#         LITHOLOGICAL INTERVAL DATA AVAILABLE (Contextual lithological depth interval data, summaries, stats provided for *your formation-level answer generation* for {formation_name}):
#         {lithology_interval_data_section_str}
#         """
#     else:
#         lithology_interval_data_section_str = ""

#     # Revision guidance section
#     revision_guidance_section = ""
#     if revision_instructions and revision_instructions.strip():
#         revision_guidance_section = f"""
# **REVISION GUIDANCE (CRITICAL - Incorporate these specific changes into your new answer below for Formation Analysis {formation_name}):**
# {revision_instructions}
# Ensure your revised answer directly addresses these points while maintaining all other quality standards and the original question's focus on formation-level analysis of {formation_name} considering lithological depth intervals. Re-evaluate your previous data support in light of these revisions.
# """

#     # Create log units reference string for the prompt
#     log_units_reference = "LOG MEASUREMENT UNITS REFERENCE (Use these standard units when reporting values):\n"
#     for log_name, metadata in log_metadata_definitions.items():
#         unit = metadata.get('unit', '')
#         descr = metadata.get('descr', '')
#         if unit:
#             log_units_reference += f"- {log_name}: {unit} ({descr})\n"
#         else:
#             log_units_reference += f"- {log_name}: dimensionless ({descr})\n"

#     # Memory (Training-free GRPO)
#     # memory_str = permeability_memory_str
#     # memory_str = porosity_memory_str
#     # memory_str = saturation_memory_str
#     # memory_str = numerical_memory_str
#     # memory_str = hydrocarbon_memory_str
#     # memory_str = lithology_memory_str
#     memory_str = porosity_k2v2memory_str
    
    
#     # Build system message
#     system_message = f"You are an expert petrophysicist providing detailed, data-driven analytical answers about {analysis_focus}, {key_concepts}, {technical_areas} and their reservoir implications for geological formation: {formation_name}. Focus on comprehensive formation-level analysis considering lithological variations with depth. For statistical lookup questions, directly report values from provided statistics for each relevant depth interval. For HC questions, focus on {analysis_focus}-derived indicators and their patterns across different lithological intervals within the formation. Ensure all requested markers are present in your output, in the exact order specified. CRITICAL: Never mention visual data, plots, charts, or visual analysis in your final answer - this is for evaluation dataset creation. Always use proper measurement units as specified in the log metadata definitions. Format all answers as proper markdown with structured headings, tables for statistical data, and clear formatting that can be rendered correctly."

#     # Enhanced answer prompt with formation-level analysis considering lithological depth intervals
#     user_prompt = f"""You are an expert petrophysicist.
# {revision_guidance_section}
# {internal_plot_guidance}

# Answer the question about **formation {formation_name}** with a **strong focus on {analysis_focus} characteristics, {key_concepts}, {technical_areas}, and their implications for reservoir quality across the formation, considering lithological variations with depth.**
# For questions asking for specific statistical values, provide values for different depth intervals within **formation {formation_name}** where lithology changes occur.

# **IMPORTANT: After your answer, include a separate step-by-step reasoning section explaining how you arrived at your answer, referencing the data, methods, and analysis used. Present the reasoning as its own section after the answer, following the reasoning guidelines provided below.**

# **QUESTION TO ANSWER:**
# Q: {question}

# {log_units_reference}

# **FORBIDDEN LANGUAGE - NEVER USE:**
# - "ground truth", "provided data", "analysis results", "data coverage", "input dataset", "computation pipeline"
# - "confidence in lithological breakdown", "data structure", "processing workflow", "analysis files"
# - "based on detailed analysis of provided information", "data quality from input sources"
# - Any reference to input data structure , specific variable names , column etc should not be used.  

# {memory_str}

# **MARKDOWN FORMATTING REQUIREMENTS:**
# - **Structure your entire answer using proper markdown formatting** with clear headings (##, ###), bullet points, and organized sections
# - **For statistical data, ALWAYS use markdown tables with proper syntax:**
#   - Include column headers with parameter names and units
#   - Use actual newlines (not escaped \\n) for proper table rendering
#   - Example table format:
#     ```
#     | Depth Interval (m/ft) | Parameter | Value | Unit |
#     |---------------------|-----------|-------|------|
#     | 8,245-8,390 | Porosity | 0.15 | fraction |
#     | 8,390-8,620 | Resistivity | 25.4 | ohm-m |
#     ```
# - **Use markdown headers to organize content:**
#   - ## Formation Overview
#   - ## Statistical Analysis
#   - ## Lithological Variations
#   - ## Conclusions
# - **Ensure proper markdown rendering** - avoid escaped characters in tables, use actual line breaks, and follow standard markdown syntax
# - **All numerical data should be presented in tables when multiple values are discussed**

# **ANSWER GUIDELINES ({difficulty.upper()}) for Formation Analysis {formation_name}:**
# - **Try to be very concise and direct**
# - Provide a **concise and analytical answer** that analyzes {analysis_focus}/{key_concepts} characteristics for **formation {formation_name}** as a whole, considering how lithology varies with depth.
# - **Primary Focus on Formation-Level Analysis**: Your answer must center on {analysis_focus} analysis of formation {formation_name}, including formation-wide log values, distributions, relationships between different indicators, and how these aspects vary with depth due to lithological changes.
# - **Use Available Insights**: Draw from the comprehensive formation evaluation to understand overall formation characteristics, key findings from different analytical approaches, and depth-based variations. Reference specific insights about formation behavior and trends.
# - **Mandatory Depth Interval Referencing**: Always reference specific depth intervals when discussing formation characteristics (e.g., "the upper sandstone interval from 8,245-8,390 m/ft shows enhanced porosity", "the limestone section from 8,450-8,620 m/ft exhibits characteristics indicating..."). Never make general statements without depth context.
# - **Formation-Wide Patterns and Variations**: State conclusions or descriptions about {analysis_focus}/{key_concepts} that characterize the entire formation {formation_name}, citing both statistical data and observed insights about how properties vary with depth due to lithological changes.
# - **Use Proper Units**: Always include the correct measurement units when reporting log values, statistics, or measurements. Reference the log units provided above to ensure accuracy.
# - **Integrate Formation Insights**: Incorporate key findings, trends, and interpretations about formation behavior, data quality, analytical approaches, and significant observations across different depth intervals.
# - **Acknowledge Missing Information**: If key log parameters required for complete analysis are missing or insufficient for certain depth intervals, explicitly acknowledge these limitations and explain how they impact the analysis reliability (e.g., "porosity analysis limited due to missing neutron log data in the 8,300-8,400 m/ft interval", "resistivity interpretation constrained by lack of shallow resistivity measurements"). **CRITICAL: Always explain the importance of the missing information for providing a more complete and accurate analysis.** When additional external information would significantly improve the analysis, clearly state what information is needed, why it's important, and how it would enhance the formation evaluation for specific depth intervals (e.g., "Formation pressure data would enable more accurate saturation calculations", "Core calibration data would improve porosity model accuracy"). **Reference what data limitations were identified and how they affect different analytical approaches.**
# - **Answer Formatting**: **Structure your answer with proper markdown formatting including structured headings, markdown tables for all numerical data (with units in column headers), clear conclusions sections, and follow the pattern of [general statement + factual details in tables + summary/conclusion] for each major point.**
# - **Statistical Data Presentation**: **When presenting statistical values, ALWAYS format as markdown tables with proper column headers including units. Use actual newlines for table syntax - do not escape newline characters. Include depth intervals, parameter names, values, and units in clearly organized table format.**
# - **Be Factual for Formation Analysis**: Base statements on the provided lithological interval data and analysis results from across the formation. Only make claims that can be supported by available data for specific depth intervals. **Support your conclusions with documented analytical findings.**
# - **Data Quality Assessment**: Comment on data quality, coverage, and completeness for different depth intervals and how this affects the confidence level of your analysis. **Reference data quality indicators, analytical reliability, and confidence levels for different depth ranges.**
# - If {additional_info_str} is relevant for a more complete formation evaluation considering lithological variations, mention it with reference to specific depth intervals where it would be most beneficial, drawing insights about where additional information would have the greatest impact.
# - Address data limitations noted in the available lithological interval data and how they impact the formation analysis for specific depth ranges. **Cross-reference these limitations with observed findings.**
# - **CRITICAL FOR EVALUATION DATASET**: Your answer must appear to be based solely on well log data statistics and analysis summary from the formation. DO NOT mention lithology group names, group classifications, visual analysis, analysis files, data generation processes, or computational workflows. Refer to lithological variations by depth intervals and rock types naturally as expert observations.
# - **USING DERVIED LOGS ** If the answer can be framed using derived logs , then dont use raw logs since derived logs are computed using raw logs themselves.

# **REASONING (SIMPLE & DATA-FOCUSED for Formation Analysis - cite only the provided data sources):**
# - **Stictly Reference notes from Statistics computations notes and analysis summary** to inform the user about how the calculations were done , what method was used for analysis , what equations were used 
# - **Reference Formation Insights**: Begin by referencing overall formation characteristics, analytical approaches used, key findings, and significant trends observed across depth intervals
# - **Strictly Cite Calculation Methods used from the notes given only**: Use available computation details to explain specific calculation methods, equations, and parameters used in the formation evaluation
# - **Depth Interval Analysis**: Use both formation insights and lithological interval data together to explain how different analytical approaches were applied across various depth ranges and what patterns were observed
# - **Data Sources Integration**: Cite how observed findings align with or explain the patterns seen in the lithological interval statistical data
# - **Missing Data Context**: Reference what was observed about missing log parameters, data gaps, or analytical limitations for specific depth intervals and how these affected the overall formation evaluation
# - **Formation Insights**: Quote or reference specific observations about formation behavior, data quality assessments, analytical confidence levels, and interpretation reliability across different depth ranges
# - **Calculation Context**: When computation details specify calculation methods, cite these in the context of how they were applied.
# - **Quality and Confidence**: Reference observed data quality, analytical reliability, and confidence levels for different analytical approaches and depth intervals
# - **Always include proper units when citing numerical values from any data source** (e.g., "Mean RHOB of 2.35 g/cm³ observed for interval X")
# - **Mandatory Formation Citations**: Every reasoning point should reference observations about analytical approaches, findings, or data quality for specific depth intervals
# - **External Information Needs**: Reference what was identified as key missing information or additional data that would improve the formation evaluation for specific depth ranges
# - **Derived Logs**: Mention how the mentioned derived log was computed and used.

# MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
# - [{min_reqs_list_str if min_reqs_list_str else 'None'}]
# IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
# - [{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]
# ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
# - [{additional_info_str if additional_info_str else 'None'}]

# {lithology_interval_data_section_str}

# OUTPUT FORMAT (Strictly Adhere):
# A: [Comprehensive, analytical, **{analysis_focus}/{key_concepts}-focused** answer for **formation {formation_name}** formatted as proper markdown with structured headings (##, ###), markdown tables for all statistical data (with units in headers), and clear organization. **CRITICAL: Integrate formation insights throughout your answer, referencing specific findings, trends, and analytical results for different depth intervals as natural expert observations.** MUST reference specific depth intervals throughout (e.g., "the 8,245-8,390 m/ft interval shows...", "formation evaluation reveals the limestone section from 8,450-8,620 m/ft exhibits..."). **For statistical data, use markdown tables with proper syntax and actual newlines - do not escape newline characters. Include depth intervals, parameter names, values, and units in organized table format.** Follow markdown structure with [## heading + formation insights + factual details in tables + ### conclusion] pattern. If a direct statistical lookup, present values in clear markdown tables for relevant depth intervals WITH PROPER UNITS in column headers, supported by observed findings. If HC related, focus on {analysis_focus}-based indicators and their characteristics across different lithological intervals WITH PROPER UNITS and specific depth references in markdown tables, incorporating formation interpretations. **MANDATORY: Acknowledge any missing log parameters, data limitations, or additional external information needs that affect analysis confidence for specific depth ranges, referencing what was observed about these limitations. Explain the importance of missing information for providing more complete and accurate analysis, drawing from insights about data gaps and their impact.** NO MENTION of lithology group names, group classifications, visual data, plots, charts, analysis files, data generation processes, computational workflows, or analytical software.]

# REASONING:
# [Bulleted list citing the provided data sources to explain the analytical approach. **CRITICAL: Reference formation insights about overall formation characteristics, analytical approaches, and key findings across depth intervals as natural expert observations. Then reference specific calculation details and lithological interval data.** Cite how the formation was evaluated, interpretation methods applied, and significant trends observed across different depth ranges. Cross-reference observed findings with statistical data from lithological intervals. For each point, include proper units and mandatory depth interval references. Acknowledge missing data, insufficient coverage, or quality issues as observed during formation evaluation and how these affected different analytical approaches. Reference what was identified as critical missing information for improving formation evaluation. NO external methodological references and NO mentions of analysis files, data generation processes, computational workflows, or analytical software - only cite what was observed and calculated.]

# MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
# [{min_reqs_list_str if min_reqs_list_str else 'None'}]

# IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
# [{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]

# ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
# [{additional_info_str if additional_info_str else 'None'}]

# DIFFICULTY: {difficulty}

# **Generate now in proper markdown format with structured headings, markdown tables for numerical data (using actual newlines), and clear organization suitable for rendering via IPython.display.Markdown() or similar markdown renderers.**
# """
    
#     print(f"************************************ Answer Generation User Prompt Total tokens******************** :{len(encoding.encode(user_prompt))}")
    
#     return system_message, user_prompt, formation_with_plots

import threading as _mwexp_threading
MWEXP_INLINE_SELECTIONS = {}
MWEXP_INLINE_LOCK = _mwexp_threading.Lock()

def _build_single_formation_feature_selection_prompt_lithology_basis(
    question: str, section_name: str, available_keys: List[str]
) -> Tuple[str, str]:
    """Build the prompt to select features for generating answers based on question and available lithology context."""

    # Convert available keys to a formatted string
    available_keys_str = "\n".join([f"  - {key}" for key in sorted(available_keys)])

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

{log_units_reference}

Question to Answer: {question}

Guidelines for selection:
1. Consider what the question is asking, referring the LOG MEASUREMENT UNITS REFERENCE , determine which lithology-related measurements or derived statistics that is available in the {section_name} section could help answer it.
2. Select both direct indicators and supportive features that might improve interpretability or accuracy.
3. Prefer a reasonably broad but still focused selection — avoid extreme minimalism, but do not include irrelevant keys.
4. Always return ONLY a valid JSON array of key paths, nothing else.

IMPORTANT NOTES:
- If the question is asking about the petrophysical properties, then you need to consider lithological variation, so need select the columns/log curves that related to mineral or lithology
- For lithological relevant need refer to the mineral volumetric log curves like VCLAY, VLIM, VDOL.

Example format:
["statistics.PHIS_overall", "statistics.lithology_distribution", "derived.GR_cluster"]
"""
    
    import os as _mo, json as _mj
    if _mo.environ.get("MWEXP_INLINE_SELECT") and section_name == "statistics" and _mo.environ.get("MWEXP_JSON"):
        _rules = _mj.load(open(_mo.environ["MWEXP_JSON"]))
        _ks = sorted(_rules, key=lambda k: int(k.lstrip("G")))
        _rule_list = "\n".join(f"[{k}] {_rules[k]}" for k in _ks)
        system_message = system_message.replace(
            "Respond strictly with a valid JSON array of key paths, with no extra formatting, text, or explanations.",
            "Respond with exactly two lines: first a line `GUIDELINES: [...]` (a JSON array of guideline IDs), then the "
            "JSON array of key paths as the final line. No other text.")
        user_prompt += f"""
ADDITIONAL TASK — GUIDELINE SELECTION (same response, no extra call):
Below are analyst guidelines for this question category. Select ONLY those whose trigger conditions are plausibly met by
THIS question and the available key paths above (availability of logs/statistics is visible in the key list). Be selective —
irrelevant guidelines hurt. At most 20 IDs; an empty list is allowed.

GUIDELINES:
{_rule_list}

OUTPUT FORMAT (exactly two lines, nothing else):
GUIDELINES: ["G3", "G17"]
["statistics.PHIS_overall", "statistics.PHID_overall"]
"""
        print(f"[MWEXP inline] guideline selection folded into statistics feature-selection prompt ({len(_ks)} rules)")
    print(
        "************************************ Feature Selection Chat Prompt Total tokens******************** :"
        f"{_count_chat_tokens([{'role': 'system', 'content': system_message}, {'role': 'user', 'content': user_prompt}])}"
    )

    return system_message, user_prompt


def _build_single_formation_question_generation_prompt_lithology_basis(well_name, formation_name: str, question_categories: Dict[str, Any],
                                                     main_category: str, sub_category: str,
                                                     context_data: Dict[str, Any], analysis_config, use_plots, difficulty: str = "hard",
                                                     use_lithology: bool = True, generate_question_only: bool = False) -> Tuple[str, str, bool]:
    """Build the prompt for single-formation question generation with lithology context."""

    # --- Difficulty handling -------------------------------------------------
    # Normalize and validate difficulty
    difficulty_normalized = (difficulty or "medium").strip().lower()
    valid_difficulties = {"easy", "medium", "hard", "very hard"}

    if difficulty_normalized not in valid_difficulties:
        difficulty_normalized = "medium"

    difficulty_descriptions = {
        "easy": (
            "focus on basic, high-level formation evaluation with simple, single-step analysis "
            "and minimal technical coupling between concepts."
        ),
        "medium": (
            "aim for standard petrophysical evaluation questions with moderate reasoning depth, "
            "connecting a few related concepts without being overly complex."
        ),
        "hard": (
            "frame questions that require multi-step reasoning, integrating several petrophysical "
            "concepts and interpretations within the formation."
        ),
        "very hard": (
            "frame highly advanced, research-level questions requiring deep, multi-step reasoning, "
            "integration of multiple advanced concepts, and critical evaluation of complex scenarios."
        ),
    }

    difficulty_text = difficulty_descriptions[difficulty_normalized]
    difficulty_label_for_prompt = difficulty_normalized.upper()


    category_info = question_categories.get(main_category, {})
    subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})

    formation_name = formation_name.split("_")[0]
    
    if not subcategory_info:
        raise ValueError(f"No subcategory info found for {main_category}/{sub_category}")
    
    if use_lithology:
        # Load lithology group data to enhance question generation context
        lithology_group_data = load_lithology_group_data(formation_name, main_category, well_name, generate_question_only=generate_question_only)
    else:
        lithology_group_data = []

    # Get example question styles
    example_q_style_list = subcategory_info.get("example_question_style", [
        f"Analyze the {sub_category.lower().replace('_',' ')} characteristics of {{FORMATION_NAME}}."
    ])
    example_q_style_template = (
        np.random.choice(example_q_style_list) 
        if isinstance(example_q_style_list, list) and example_q_style_list 
        else str(example_q_style_list)
    )
    
    # Replace formation placeholders
    example_q_style = example_q_style_template.replace("{FORMATION_NAME}", formation_name)
    example_q_style = example_q_style.replace("{FORMATION}", formation_name)
    
    # Extract category requirements
    min_reqs_list_str = ', '.join(map(str, subcategory_info.get("minimum_input", [])))
    ideal_reqs_list_str = ', '.join(map(str, subcategory_info.get("ideal_input", [])))
    additional_info_str = '; '.join(map(str, subcategory_info.get("additional_extra_external_information", [])))
    
    display_main_category_name = main_category.replace("_", " ").title()
    display_sub_category_name = sub_category.replace("_", " ").title()
    display_category_for_qgen = f"{display_main_category_name} (Focus: {display_sub_category_name})"
    
    # Enhanced internal guidance when plots are available (COMPLETELY HIDDEN from question output)
    internal_visual_guidance = ""
    formation_with_plots = False
    if use_plots and context_data.get("formation_plots"):
        available_plots = context_data["formation_plots"]
        formation_with_plots = formation_name in available_plots and available_plots[formation_name]
        if formation_with_plots:
            # Use ANALYSIS_CONFIGS to get analysis-specific guidance
            analysis_focus = analysis_config.get("analysis_focus", "petrophysical")
            key_concepts = analysis_config.get("key_concepts", "log data characteristics")
            technical_areas = analysis_config.get("technical_areas", "log responses and data patterns")
            
            internal_visual_guidance = f"""
**INTERNAL VISUAL ENHANCEMENT GUIDANCE (FOR YOUR UNDERSTANDING ONLY - NEVER MENTION IN QUESTION):**
- You have access to well log plots for formation: {formation_name} showing lithological variations
- Use visual patterns to generate more sophisticated and insightful questions about **{analysis_focus}** analysis considering lithological heterogeneity
- Focus on asking about specific log relationships, patterns, and characteristics across different lithological intervals
- Frame questions that would benefit from detailed log analysis of formation-wide properties without explicitly mentioning visual observation
- Your questions should be more precise and technically sophisticated due to your visual understanding of lithological variations
- Frame questions about {key_concepts} and {technical_areas} that can be analyzed from well log data across the formation

**CRITICAL: Never use words like 'visual', 'apparent', 'observed', 'visible', 'plots', 'charts', 'images' or any reference to seeing/viewing data. Ask about {analysis_focus} log data analysis instead.**
"""
    
    # Get analysis-specific configuration
    analysis_focus = analysis_config.get("analysis_focus", "petrophysical")
    key_concepts = analysis_config.get("key_concepts", "log data characteristics")
    technical_areas = analysis_config.get("technical_areas", "log responses and data patterns")
    
    # Convert lithology group data to JSON string for enhanced context
    if use_lithology:
        lithology_context_json = json.dumps(lithology_group_data, indent=2, default=str) if lithology_group_data else "No lithological interval data available"
        lithology_context_json_str = f"""**LITHOLOGICAL INTERVAL CONTEXT (Additional context about lithological variations within the formation - FOR YOUR UNDERSTANDING ONLY):**
            ```json
            {lithology_context_json}
            ```
        """
    else:
        lithology_context_json_str = ""
    
    # Convert context_data to JSON string for the prompt
    context_data_json = json.dumps(context_data)
    
    # Build system message
    system_message = f"You are an expert petrophysicist generating standard analytical questions focused on {analysis_focus} for individual geological formations. Generate questions that follow the provided example style closely without revealing any internal context, analysis results, or data characteristics. Ask generic analytical questions that any petrophysicist would pose for single-formation {analysis_focus} analysis considering lithological variations. Never hint at having analyzed the data or knowing specific formation characteristics."
    

    #**TARGET DIFFICULTY LEVEL (VERY IMPORTANT):**
    # Generate the question at {difficulty_label_for_prompt} difficulty.

    # - {difficulty_text}
    # Build user prompt
    user_prompt = f"""You are an expert petrophysicist. Generate ONLY ONE analytical question primarily focused on **{analysis_focus} analysis for the specific formation** **FORMATION: {formation_name}**.
{internal_visual_guidance}

**INTERNAL CONTEXT FOR YOUR QUESTION FORMULATION (For YOUR understanding ONLY. DO NOT reveal or hint at these specifics in the question you generate):**
* Question Category: {display_category_for_qgen}
* Well & Formation: {well_name}, {formation_name}
* (Your Internal Knowledge Only) Minimum Data for this Category: [{min_reqs_list_str}]
* (Your Internal Knowledge Only) Ideal Data for this Category: [{ideal_reqs_list_str}]
* (Your Internal Knowledge Only) Additional External Info: [{additional_info_str}]

**COMPREHENSIVE FORMATION CONTEXT DATA (Use this rich context to understand the formation, but DO NOT reveal this context in your question):**
```json
{context_data_json}
```

{lithology_context_json_str}

**QUESTION GENERATION GUIDELINES (Strictly Adhere):**
KEEP THE QUESTION complexity SIMILAR TO EXAMPLES GIVEN
1. **Single-Formation Focus**: The question MUST focus on analyzing the specific formation: **{formation_name}**.
2. **Strictly Stick to Example Style**: Use this as your PRIMARY guidance and stay close to this format: "{example_q_style}"
3. **Formation-Specific Analysis**
4. **Consider Lithological Variations**: You may frame questions that implicitly consider how formation properties might vary with lithology, but do NOT explicitly mention lithology group names or specific lithological details.
5. **NO DATA AVAILABILITY HINTS**: Never reveal what data is available, missing, or any specifics from the context data.
6. **NO CONTEXT REVELATION**: Do not hint at formation depths, thicknesses, statistical values, or any internal analysis results.
7. **Expert Tone**: Frame as a standard analytical task for a peer petrophysicist focusing on single-formation {analysis_focus} evaluation.
8. **CRITICAL - NO VISUAL REFERENCES**: Never mention "visual", "apparent", "observed", "visible", "plots", "charts", "images", or any reference to seeing data.
9. **Generic Technical Questions**: Ask about general {technical_areas} without referencing specific values or patterns from the context.
10. **Standard Formation Analysis**: Focus on typical single-formation analytical questions that any petrophysicist would ask.
11. **NO SELF-ANALYSIS**: Do not ask questions that imply you have already analyzed the data or know specific characteristics.
12. **NO LOG MENTION FROM CONTEXT DATA**: Do not ask questions that mention any particular log from the context data.
13. **NO LITHOLOGY GROUP REFERENCES**: Do not mention specific lithology groups, group names, or explicit lithological classifications.
14. **Questions should not start with shoulds , can etc** The questions should strictly follow the sentence phrasing given in example style"
15. **NO input from the user**: There will no custom input from the user like custom threshold, defined threshold etc , so curate questions accordingly.
16. **DO NOT USE VARIABLE NAMES FROM THE CONTEXT**: Avoid using variable names from the context prompt like SW_ARCHIE,CROSSOVER_FLAG etc. Use general petrophysical terms instead of using varible names from statistics. 

**EXAMPLES OF APPROPRIATE vs INAPPROPRIATE PHRASING:**
✓ GOOD: "Analyze the {analysis_focus} characteristics of {formation_name}"
✗ BAD: "Given the statistical patterns observed, analyze..." or "Based on the analysis results..."

✓ GOOD: "Evaluate the {technical_areas} in {formation_name}"
✗ BAD: "Considering the formation thickness and depth, evaluate..."

✓ GOOD: "Assess {key_concepts} in the {formation_name} formation"
✗ BAD: "Given the available log suite, assess..."

✓ GOOD: "Characterize the reservoir quality of {formation_name}"
✗ BAD: "Analyze the sandstone and limestone intervals in {formation_name}"

✓ GOOD: "Analyze saturation for invasion analysis in {formation_name}"
✗ BAD: "Analyze SW_ARCHIE for invasion analysis in {formation_name}"

**CRITICAL RESTRICTIONS:**
- Do NOT reference specific depths, thicknesses, or statistical values
- Do NOT hint at data availability or quality issues
- DO NOT mention any particular log from the data 
- Do NOT reveal formation-specific characteristics you learned from context
- Do NOT ask questions that imply prior analysis or knowledge of results
- Do NOT explicitly mention lithology types, lithology groups, or lithological classifications
- STICK CLOSELY to the provided example question style
- Keep questions generic and standard for single-formation analytical analysis

Output ONLY the generated question, prefixed with "Q: ".

Q: """

    return system_message, user_prompt, formation_with_plots


def extract_formation_and_well_from_context(context_data: Dict[str, Any]) -> Tuple[str, str]:
    """Extract the formation name and well name from context data, removing zone suffix."""
    formation_name = context_data["formation_name"].split("_")[0]
    well_name = context_data["well_name"] 
    return formation_name, well_name
