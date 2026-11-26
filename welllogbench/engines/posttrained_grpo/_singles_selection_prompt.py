"""2026-10-08 K2HDIAG selection fix: the SINGLES feature-selection prompt (verbatim copy of
_build_single_formation_feature_selection_prompt_lithology_basis from the K2H singles driver, with the singles log definitions),
used for multi/cross selection when MC_SELPROMPT=singles. Only the token-count print is stubbed."""
from typing import List, Tuple
from _singles_log_definitions import log_metadata_definitions


def _count_chat_tokens(messages):
    return sum(len(m['content'].split()) for m in messages)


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
    
    print(
        "************************************ Feature Selection Chat Prompt Total tokens******************** :"
        f"{_count_chat_tokens([{'role': 'system', 'content': system_message}, {'role': 'user', 'content': user_prompt}])}"
    )

    return system_message, user_prompt
