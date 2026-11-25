#!/usr/bin/env python3
"""INFERENCE-ALIGNED multi-well stage-2 synthesis prompt.

Uses ONLY what is available at real inference time:
  (1) the question
  (2) log definitions (log_metadata_definitions -> a LOG UNITS REFERENCE block, depth unit basin-aware)
  (3) the individual stage-1 well analyses

Drops everything the benchmark-creation builder pulls from category config that we do NOT have at
inference: analysis_focus/key_concepts/technical_areas, the MIN/IDEAL/ADDITIONAL_DATA_REQUIREMENTS
blocks, and the difficulty tag. Also produces ANSWER ONLY (no separate REASONING section).

Depth units: geolink = m, costa/danish = ft.
"""

_DEPTH_UNIT_NAME = {"m": "meters (m)", "ft": "feet (ft)"}

# Markers a finetuned model (trained on the old benchmark-creation format) may still emit even though the
# answer-only prompt does not ask for them. The robust parse below cuts the answer at the first of these.
_TRAILING_MARKERS = (
    "REASONING:",
    "MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:",
    "IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:",
    "ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:",
)


def parse_synth_answer(content):
    """Robust answer-only parse for the aligned synthesis output. Works for BOTH:
      - general models (Gemini) that return pure markdown with no markers  -> whole content
      - finetuned models (gs800/k2v2) that still emit the trained A:/REASONING:/... sections
    Strips a leading 'A:' marker and truncates at the first trailing benchmark-creation marker.
    Returns the answer string, or None if nothing usable.
    """
    if not content or not content.strip():
        return None
    t = content.strip()
    # strip <think>...</think> reasoning-model wrappers if present (k2v2/qwen reasoning)
    for end in ("</think>", "</think_fast>"):
        if end in t:
            t = t.split(end)[-1].strip()
    if t.startswith("A:"):
        t = t[2:].strip()
    cut = len(t)
    for m in _TRAILING_MARKERS:
        j = t.find(m)
        if j != -1:
            cut = min(cut, j)
    t = t[:cut].strip()
    return t if len(t) > 50 else None


def _log_units_reference(log_metadata_definitions, depth_unit="m"):
    s = "LOG MEASUREMENT UNITS REFERENCE (Use these standard units when reporting values):\n"
    for log_name, meta in (log_metadata_definitions or {}).items():
        unit = meta.get("unit", "") if isinstance(meta, dict) else ""
        descr = meta.get("descr", "") if isinstance(meta, dict) else ""
        # make depth-derived units basin-aware
        if log_name == "DEPT" or unit == "m":
            unit = depth_unit
        elif unit.endswith("/m"):
            unit = unit[:-2] + "/" + depth_unit
        elif unit == "mD.m":
            unit = "mD." + depth_unit
        s += f"- {log_name}: {unit if unit else 'dimensionless'} ({descr})\n"
    return s


def build_multiwell_synthesis_inference(question, well_analyses, log_metadata_definitions,
                                        well_names=None, depth_unit="m"):
    """Return (system_message, user_prompt).
    well_analyses: list[str] of the stage-1 individual well analyses (input #3).
    well_names:    optional list[str] used only for section headers.
    depth_unit:    'm' (geolink) or 'ft' (costa/danish).
    """
    dname = _DEPTH_UNIT_NAME.get(depth_unit, depth_unit)
    log_units_reference = _log_units_reference(log_metadata_definitions, depth_unit)

    # (3) individual stage-1 analyses -> contextual section
    data_available_section_str = ""
    for i, wa in enumerate(well_analyses):
        label = f"WELL {well_names[i]}" if (well_names and i < len(well_names)) else f"WELL (ANALYSIS {i+1})"
        data_available_section_str += f"WELL ANALYSIS FOR {label}\n{wa}\n\n"

    system_message = (
        "You are an expert petrophysicist generating a final, data-driven, multi-well comparative answer "
        "about the wells and formation covered by the provided analyses, and their reservoir implications. "
        "You are given individual well analyses written by another expert. Treat these well analyses as your "
        "primary technical source. Your task is to SYNTHESIZE them into a single, coherent multi-well answer "
        "that directly addresses the user’s question, focusing on similarities, differences, trends, and "
        "reservoir implications across wells and their internal zones/lithological intervals. For statistical "
        "lookup questions, directly report and compare values from the provided statistics for each well. For "
        "hydrocarbon questions, focus on multi-well hydrocarbon-derived indicators and their patterns.\n\n"
        "CRITICAL: Never mention visual data, plots, charts, or visual analysis in your final answer - this is "
        "for evaluation dataset creation. Always use proper measurement units as specified in the log metadata "
        "definitions. Format all answers as proper markdown with structured headings, tables for statistical "
        "data, and clear formatting that can be rendered correctly."
    )

    user_prompt = f"""You are an expert petrophysicist.

You have been given:
1. A **multi-well question** to answer.
2. A set of **individual well analyses** (one per well) that describe the petrophysical behavior, zone-level characteristics, lithological interval variations, data quality, and reservoir implications for each well.

Your task is to **synthesize these individual well analyses** into a single, coherent **multi-well answer**.

**QUESTION TO ANSWER:**
Q: {question}

**DEPTH UNITS:** All depths for these wells are measured in **{dname}**. Report every depth and depth interval in {dname}, using the numeric values exactly as given in the analyses (do not convert between units).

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
    | Well | Zone | Parameter | Value | Unit |
    |------|------|-----------|-------|------|
    | Well A | Zone 1 | Porosity | 0.15 | fraction |
    | Well B | Zone 2 | Resistivity | 25.4 | ohm-m |
    ```
- **Use markdown headers to organize content:**
  - ## Multi-Well Overview
  - ## Comparative Well Analysis
  - ## Zone and Lithological Variations Across Wells
  - ## Conclusions
- **Ensure proper markdown rendering** - avoid escaped characters in tables, use actual line breaks, and follow standard markdown syntax
- **All numerical data should be presented in tables when multiple values are discussed**

**ANSWER GUIDELINES for the Multi-Well Analysis:**
- **Try to be very concise and direct**
- Provide a **comprehensive and analytical answer** that analyzes the relevant characteristics across the wells, highlighting similarities, differences, and patterns between wells and their internal zones/lithological intervals.
- **Primary Focus on Multi-Well Comparative Analysis**: Your answer must center on comparative analysis across the wells, including well-to-well log values, distributions, relationships between different indicators, and how these aspects differ or align between wells and their internal subdivisions.
- **Use Available Multi-Well Insights**: Draw from the provided individual well analyses to understand comparative well characteristics, key findings, and well-to-well variations. Reference specific insights about multi-well behavior and trends.
- **Mandatory Well and Internal Referencing**: Always reference specific wells and their internal characteristics when discussing multi-well characteristics (e.g., "Well A's upper zone sandstone interval compared to Well B's limestone section shows..."). Never make general statements without well-specific context.
- **Multi-Well Patterns and Contrasts**: State conclusions or descriptions that compare, contrast, or identify patterns across the wells, citing both statistical data and observed insights about how properties vary between wells and their internal subdivisions.
- **Use Proper Units**: Always include the correct measurement units when reporting log values, statistics, or measurements. Reference the log units provided above to ensure accuracy.
- **Acknowledge Missing Information**: If key log parameters required for complete multi-well analysis are missing or insufficient for certain wells or their internal intervals, explicitly acknowledge these limitations and explain how they impact the comparative analysis reliability. **CRITICAL: Always explain the importance of the missing information for providing a more complete and accurate multi-well analysis.** When additional external information would significantly improve the analysis, clearly state what information is needed, why it's important, and how it would enhance the comparative well evaluation.
- **Answer Formatting**: **Structure your answer with proper markdown formatting including structured headings, markdown tables for all numerical data (with units in column headers), clear conclusions sections, and follow the pattern of [general statement + multi-well insights + factual details in tables + summary/conclusion] for each major point.**
- **Statistical Data Presentation**: **When presenting statistical values, ALWAYS format as markdown tables with proper column headers including units. Use actual newlines for table syntax - do not escape newline characters.**
- **Be Factual for Multi-Well Analysis**: Base statements ONLY on the provided individual well analyses and their statistical summaries. Only make claims that can be supported by the provided analyses for specific wells and their internal subdivisions. Do not introduce claims, numbers, or conclusions not supported by the provided well analyses. **Support your conclusions with the documented multi-well findings.**
- **Data Quality Assessment**: Comment on data quality, coverage, and completeness for different wells and their internal intervals and how this affects the confidence level of your multi-well analysis.
- **USING DERIVED LOGS**: If the answer can be framed using derived logs, then don't use raw logs since derived logs are computed using raw logs themselves.

WELL ANALYSES (Contextual multi-well data, summaries, and stats provided for *your multi-well answer generation*):
{data_available_section_str}

**CRITICAL: Format your entire answer as proper markdown with structured headings, tables for numerical data, and clear organization that can be rendered correctly via IPython.display.Markdown() or similar markdown renderers.**

Provide ONLY the final comparative multi-well answer (no separate reasoning, preamble, or explanation of your process). Requirements for the answer:
- Comprehensive, analytical comparative answer across the wells, formatted as proper markdown with structured headings (##, ###) and markdown tables for all statistical data (with units in headers).
- Reference specific wells and their internal characteristics throughout as natural expert observations.
- For statistical data, use markdown tables with proper syntax and actual newlines - do not escape newline characters.
- Acknowledge any missing log parameters, data limitations, or external information needs that affect confidence, and explain their importance for a more complete and accurate analysis.
- NO mention of visual data, plots, charts, analysis files, data generation processes, computational workflows, or analytical software.

**Generate the final multi-well answer now in proper markdown format.**
"""
    return system_message, user_prompt


def build_crossform_synthesis_inference(question, formation_analyses, log_metadata_definitions,
                                        formation_names=None, depth_unit="m"):
    """Cross-formation twin of build_multiwell_synthesis_inference. Only 3 inputs: question, log
    definitions (basin depth unit), and the stage-1 individual FORMATION analyses. Answer only."""
    dname = _DEPTH_UNIT_NAME.get(depth_unit, depth_unit)
    log_units_reference = _log_units_reference(log_metadata_definitions, depth_unit)

    data_available_section_str = ""
    for i, fa in enumerate(formation_analyses):
        label = f"FORMATION {formation_names[i]}" if (formation_names and i < len(formation_names)) else f"FORMATION (ANALYSIS {i+1})"
        data_available_section_str += f"FORMATION ANALYSIS FOR {label}\n{fa}\n\n"

    system_message = (
        "You are an expert petrophysicist generating a final, data-driven, cross-formation comparative "
        "answer about the geological formations covered by the provided analyses, and their reservoir "
        "implications. You are given individual formation analyses written by another expert. Treat these "
        "formation analyses as your primary technical source. Your task is to SYNTHESIZE them into a single, "
        "coherent cross-formation answer that directly addresses the user’s question, focusing on similarities, "
        "differences, trends, and reservoir implications across formations. For statistical lookup questions, "
        "directly report and compare values from the provided statistics for each formation. For hydrocarbon "
        "questions, focus on cross-formation hydrocarbon-derived indicators and their patterns.\n\n"
        "CRITICAL: Never mention visual data, plots, charts, or visual analysis in your final answer - this is "
        "for evaluation dataset creation. Always use proper measurement units as specified in the log metadata "
        "definitions. Format all answers as proper markdown with structured headings, tables for statistical "
        "data, and clear formatting that can be rendered correctly."
    )

    user_prompt = f"""You are an expert petrophysicist.

You have been given:
1. A **cross-formation question** to answer.
2. A set of **individual formation analyses** (one per formation) that describe the petrophysical behavior, data quality, and reservoir implications for each formation.

Your task is to **synthesize these formation analyses** into a single, coherent **cross-formation answer**.

**QUESTION TO ANSWER:**
Q: {question}

**DEPTH UNITS:** All depths for these formations are measured in **{dname}**. Report every depth and depth interval in {dname}, using the numeric values exactly as given in the analyses (do not convert between units).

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

**ANSWER GUIDELINES for the Cross-Formation Analysis:**
- **Try to be very concise and direct**
- Provide a **concise and comparative answer** that analyzes the relevant characteristics across the formations, highlighting similarities, differences, and patterns.
- **Primary Focus on Cross-Formation Comparative Analysis**: Your answer must center on comparative analysis across the formations, including cross-formation log values, distributions, relationships between different indicators, and how these aspects differ or align between formations.
- **Use Available Cross-Formation Insights**: Draw from the provided individual formation analyses to understand comparative formation characteristics, key findings, and formation-to-formation variations.
- **Mandatory Formation Referencing**: Always reference specific formations when discussing characteristics (e.g., "Formation A shows enhanced porosity compared to Formation B"). Never make general statements without formation-specific context.
- **Cross-Formation Patterns and Contrasts**: State conclusions or descriptions that compare, contrast, or identify patterns across formations, citing both statistical data and observed insights about how properties vary between formations.
- **Use Proper Units**: Always include the correct measurement units when reporting log values, statistics, or measurements. Reference the log units provided above to ensure accuracy.
- **Acknowledge Missing Information**: If key log parameters required for complete cross-formation analysis are missing or insufficient for certain formations, explicitly acknowledge these limitations and explain how they impact the comparative analysis reliability. **CRITICAL: Always explain the importance of the missing information for a more complete and accurate cross-formation analysis.** When additional external information would significantly improve the analysis, clearly state what is needed, why it's important, and how it would enhance the comparative evaluation.
- **Answer Formatting**: **Structure your answer with proper markdown formatting including structured headings, markdown tables for all numerical data (with units in column headers), clear conclusions sections, and follow the pattern of [general statement + cross-formation insights + factual details in tables + summary/conclusion] for each major point.**
- **Statistical Data Presentation**: **When presenting statistical values, ALWAYS format as markdown tables with proper column headers including units. Use actual newlines for table syntax - do not escape newline characters.**
- **Be Factual for Cross-Formation Analysis**: Base statements ONLY on the provided individual formation analyses and their statistical summaries. Only make claims that can be supported by the provided analyses for specific formations. Do not introduce claims, numbers, or conclusions not supported by the provided formation analyses. **Support your conclusions with the documented cross-formation findings.**
- **Data Quality Assessment**: Comment on data quality, coverage, and completeness for different formations and how this affects the confidence level of your cross-formation analysis.
- **USING DERIVED LOGS**: If the answer can be framed using derived logs, then don't use raw logs since derived logs are computed using raw logs themselves.

FORMATION ANALYSES (Contextual cross-formation data, summaries, and stats provided for *your cross-formation answer generation*):
{data_available_section_str}

**CRITICAL: Format your entire answer as proper markdown with structured headings, tables for numerical data, and clear organization that can be rendered correctly via IPython.display.Markdown() or similar markdown renderers.**

Provide ONLY the final comparative cross-formation answer (no separate reasoning, preamble, or explanation of your process). Requirements for the answer:
- Comprehensive, comparative answer across the formations, formatted as proper markdown with structured headings (##, ###) and markdown tables for all statistical data (with units in headers).
- Reference specific formations throughout as natural expert observations.
- For statistical data, use markdown tables with proper syntax and actual newlines - do not escape newline characters.
- Acknowledge any missing log parameters, data limitations, or external information needs that affect confidence, and explain their importance for a more complete and accurate analysis.
- NO mention of visual data, plots, charts, analysis files, data generation processes, computational workflows, or analytical software.

**Generate the final cross-formation answer now in proper markdown format.**
"""
    return system_message, user_prompt
