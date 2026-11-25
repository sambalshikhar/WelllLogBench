from typing import Dict, List, Any, Union, Tuple
import os
import json
import time
import random
import traceback
import numpy as np
from typing import Dict, List, Any, Union, Tuple
from .utils import  _build_lithology_interval_data_section,extract_formation_and_well_from_context,load_lithology_group_data
from .log_definitions import *

def _build_single_formation_question_generation_prompt_zone_basis(well_name: str, formation_name: str, question_categories: Dict[str, Any],
                                                     main_category: str, sub_category: str,
                                                     context_data: Dict[str, Any], analysis_config, use_plots) -> Tuple[str, str, bool]:
    """Build the prompt for single-formation question generation with lithological context from zone data."""
    
    # Extract formation name and well name from context data
    extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
    if extracted_formation_name:
        formation_name = extracted_formation_name
    
    if not well_name:
        raise ValueError("Could not extract well_name from context_data. Please check the context data structure.")
    
    category_info = question_categories.get(main_category, {})
    subcategory_info = category_info.get("subcategories", {}).get(sub_category, {})
    
    if not subcategory_info:
        raise ValueError(f"No subcategory info found for {main_category}/{sub_category}")
    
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
- You have access to well log plots for formation: {formation_name} showing zone and lithological characteristics
- Use visual patterns to generate more sophisticated and insightful questions about **{analysis_focus}** analysis considering lithological heterogeneity within zones
- Focus on asking about specific log relationships, patterns, and characteristics that can be analyzed from standard well log data
- Frame questions that would benefit from detailed log analysis without explicitly mentioning visual observation
- Your questions should be more precise and technically sophisticated due to your visual understanding of zone-lithology variations
- Frame questions about {key_concepts} and {technical_areas} that can be analyzed from well log data

**CRITICAL: Never use words like 'visual', 'apparent', 'observed', 'visible', 'plots', 'charts', 'images' or any reference to seeing/viewing data. Ask about {analysis_focus} log data analysis instead.**
"""
    
    # Get analysis-specific configuration
    analysis_focus = analysis_config.get("analysis_focus", "petrophysical")
    key_concepts = analysis_config.get("key_concepts", "log data characteristics")
    technical_areas = analysis_config.get("technical_areas", "log responses and data patterns")
    
    # Build lithology data context from the context_data
    lithology_group_data = load_lithology_group_data(formation_name, main_category, well_name)
    # Build lithology interval data section from context
    lithology_interval_data_lines = _build_lithology_interval_data_section(
        lithology_group_data,
        formation_name,
        depth_unit=context_data.get("depth_unit", "m"),
    )
    lithology_interval_data_section_str = "\n".join(lithology_interval_data_lines)
    
    
    # Convert context_data to JSON string for the prompt
    context_data_json = json.dumps(lithology_interval_data_section_str)
    
    # Build system message
    system_message = f"You are an expert petrophysicist generating standard analytical questions focused on {analysis_focus} for individual geological formations. Generate questions that follow the provided example style closely without revealing any internal context, analysis results, or data characteristics. Ask generic analytical questions that any petrophysicist would pose for single-formation {analysis_focus} analysis considering zone and lithological characteristics. Never hint at having analyzed the data or knowing specific formation characteristics. The question should be formation-focused, understanding that detailed zone-level analysis with lithological context will be provided in the answer."
    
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

**QUESTION GENERATION GUIDELINES (Strictly Adhere):**
1. **Single-Formation Focus**: The question MUST focus on analyzing the specific formation: **{formation_name}**.
2. **Stick to Example Style**: Use this as your PRIMARY guidance and stay close to this format: "{example_q_style}"
3. **Formation-Specific Analysis**: Ask to "Analyze", "Evaluate", "Assess", "Characterize", "Determine", "Investigate" the {analysis_focus} characteristics or {analysis_focus}-based indicators **of the {formation_name} formation**.
4. **Formation-Level Questions Only**: Ask about the formation as a whole. Do NOT mention zones, zone variations, lithology groups, or zone-specific analysis in the question.
5. **NO DATA AVAILABILITY HINTS**: Never reveal what data is available, missing, or any specifics from the context data or lithology data.
6. **NO CONTEXT REVELATION**: Do not hint at formation depths, thicknesses, statistical values, or any internal analysis results.
7. **Expert Tone**: Frame as a standard analytical task for a peer petrophysicist focusing on single-formation {analysis_focus} evaluation.
8. **CRITICAL - NO VISUAL REFERENCES**: Never mention "visual", "apparent", "observed", "visible", "plots", "charts", "images", or any reference to seeing data.
9. **Generic Technical Questions**: Ask about general {technical_areas} without referencing specific values or patterns from the context.
10. **Standard Formation Analysis**: Focus on typical single-formation analytical questions that any petrophysicist would ask.
11. **NO SELF-ANALYSIS**: Do not ask questions that imply you have already analyzed the data or know specific characteristics.
12. **NO LOG MENTION FROM CONTEXT DATA**: Do not ask questions that mention any particular log from the context data.
13. **NO ZONE OR LITHOLOGY TERMINOLOGY**: Do not use words like "zones", "zone-level", "across zones", "zone variations", "zone-specific", "lithology groups", "lithological intervals" in the question.

Output ONLY the generated question, prefixed with "Q: ".

Q: """
    
    return system_message, user_prompt, formation_with_plots


def _build_single_formation_answer_generation_prompt_zone_basis(question: str, formation_name: str, 
                                                   question_categories: Dict[str, Any],
                                                   main_category: str, sub_category: str,
                                                   context_data: Dict[str, Any], difficulty: str,
                                                   revision_instructions: str = None,
                                                   use_plots: bool = False,
                                                   analysis_configs: Dict[str, Any] = None) -> Tuple[str, str, bool]:
    """Build the prompt for single-formation answer generation with zone-level analysis and lithological context from context data."""
    
    # Extract formation name and well name from context data
    extracted_formation_name, well_name = extract_formation_and_well_from_context(context_data)
    if extracted_formation_name:
        formation_name = extracted_formation_name
    
    if not well_name:
        raise ValueError("Could not extract well_name from context_data. Please check the context data structure.")
    
    print(f"Formation: {extracted_formation_name}, Well: {well_name}")
    
    # Load all lithology group data for this formation's zones
    lithology_group_data = load_lithology_group_data(formation_name, main_category, well_name)
    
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
- You have access to well log plots for formation: {formation_name} showing zone and lithological characteristics
- Use these visual patterns to enhance your understanding of {analysis_focus} log behaviors, trends, and characteristics across zones with varying lithology
- Leverage visual observations to make more accurate statements about {analysis_focus} patterns, zone variations, and lithological characteristics
- The plots help you identify subtle trends, anomalies, and relationships that support better formation, zone, and lithology analysis
- Your final answer should reflect this enhanced understanding but NEVER mention the existence of plots or visual data
- Focus on making analytical statements that are more precise and insightful due to your visual understanding of zone-lithology interactions
- Use the visual context to better interpret statistical data and identify meaningful {analysis_focus} patterns

**CRITICAL: Your final answer must appear to be based solely on statistical data and well log information - no references to visual plots, images, charts, or visual analysis should appear in your response.**
"""

    # Build comprehensive zone-based lithology interval data section
    lithology_interval_data_lines = _build_lithology_interval_data_section(
        lithology_group_data,
        formation_name,
        depth_unit=context_data.get("depth_unit", "m"),
    )
    lithology_interval_data_section_str = "\n".join(lithology_interval_data_lines)
    

    # Revision guidance section
    revision_guidance_section = ""
    if revision_instructions and revision_instructions.strip():
        revision_guidance_section = f"""
**REVISION GUIDANCE (CRITICAL - Incorporate these specific changes into your new answer below for Zone-Level Formation Analysis {formation_name}):**
{revision_instructions}
Ensure your revised answer directly addresses these points while maintaining all other quality standards and the original question's focus on zone-level analysis of formation {formation_name} considering lithological variations within zones. Re-evaluate your previous reasoning in light of these revisions.
"""

    # Create log units reference string for the prompt
    log_units_reference = "LOG MEASUREMENT UNITS REFERENCE (Use these standard units when reporting values):\n"
    for log_name, metadata in log_metadata_definitions.items():
        unit = metadata.get('unit', '')
        descr = metadata.get('descr', '')
        if unit:
            log_units_reference += f"- {log_name}: {unit} ({descr})\n"
        else:
            log_units_reference += f"- {log_name}: dimensionless ({descr})\n"

    # Build system message
    system_message = f"You are an expert petrophysicist providing detailed, data-driven analytical answers about {analysis_focus}, {key_concepts}, {technical_areas} and their reservoir implications for geological formation: {formation_name} and its constituent zones, considering lithological characteristics within zones. Focus on comprehensive zone-level analysis within this formation, highlighting how lithology affects zone characteristics. For statistical lookup questions, directly report values from provided statistics for each relevant zone and lithological interval. For HC questions, focus on {analysis_focus}-derived indicators and their patterns across zones and lithological variations. Ensure all requested markers are present in your output, in the exact order specified. CRITICAL: Never mention visual data, plots, charts, or visual analysis in your final answer - this is for evaluation dataset creation. Always use proper measurement units as specified in the log metadata definitions. Format all answers as proper markdown with structured headings, tables for statistical data, and clear formatting that can be rendered correctly."

    # Enhanced answer prompt with zone analysis focus and lithological context
    user_prompt = f"""You are an expert petrophysicist.
{revision_guidance_section}
{internal_plot_guidance}

Answer the question about **zone-level analysis for formation {formation_name}** with a **strong focus on {analysis_focus} characteristics, {key_concepts}, {technical_areas}, and their implications for reservoir quality within zones, considering lithological variations within each zone.**
For questions asking for specific statistical values, provide values for zones and lithological intervals within **formation {formation_name}**.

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
    | Zone | Depth Interval (ft) | Parameter | Value | Unit |
    |------|---------------------|-----------|-------|------|
    | Upper Zone | 8,245-8,390 | Porosity | 0.15 | fraction |
    | Lower Zone | 8,390-8,620 | Resistivity | 25.4 | ohm-m |
    ```
- **Use markdown headers to organize content:**
  - ## Formation Overview
  - ## Zone Analysis
  - ## Lithological Variations within Zones
  - ## Conclusions
- **Ensure proper markdown rendering** - avoid escaped characters in tables, use actual line breaks, and follow standard markdown syntax
- **All numerical data should be presented in tables when multiple values are discussed**

**ANSWER GUIDELINES ({difficulty.upper()}) for Zone-Level Formation Analysis {formation_name}:**
- Provide a **comprehensive and analytical answer** that analyzes {analysis_focus}/{key_concepts} characteristics for **zones within formation {formation_name}**, considering how lithology varies within each zone.
- **Primary Focus on Zone-Level Analysis with Lithological Context**: Your answer must center on {analysis_focus} analysis of zones within formation {formation_name}, including zone-specific log values, distributions, relationships between different indicators, and how these aspects are influenced by lithological characteristics within each zone.
- **Use Available Zone Insights**: Draw from the comprehensive zone evaluation to understand overall zone characteristics, key findings from different analytical approaches, and lithology-based variations within zones. Reference specific insights about zone behavior and trends.
- **Mandatory Zone and Lithology Interval Referencing**: Always reference specific zones and lithological intervals when discussing formation characteristics (e.g., "in the upper zone sandstone interval from 8,245-8,390 ft", "the lower zone's limestone section from 8,450-8,620 ft shows characteristics indicating..."). Never make general statements without zone and lithology context.
- **Zone-Wide Patterns and Lithological Variations**: State conclusions or descriptions about {analysis_focus}/{key_concepts} that characterize zones within formation {formation_name}, citing both statistical data and observed insights about how properties vary within zones due to lithological changes.
- **Use Proper Units**: Always include the correct measurement units when reporting log values, statistics, or measurements. Reference the log units provided above to ensure accuracy.
- **Integrate Zone Formation Insights**: Incorporate key findings, trends, and interpretations about zone behavior, data quality, analytical approaches, and significant observations across different lithological intervals within zones.
- **Acknowledge Missing Information**: If key log parameters required for complete zone analysis are missing or insufficient for certain lithological intervals within zones, explicitly acknowledge these limitations and explain how they impact the analysis reliability (e.g., "porosity analysis limited due to missing neutron log data in the upper zone's 8,300-8,400 ft sandstone interval", "resistivity interpretation constrained by lack of shallow resistivity measurements in the lower zone's limestone section"). **CRITICAL: Always explain the importance of the missing information for providing a more complete and accurate zone analysis.** When additional external information would significantly improve the zone analysis, clearly state what information is needed, why it's important, and how it would enhance the zone evaluation for specific lithological intervals (e.g., "Formation pressure data would enable more accurate saturation calculations within zones", "Core calibration data would improve porosity model accuracy for zone heterogeneous intervals"). **Reference what data limitations were identified and how they affect different analytical approaches within zones.**
- **Answer Formatting**: **Structure your answer with proper markdown formatting including structured headings, markdown tables for all numerical data (with units in column headers), clear conclusions sections, and follow the pattern of [general statement + zone formation insights + factual details in tables + summary/conclusion] for each major point.**
- **Statistical Data Presentation**: **When presenting statistical values, ALWAYS format as markdown tables with proper column headers including units. Use actual newlines for table syntax - do not escape newline characters. Include zones, depth intervals, parameter names, values, and units in clearly organized table format.**
- **Be Factual for Zone-Lithology Analysis**: Base statements on the provided zone and lithological data from the context. Only make claims that can be supported by available data for specific zones and lithological intervals. **Support your conclusions with documented zone analytical findings.**
- **Data Quality Assessment**: Comment on data quality, coverage, and completeness for different lithological intervals within zones and how this affects the confidence level of your zone analysis. **Reference data quality indicators, analytical reliability, and confidence levels for different lithological intervals within zones.**
- If {additional_info_str} is relevant for a more complete zone evaluation considering lithological variations, mention it with reference to specific lithological intervals within zones where it would be most beneficial, drawing insights about where additional information would have the greatest impact.
- Address data limitations noted in the available zone and lithological data and how they impact the zone analysis for specific lithological intervals. **Cross-reference these limitations with observed zone findings.**
- **CRITICAL FOR EVALUATION DATASET**: Your answer must appear to be based solely on well log data and statistics from the zone and lithological analysis. DO NOT mention lithology group names, group classifications, visual analysis, analysis files, data generation processes, or computational workflows. Refer to lithological variations by depth intervals and rock types naturally within zone context as expert observations.

**REASONING (SIMPLE & DATA-FOCUSED for Zone Analysis - cite only the provided data sources):**
- **Reference notes from Statistics computations notes and analysis summary** to inform the user about how the calculations were done, what method was used for analysis, what equations were used
- **Reference Zone Formation Insights**: Begin by referencing overall zone characteristics, analytical approaches used, key findings, and significant trends observed across lithological intervals within zones
- **Cite Calculation Methods**: Use available computation details to explain specific calculation methods, equations, and parameters used in the zone evaluation
- **Zone and Lithology Interval Analysis**: Use both zone insights and lithological interval data together to explain how different analytical approaches were applied across various lithological intervals within zones and what patterns were observed
- **Data Sources Integration**: Cite how observed zone findings align with or explain the patterns seen in the lithological interval statistical data within zones
- **Missing Data Context**: Reference what was observed about missing log parameters, data gaps, or analytical limitations for specific lithological intervals within zones and how these affected the overall zone evaluation
- **Zone Formation Insights**: Quote or reference specific observations about zone behavior, data quality assessments, analytical confidence levels, and interpretation reliability across different lithological intervals within zones
- **Calculation Context**: When computation details specify calculation methods, cite these in the context of how they were applied and what results were obtained for the zone analysis
- **Quality and Confidence**: Reference observed data quality, analytical reliability, and confidence levels for different analytical approaches and lithological intervals within zones
- **Always include proper units when citing numerical values from any data source** (e.g., "Mean RHOB of 2.35 g/cm³ observed for upper zone sandstone interval X")
- **Mandatory Zone Citations**: Every reasoning point should reference observations about analytical approaches, findings, or data quality for specific zones and lithological intervals
- **External Information Needs**: Reference what was identified as key missing information or additional data that would improve the zone evaluation for specific lithological intervals

MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
- [{min_reqs_list_str if min_reqs_list_str else 'None'}]
IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
- [{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]
ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
- [{additional_info_str if additional_info_str else 'None'}]

LITHOLOGICAL INTERVAL DATA AVAILABLE (Contextual zone and lithological data, summaries, stats provided for *your zone-level answer generation* for {formation_name}):
{lithology_interval_data_section_str}

**IMPORTANT: Ensure your entire response strictly follows the OUTPUT FORMAT specified below, including all markers.**
**DO NOT FORGET TO ADD ALL THE BELOW MARKERS**
**CRITICAL: Format your entire answer as proper markdown with structured headings, tables for numerical data, and clear organization that can be rendered correctly via IPython.display.Markdown() or similar markdown renderers.**

OUTPUT FORMAT (Strictly Adhere):
A: [Comprehensive, analytical, **{analysis_focus}/{key_concepts}-focused** answer for **zones within formation {formation_name}** formatted as proper markdown with structured headings (##, ###), markdown tables for all statistical data (with units in headers), and clear organization. **CRITICAL: Integrate zone formation insights throughout your answer, referencing specific findings, trends, and analytical results for different lithological intervals within zones as natural expert observations.** MUST reference specific zones and lithological intervals throughout (e.g., "the upper zone sandstone interval from 8,245-8,390 ft shows...", "zone evaluation reveals the lower zone limestone section from 8,450-8,620 ft exhibits..."). **For statistical data, use markdown tables with proper syntax and actual newlines - do not escape newline characters. Include zones, depth intervals, parameter names, values, and units in organized table format.** Follow markdown structure with [## heading + zone formation insights + factual details in tables + ### conclusion] pattern. If a direct statistical lookup, present values in clear markdown tables for relevant zones and lithological intervals WITH PROPER UNITS in column headers, supported by observed zone findings. If HC related, focus on {analysis_focus}-based indicators and their characteristics across lithological variations within zones WITH PROPER UNITS and specific zone/lithology references in markdown tables, incorporating zone formation interpretations. **MANDATORY: Acknowledge any missing log parameters, data limitations, or additional external information needs that affect zone analysis confidence for specific lithological intervals, referencing what was observed about these limitations. Explain the importance of missing information for providing more complete and accurate zone analysis, drawing from insights about data gaps and their impact on zone evaluation.** NO MENTION of lithology group names, group classifications, visual data, plots, charts, analysis files, data generation processes, computational workflows, or analytical software.]

REASONING:
[Bulleted list citing the provided data sources to explain the zone analytical approach. **CRITICAL: Reference zone formation insights about overall zone characteristics, analytical approaches, and key findings across lithological intervals as natural expert observations. Then reference specific calculation details and lithological interval data within zones.** Cite how zones were evaluated, interpretation methods applied, and significant trends observed across different lithological intervals within zones. Cross-reference observed zone findings with statistical data from lithological intervals. For each point, include proper units and mandatory zone and lithology interval references. Acknowledge missing data, insufficient coverage, or quality issues as observed during zone evaluation and how these affected different analytical approaches within zones. Reference what was identified as critical missing information for improving zone evaluation. NO external methodological references and NO mentions of analysis files, data generation processes, computational workflows, or analytical software - only cite what was observed and calculated for the zone analysis.]

MINIMUM_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
[{min_reqs_list_str if min_reqs_list_str else 'None'}]

IDEAL_DATA_REQUIREMENTS_FOR_THIS_QUESTION_CATEGORY:
[{ideal_reqs_list_str if ideal_reqs_list_str else 'None'}]

ADDITIONAL_EXTRA_EXTERNAL_INFORMATION_USEFUL_FOR_THIS_CATEGORY:
[{additional_info_str if additional_info_str else 'None'}]

DIFFICULTY: {difficulty}

**Generate now in proper markdown format with structured headings, markdown tables for numerical data (using actual newlines), and clear organization suitable for rendering via IPython.display.Markdown() or similar markdown renderers.**
"""
    
    return system_message, user_prompt, formation_with_plots
