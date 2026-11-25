"""
Unified Multi-Well QA Auditor

This module provides a single, configurable auditor class that can handle
different analysis types (porosity, permeability, etc.) for multi-well analysis.
"""

import json
import re
import traceback
from typing import Dict, List, Any
from .base_auditor import BaseMultiWellAuditor
from .utils import custom_serializer, _build_data_available_section


class UnifiedMultiWellAuditor(BaseMultiWellAuditor):
    """Unified auditor that can handle multiple analysis types for multi-well analysis through configuration."""
    
    # Analysis-specific configurations - Enhanced with detailed specifications
    ANALYSIS_CONFIGS = {
        "porosity": {
            "analysis_focus": "porosity quantification and pore system characterization",
            "data_types": "total porosity, effective porosity, shale-corrected porosity, and pore type distribution data",
            "key_concepts": "mineral volumetric approach for carbonate complexity, pore system classification (interparticle, moldic, vuggy, fracture, microporosity), porosity-based reservoir quality assessment, and matrix property variations with depth",
            "technical_areas": "neutron-density relationships with variable matrix parameters, sonic porosity calculations, porosity log integration for pore type identification, gas effect corrections, log-core porosity calibration, and porosity-based hydrocarbon indicators including neutron-density crossover analysis",
            "example_comparisons": "comprehensive porosity analysis comparing total and effective porosity distribution, pore type classification using mineral volumetric approach, vertical porosity trends with rock type context, log-core porosity accuracy assessment with matrix calibration, and porosity-based hydrocarbon indication evaluation across wells"
        },
        "permeability": {
            "analysis_focus": "permeability estimation and flow unit characterization",
            "data_types": "log-derived permeability, hydraulic flow units, invasion profile data, and permeability distribution statistics",
            "key_concepts": "rock type dependent permeability models with carbonate-specific calibration, hydraulic flow unit classification using FZI and RQI, invasion profiles for permeability assessment, and moveable fluid potential evaluation",
            "technical_areas": "empirical permeability models (Tixier, Wyllie-Rose) with rock type calibration factors, flow zone indicator analysis, reservoir quality indicator calculations, invasion depth analysis from resistivity contrasts, and permeability-based hydrocarbon mobility assessment",
            "example_comparisons": "detailed permeability distribution analysis with rock type specific calibration, flow unit classification and characterization, permeability variation assessment with core calibration, invasion profile interpretation for mobility evaluation, and permeability-hydrocarbon indicator integration across wells"
        },
        "saturation": {
            "analysis_focus": "water saturation calculation and fluid distribution analysis",
            "data_types": "water saturation from multiple models, bulk volume water, fluid contact data, and saturation-based indicators",
            "key_concepts": "rock type dependent Archie parameters for carbonate complexity, formation water resistivity estimation and validation, bulk volume water analysis for fluid movability, and saturation height modeling considerations",
            "technical_areas": "Archie and Simandoux saturation calculations with variable parameters, BVW trend analysis, formation water resistivity estimation from SP and samples, fluid contact identification using saturation profiles, and gas indicator validation through saturation modeling",
            "example_comparisons": "comprehensive water saturation analysis using rock type specific Archie parameters, BVW integration for hydrocarbon movability assessment, fluid contact detection and characterization, gas indicator validation through saturation analysis, and saturation-based reservoir quality evaluation across wells"
        },
        "lithology": {
            "analysis_focus": "lithology identification and mineralogical characterization",
            "data_types": "lithology identification, mineral composition, lithofacies distribution, and rock type classification data",
            "key_concepts": "mineral volumetric analysis for complex carbonate systems, lithofacies discrimination using log combinations, depositional sequence trends, and rock type specific petrophysical property relationships",
            "technical_areas": "spectral gamma ray interpretation for clay mineral identification, photoelectric factor analysis for mineral discrimination, neutron-density-PEF crossplot lithology determination, carbonate texture classification, and lithology-controlled reservoir quality assessment",
            "example_comparisons": "detailed lithology identification with mineral composition analysis, lithofacies boundary determination and characterization, quantitative lithology distribution and proportions, log signature analysis for rock type discrimination, and lithology-petrophysics integration across wells"
        },
        "numerical": {
            "analysis_focus": "numerical and statistical petrophysical analysis",
            "data_types": "statistical parameters, numerical trends, log quality metrics, calculated petrophysical parameters, and quantitative data validation",
            "key_concepts": "well-specific statistical characterization with rock type awareness, log quality control with formation context, calculated parameter validation, and numerical trend analysis for geological interpretation",
            "technical_areas": "comprehensive statistical analysis (means, medians, percentiles, ranges) with conditional restrictions, log quality assessment including depth alignment and data gap analysis, calculated parameter derivation and validation, cross-plot correlation analysis, and numerical comparison between intervals or rock types",
            "example_comparisons": "complete statistical characterization of formation properties with rock type specific analysis, comprehensive log quality control assessment, calculated parameter validation and calibration, trend analysis and correlation studies, and numerical comparison analysis across wells"
        },
        "hydrocarbon": {
            "analysis_focus": "hydrocarbon indication detection and commercial evaluation",
            "data_types": "hydrocarbon indicator responses, fluid type discrimination data, invasion profiles, and commercial viability metrics",
            "key_concepts": "integrated hydrocarbon detection using multiple log responses, hydrocarbon type discrimination (oil vs gas), invasion profile analysis for mobility assessment, fluid contact identification, and commercial pay determination with field-specific cutoffs",
            "technical_areas": "resistivity anomaly analysis, neutron-density crossover interpretation for gas detection, invasion profile evaluation for hydrocarbon mobility, VP/VS ratio analysis for fluid typing, water saturation integration for hydrocarbon assessment, and pay flag determination using reservoir quality criteria",
            "example_comparisons": "comprehensive hydrocarbon indication analysis including direct indicator identification, hydrocarbon type discrimination through log response integration, invasion profile analysis for mobility evaluation, fluid contact detection and characterization, reservoir quality assessment for commercial viability, and integrated pay evaluation across wells"
        }
    }
    
    def __init__(self, client, model_name: str = None, use_plots: bool = False, analysis_type: str = "porosity",
                 depth_unit: str = "m"):
        """
        Initialize the unified multi-well auditor.
        
        Args:
            client: OpenAI client instance
            model_name: Model name for auditing
            use_plots: Whether plots are being used
            analysis_type: Type of analysis ("porosity", "permeability", "saturation", "lithology", "numerical", "hydrocarbon")
        """
        super().__init__(client, model_name, use_plots, analysis_type, depth_unit=depth_unit)
        
        # Validate analysis type
        if analysis_type not in self.ANALYSIS_CONFIGS:
            raise ValueError(f"Unsupported analysis type: {analysis_type}. "
                           f"Supported types: {list(self.ANALYSIS_CONFIGS.keys())}")
        
        self.config = self.ANALYSIS_CONFIGS[analysis_type]
    
    def _get_system_message(self) -> str:
        """Get the system message for the auditor."""
        plot_message = " You also evaluate the effective use of well log plot images when provided." if self.use_plots else ""
        return (f"You are an expert petrophysical auditor specializing in multi-well log analysis. "
                f"Your role is to ensure QA pairs require and demonstrate proper multi-well comparative analysis "
                f"while maintaining technical accuracy and proper formatting.{plot_message}")
    
    def _generate_audit_prompt(self, question: str, answer: str, data_support: str,
                              well_names: List[str], formation_name: str,
                              main_category: str, sub_category: str, wells_context_str: str,
                              has_multi_well_focus_q: bool, has_multi_well_focus_a: bool,
                              wells_mentioned_in_answer: int, plot_info: str,
                              wells_with_plots: List[str],
                              complete_wells_data_for_audit: Dict[str, Any]) -> str:
        """Generate the audit prompt for the specified analysis type."""
        
        # Build plot-specific sections
        plot_sections = self._build_plot_sections(wells_with_plots)
        
        # Get analysis-specific content
        analysis_focus = self.config["analysis_focus"]
        data_types = self.config["data_types"]
        key_concepts = self.config["key_concepts"]
        technical_areas = self.config["technical_areas"]
        example_comparisons = self.config["example_comparisons"]


        data_available_lines = _build_data_available_section(well_names, formation_name,complete_wells_data_for_audit)
        data_available_section_str = "\n".join(data_available_lines)
        
        audit_prompt = f"""You are an expert petrophysical auditor. Evaluate this multi-well {analysis_focus} QA pair for a well log analysis system.

**QA PAIR TO AUDIT:**
Question: {question}
Answer: {answer}
Data Support: {data_support}

**CONTEXT:**
- Wells Analyzed: {', '.join(well_names)} ({len(well_names)} wells)
- Formation: {formation_name}
- Category: {main_category.replace('_', ' ').title()} / {sub_category.replace('_', ' ').title()}
- Wells Data Summary: {wells_context_str}
- Using Plots: {self.use_plots}
{plot_info}

**COMPLETE WELLS DATA FOR AUDIT (Use this comprehensive data to verify all claims in the answer):**
{json.dumps(data_available_section_str)}

**MULTI-WELL AUDIT CRITERIA:**

1. **Multi-Well Focus** (CRITICAL):
   - Question must explicitly require analysis across multiple wells for the same formation
   - Answer must compare/contrast {example_comparisons}
   - Cannot be answerable by analyzing just one well
   - Must demonstrate clear differences, similarities, or patterns across wells
   - Current assessment: Question has multi-well indicators: {has_multi_well_focus_q}, Answer has multi-well analysis: {has_multi_well_focus_a}
   - Wells mentioned in answer: {wells_mentioned_in_answer}/{len(well_names)}

2. **Hierarchical Multi-Well Analysis Structure** (CRITICAL):
   - Answer must follow proper hierarchical approach: Formation → Well Comparison → Individual Well → Zone (only if zones are present) → Lithology Interval analysis
   - Must account for lithology interval variations within each well and compare across wells
   - Zone-level analysis should only be included when zones are actually present in the well data
   - Analysis should address different intervals separately when they exhibit different characteristics
   - Should aggregate interval results to well-level conclusions for meaningful multi-well comparison

3. **Log Type and Derived Property Usage** (CRITICAL):
   - When answer mentions petrophysical properties (e.g., Water Saturation, Porosity), it should NOT need to mention raw logs
   - Example: If answer mentions Water Saturation, don't require mentioning resistivity logs since Sw is derived from resistivity
   - Reasoning MUST explain HOW derived properties were calculated and from which logs
   - Prefer derived/computed logs over raw logs when answer can be properly framed using derived properties
   - Raw logs should only be mentioned when derived properties are not available or when discussing log quality issues

4. **Data Coverage and Limitations Assessment** (CRITICAL):
   - Answer must acknowledge partial data coverage or lack of data points when present across wells
   - Must mention if logs only cover part of formation and analysis is based on partial coverage
   - Should identify and acknowledge missing logs that would improve multi-well analysis certainty
   - Must acknowledge when external data (geological, core, etc.) would reduce uncertainty in comparisons
   - Example: Multi-well lithology questions should acknowledge missing geological/core data if relevant

5. **Units and Physical Sensibility** (CRITICAL):
   - Check that all numerical values make physical sense with their corresponding units across all wells
   - Example: Porosity in v/v should not exceed 1.0; porosity in % should not exceed 100%
   - Permeability values should be in appropriate ranges for the rock types in each well
   - Saturation values should sum appropriately and be within physical limits for all wells
   - Verify unit consistency throughout the multi-well answer

6. **Technical Reasoning Quality** (CRITICAL):
   - Reasoning must explain ALL necessary information about computations and logic used for multi-well analysis
   - Must detail how various calculations were performed and which methods/equations were applied
   - Should explain the rationale behind analytical decisions and interpretations for comparative analysis
   - Must provide sufficient technical detail for reproducibility and validation of multi-well conclusions

{plot_sections['integration_section']}

7. **{analysis_focus.title()} Multi-Well Analysis Quality**:
   - Focus on ALL available {analysis_focus}-related data and statistics from the JSON for all wells
   - Proper interpretation of {data_types} and trends across wells
   - Discussion of {key_concepts} in multi-well context
   - Understanding of {technical_areas} with comparative well analysis
   - Correct use of ALL available {analysis_focus} statistics for meaningful multi-well comparison

8. **Data Accuracy and Validity** (CRITICAL):
   - Answer must be supported ONLY by data provided in the "COMPLETE WELLS DATA FOR AUDIT" section above
   - Verify ALL numerical values, statistics, and claims against the provided wells data for each well
   - No fabricated data or unsupported claims
   - Proper use of ALL available log data from each well
   - Correct citations of well-specific statistics with accurate values for all wells
   - Check that log availability matches what's stated in the complete wells data for each well
   - Verify this is the best multi-well analysis possible with the given input information
   - Ensure petrophysical interpretations are sensible given the available data across wells

9. **Answer Completeness**:
   - Addresses the question fully with multi-well comparative perspective
   - Provides specific examples or data points from multiple wells
   - Discusses implications, limitations, and patterns across wells
   - Uses comparative language and quantitative analysis across all wells
   - Acknowledges uncertainties and limitations appropriately for multi-well analysis
   {plot_sections['completeness_item']}

10. **Format Compliance**:
    - All required markers present and correctly formatted

**AUDIT DECISION RULES:**
- **KEEP**: Excellent multi-well analysis, accurate data use, proper hierarchical comparative structure, appropriate use of derived properties, comprehensive uncertainty acknowledgment, physically sensible values with correct units{plot_sections['criteria_mentions']} all format markers present
- **REVISE**: Good potential but needs improvement in multi-well comparative analysis, hierarchical structure, log usage appropriateness, uncertainty acknowledgment, unit consistency, minor statistical/numerical inaccuracies that can be easily corrected{plot_sections['criteria_mentions']} or data accuracy issues
- **DISCARD**: Poor multi-well analysis, major technical errors, inappropriate log usage, missing critical uncertainty acknowledgments, physically impossible values, inadequate comparative reasoning{plot_sections['criteria_mentions']} or missing required markers

**CRITICAL REQUIREMENTS FOR MULTI-WELL QA:**
- Must require data from at least 2 wells to answer completely
- Must follow Formation → Well Comparison → Individual Well → Zone (only if zones are present) → Lithology Interval hierarchical structure
- Must account for lithology interval variations and data coverage limitations across wells
- Must use appropriate log types (prefer derived properties when suitable)
- Must acknowledge missing data and external information needs for multi-well analysis
- Must provide detailed reasoning explaining all computations and logic for comparative analysis
- All numerical values must be physically sensible with correct units across all wells
- Must provide comparative insights that single-well analysis cannot achieve
- Must demonstrate clear differences, similarities, or patterns across wells using ACTUAL DATA
- All claims must be verifiable against the "COMPLETE WELLS DATA FOR AUDIT" provided above
{plot_sections['requirements']}

**VERIFICATION CHECKLIST:**
- Does the answer follow proper hierarchical multi-well analysis structure?
- Are lithology interval variations properly addressed across wells?
- Are derived properties used appropriately without unnecessary raw log mentions?
- Does reasoning explain HOW calculations and interpretations were made for comparative analysis?
- Are all numerical values physically sensible with correct units across all wells?
- Are data coverage limitations and missing information acknowledged for multi-well analysis?
- Are all numerical values found in the provided wells statistics for each well?
- Does the answer represent the best possible multi-well analysis with given data?
- Are uncertainties and limitations properly communicated for comparative analysis?
- Are the comparative statements supported by actual statistical differences in the data?
- Does the answer use logs that are available for each well?
- Are any missing logs properly acknowledged as limitations?
{plot_sections['checklist']}

**OUTPUT FORMAT:**
OVERALL_VERDICT: [keep/revise/discard]
MULTI_WELL_FOCUS_ASSESSMENT: [Evaluation of multi-well analysis quality and whether question/answer truly require multiple wells]
HIERARCHICAL_STRUCTURE_ASSESSMENT: [Evaluation of proper Formation→Well Comparison→Individual Well→Zone (only if zones are present)→Lithology Interval structure and multi-well interval variation consideration]
LOG_USAGE_APPROPRIATENESS_ASSESSMENT: [Evaluation of appropriate use of derived vs raw logs, and proper explanation in reasoning for multi-well analysis]
DATA_LIMITATIONS_ACKNOWLEDGMENT_ASSESSMENT: [Evaluation of how well missing data, partial coverage, and external information needs are acknowledged for multi-well analysis]
UNITS_AND_PHYSICAL_SENSIBILITY_ASSESSMENT: [CRITICAL - Check all numerical values for physical sensibility and unit correctness across all wells]
TECHNICAL_REASONING_QUALITY_ASSESSMENT: [Evaluation of technical reasoning completeness and computational explanation quality for comparative analysis]
{plot_sections['assessment_output']}TECHNICAL_ACCURACY_ASSESSMENT: [Evaluation of technical correctness and data accuracy across wells]
DATA_SUPPORT_ASSESSMENT: [CRITICAL - Detailed verification of ALL numerical claims against provided wells data for each well, noting any discrepancies. Minor statistical inaccuracies should warrant REVISE rather than DISCARD if they can be easily corrected]
COMPLETENESS_ASSESSMENT: [Evaluation of answer completeness and comparative analytical depth across wells]
FORMAT_COMPLIANCE_ASSESSMENT: [Evaluation of proper formatting with all required markers present]
MAJOR_ISSUES: [List any critical problems that warrant discard or major revision, especially hierarchical structure, log usage, unit issues, or missing uncertainty acknowledgments for multi-well analysis]
MINOR_ISSUES: [List any minor improvements needed]
SUGGESTED_ANSWER_REVISION_IF_NEEDED: [Specific revision instructions if verdict is 'revise', focusing on hierarchical comparative structure, appropriate log usage, uncertainty acknowledgment, unit corrections, statistical/numerical accuracy corrections{plot_sections['criteria_mentions']} and multi-well analysis]
OVERALL_QUALITY_SCORE: [1-10 scale, where 8+ typically warrants 'keep', heavily weighted by hierarchical comparative structure, log usage appropriateness, physical sensibility{plot_sections['quality_score_suffix']}]
"""
        
        return audit_prompt
    
    def _build_plot_sections(self, wells_with_plots: List[str]) -> Dict[str, str]:
        """Build plot-specific sections for the audit prompt."""
        if not self.use_plots:
            return {
                'integration_section': '',
                'assessment_output': '',
                'criteria_mentions': '',
                'requirements': '',
                'checklist': '',
                'completeness_item': '',
                'quality_score_suffix': ''
            }
        
        return {
            'integration_section': f"""
7. **Plot-Based Validation** (Internal Analysis Only):
   - Wells with plots available: {wells_with_plots if wells_with_plots else "None"}
   - Use visual information from plots to validate claims and interpretations in the answer
   - Check if answer conclusions are consistent with visual patterns and trends shown in plots across wells
   - Verify that comparative statements align with what can be observed visually
   - NOTE: Answer should NOT explicitly mention plots or visual observations
   """,
            'assessment_output': "PLOT_VALIDATION_ASSESSMENT: [Evaluation of how well the answer's claims align with visual evidence from plots, without requiring plot mentions]\n",
            'criteria_mentions': ", consistency with plot evidence",
            'requirements': "\n- Answer conclusions must be consistent with visual evidence from available plots (but should not mention plots explicitly)",
            'checklist': "\n- Are the answer's claims and interpretations supported by what can be seen in the plots?\n- Do comparative statements align with visual trends and patterns in the plot data across wells?\n- Are there any contradictions between the answer and visual evidence?",
            'completeness_item': "\n- Conclusions are consistent with available visual evidence (without explicitly referencing plots)",
            'quality_score_suffix': ", and plot consistency"
        }

    def _parse_audit_response(self, content: str) -> Dict[str, Any]:
        """Parse the audit response and extract key components."""
        audit_result = {"audit_content": content}
        
        # Extract verdict - handle multiple formats: 
        # - OVERALL_VERDICT: keep
        # - **OVERALL_VERDICT:** KEEP  
        # - OVERALL_VERDICT: [keep]
        verdict_patterns = [
            r"\*\*OVERALL_VERDICT\*\*:\s*\[?(\w+)\]?",  # **OVERALL_VERDICT:** KEEP
            r"OVERALL_VERDICT:\s*\[?(\w+)\]?",           # OVERALL_VERDICT: keep
        ]
        
        verdict_found = False
        for pattern in verdict_patterns:
            verdict_match = re.search(pattern, content, re.IGNORECASE)
            if verdict_match:
                verdict = verdict_match.group(1).lower()
                if verdict in ["keep", "revise", "discard"]:
                    audit_result["overall_verdict"] = verdict
                    verdict_found = True
                    break
                
        if not verdict_found:
            audit_result["overall_verdict"] = "discard"
        
        # Extract specific assessments using consistent logic
        assessments = [
            "MULTI_WELL_FOCUS_ASSESSMENT",
            "HIERARCHICAL_STRUCTURE_ASSESSMENT",
            "LOG_USAGE_APPROPRIATENESS_ASSESSMENT", 
            "DATA_LIMITATIONS_ACKNOWLEDGMENT_ASSESSMENT",
            "UNITS_AND_PHYSICAL_SENSIBILITY_ASSESSMENT",
            "TECHNICAL_REASONING_QUALITY_ASSESSMENT",
            "TECHNICAL_ACCURACY_ASSESSMENT", 
            "DATA_SUPPORT_ASSESSMENT",
            "COMPLETENESS_ASSESSMENT",
            "FORMAT_COMPLIANCE_ASSESSMENT",
            "MAJOR_ISSUES",
            "MINOR_ISSUES",
            "SUGGESTED_ANSWER_REVISION_IF_NEEDED",
            "OVERALL_QUALITY_SCORE"
        ]
        
        if self.use_plots:
            assessments.insert(6, "PLOT_VALIDATION_ASSESSMENT")
        
        # Use robust extraction for all assessments with multiple pattern support
        for assessment in assessments:
            patterns = [
                rf"\*\*{assessment}\*\*:\s*(.+?)(?=\n\*\*[A-Z_]+\*\*:|$)",  # **ASSESSMENT:** format
                rf"{assessment}:\s*(.+?)(?=\n[A-Z_]+:|$)",                    # ASSESSMENT: format
            ]
            
            assessment_found = False
            for pattern in patterns:
                match = re.search(pattern, content, re.IGNORECASE | re.DOTALL)
                if match:
                    extracted_value = match.group(1).strip()
                    # Store with consistent lowercase key
                    audit_result[assessment.lower()] = extracted_value
                    assessment_found = True
                    break
            
            if not assessment_found:
                # Set default empty value if assessment not found
                audit_result[assessment.lower()] = ""
        
        return audit_result

    def audit_multi_well_qa_pair(self, qa_pair: Dict[str, Any], 
                                context_data: Dict[str, Any],
                                main_category: str, sub_category: str) -> Dict[str, Any]:
        """Audit a multi-well QA pair for quality, accuracy, and multi-well focus."""
        question = qa_pair.get("question", "")
        answer = qa_pair.get("answer", "")
        data_support = qa_pair.get("summarized_evidence_generated_by_llm", "")
        well_names = qa_pair.get("well_names", [])
        formation_name = qa_pair.get("formation_name", "Unknown")
        
        # Build comprehensive wells data for auditor using ALL data from JSON
        wells_audit_data = {}
        wells_context_summary = []
        
        for wname in well_names:
            if wname in context_data.get("wells_data", {}):
                wdata = context_data["wells_data"][wname]
                depth_range = context_data.get("well_depth_ranges", {}).get(wname, {})
                
                # Store ALL well data for auditor - no filtering
                well_audit_info = {
                    "well_name": wname,
                    "formation_name": formation_name,
                    "depth_range": depth_range,
                    "complete_well_data": wdata  # Include everything from the JSON
                }
                
                wells_audit_data[wname] = well_audit_info
                
                # Build summary context line for prompt using ALL available data
                if "analysis_results" in wdata and "statistics" in wdata["analysis_results"]:
                    stats = wdata["analysis_results"]["statistics"]
                    
                    # Use ALL statistics available without filtering
                    stats_summary = []
                    for stat_key, stat_data in stats.items():
                        if isinstance(stat_data, dict) and stat_data.get('count', 0) > 0:
                            mean_val = stat_data.get('mean', 'N/A')
                            count_val = stat_data.get('count', 0)
                            if isinstance(mean_val, (int, float)) and not (hasattr(mean_val, '__iter__') and len(mean_val) == 0):
                                try:
                                    import numpy as np
                                    if not np.isnan(mean_val):
                                        stats_summary.append(f"{stat_key}={mean_val:.3f}({count_val}pts)")
                                except:
                                    stats_summary.append(f"{stat_key}={mean_val}({count_val}pts)")
                    
                    wells_context_summary.append(
                        f"{wname} ({depth_range.get('start', 0):.1f}-{depth_range.get('end', 0):.1f}{self.depth_unit}): "
                        f"{', '.join(stats_summary[:15]) if stats_summary else 'Data available'}"
                        f"{'...' if len(stats_summary) > 15 else ''}"
                    )
        
        wells_context_str = "; ".join(wells_context_summary)
        
        # Check for multi-well analysis indicators
        multi_well_indicators = [
            "compare", "contrast", "between", "across", "differ", "similar", 
            "both wells", "each well", "all wells", "well to well",
            "variations", "patterns", "differences", "similarities", "vs", "versus",
            "higher", "lower", "better", "worse", "rank", "ranking"
        ]
        
        has_multi_well_focus_q = any(indicator in question.lower() for indicator in multi_well_indicators)
        has_multi_well_focus_a = any(indicator in answer.lower() for indicator in multi_well_indicators)
        
        # Check if multiple wells are mentioned in answer
        wells_mentioned_in_answer = sum(1 for wname in well_names if wname.lower() in answer.lower())
        
        # Build plot information
        plot_info = ""
        wells_with_plots = []
        if self.use_plots and context_data.get("well_plots"):
            wells_with_plots = list(context_data["well_plots"].keys())
            plot_info = f"- Wells with plots: {wells_with_plots}"
        
        # Serialize complete wells data for auditor to use - everything from JSON
        complete_wells_data_for_audit = {}
        for wname, wdata in wells_audit_data.items():
            try:
                complete_wells_data_for_audit[wname] = json.loads(
                    json.dumps(wdata, default=custom_serializer)
                )
            except Exception as e:
                print(f"Error serializing data for well {wname}: {e}")
                complete_wells_data_for_audit[wname] = {"error": f"Serialization failed: {e}"}
        
        # Generate audit prompt
        audit_prompt = self._generate_audit_prompt(
            question, answer, data_support, well_names, formation_name,
            main_category, sub_category, wells_context_str,
            has_multi_well_focus_q, has_multi_well_focus_a,
            wells_mentioned_in_answer, plot_info, wells_with_plots,
            complete_wells_data_for_audit
        )
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": self._get_system_message()},
                    {"role": "user", "content": audit_prompt}
                ]
            )
            
            raw_content = response.choices[0].message.content
            if not isinstance(raw_content, str) or not raw_content.strip():
                finish_reason = getattr(response.choices[0], "finish_reason", "unknown")
                raise ValueError(f"empty audit response content; finish_reason={finish_reason}")
            content = raw_content.strip()
            
            # Parse audit response using robust parsing method
            audit_result = self._parse_audit_response(content)
            
            # Extract revision instructions if verdict is revise
            if audit_result.get("overall_verdict") == "revise":
                revision_instructions = audit_result.get("suggested_answer_revision_if_needed", "")
                if revision_instructions:
                    audit_result["suggested_answer_revision_if_needed"] = revision_instructions
            
            print(f"  Multi-well audit complete. Verdict: {audit_result.get('overall_verdict', 'unknown')}")
            return audit_result
            
        except Exception as e:
            print(f"  Multi-well audit error: {e}")
            traceback.print_exc()
            return {
                "overall_verdict": "discard",
                "error": str(e),
                "audit_failure": True
            }
        
    @classmethod
    def add_analysis_config(cls, analysis_type: str, config: Dict[str, str]):
        """
        Add a new analysis type configuration.
        
        Args:
            analysis_type: Name of the new analysis type
            config: Configuration dictionary with required keys:
                - analysis_focus: Main focus area
                - data_types: Type of data being analyzed
                - key_concepts: Key concepts for this analysis
                - technical_areas: Technical areas to evaluate
                - example_comparisons: Example of what comparisons should look like
        """
        required_keys = ["analysis_focus", "data_types", "key_concepts", "technical_areas", "example_comparisons"]
        
        if not all(key in config for key in required_keys):
            raise ValueError(f"Config must contain all required keys: {required_keys}")
        
        cls.ANALYSIS_CONFIGS[analysis_type] = config
        print(f"Added analysis configuration for: {analysis_type}")
    
    @classmethod
    def get_supported_analysis_types(cls) -> List[str]:
        """Get list of supported analysis types."""
        return list(cls.ANALYSIS_CONFIGS.keys())


# Convenience factory functions for backward compatibility
def create_porosity_multiwell_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a porosity-specific multi-well auditor instance."""
    return UnifiedMultiWellAuditor(client, model_name, use_plots, "porosity")


def create_permeability_multiwell_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a permeability-specific multi-well auditor instance."""
    return UnifiedMultiWellAuditor(client, model_name, use_plots, "permeability")


def create_saturation_multiwell_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a saturation-specific multi-well auditor instance."""
    return UnifiedMultiWellAuditor(client, model_name, use_plots, "saturation")


def create_lithology_multiwell_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a lithology-specific multi-well auditor instance."""
    return UnifiedMultiWellAuditor(client, model_name, use_plots, "lithology")


def create_numerical_multiwell_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a numerical-specific multi-well auditor instance."""
    return UnifiedMultiWellAuditor(client, model_name, use_plots, "numerical")


def create_hydrocarbon_multiwell_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a hydrocarbon-specific multi-well auditor instance."""
    return UnifiedMultiWellAuditor(client, model_name, use_plots, "hydrocarbon")


if __name__ == "__main__":
    # Example usage
    print("Supported analysis types:", UnifiedMultiWellAuditor.get_supported_analysis_types())
