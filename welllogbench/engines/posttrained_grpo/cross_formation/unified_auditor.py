"""
Unified Cross-Formation QA Auditor

This module provides a single, configurable auditor class that can handle
different analysis types (porosity, permeability, etc.) by accepting the
analysis category as a parameter.
"""

import json
from typing import Dict, List, Any
from .base_auditor import BaseCrossFormationAuditor
from .utils import _build_data_available_section, custom_serializer
import tiktoken
encoding = tiktoken.encoding_for_model("gpt-4o-mini")


class UnifiedCrossFormationAuditor(BaseCrossFormationAuditor):
    """Unified auditor that can handle multiple analysis types through configuration."""
    
    # Analysis-specific configurations - Enhanced with detailed specifications
    ANALYSIS_CONFIGS = {
        "porosity": {
            "analysis_focus": "porosity quantification and pore system characterization",
            "data_types": "total porosity, effective porosity, shale-corrected porosity, and pore type distribution data",
            "key_concepts": "mineral volumetric approach for carbonate complexity, pore system classification (interparticle, moldic, vuggy, fracture, microporosity), porosity-based reservoir quality assessment, and matrix property variations with depth",
            "technical_areas": "neutron-density relationships with variable matrix parameters, sonic porosity calculations, porosity log integration for pore type identification, gas effect corrections, log-core porosity calibration, and porosity-based hydrocarbon indicators including neutron-density crossover analysis",
            "example_comparisons": "comprehensive porosity analysis comparing total and effective porosity distribution, pore type classification using mineral volumetric approach, vertical porosity trends with rock type context, log-core porosity accuracy assessment with matrix calibration, and porosity-based hydrocarbon indication evaluation across formations"
        },
        "permeability": {
            "analysis_focus": "permeability estimation and flow unit characterization",
            "data_types": "log-derived permeability, hydraulic flow units, invasion profile data, and permeability distribution statistics",
            "key_concepts": "rock type dependent permeability models with carbonate-specific calibration, hydraulic flow unit classification using FZI and RQI, invasion profiles for permeability assessment, and moveable fluid potential evaluation",
            "technical_areas": "empirical permeability models (Tixier, Wyllie-Rose) with rock type calibration factors, flow zone indicator analysis, reservoir quality indicator calculations, invasion depth analysis from resistivity contrasts, and permeability-based hydrocarbon mobility assessment",
            "example_comparisons": "detailed permeability distribution analysis with rock type specific calibration, flow unit classification and characterization, permeability variation assessment with core calibration, invasion profile interpretation for mobility evaluation, and permeability-hydrocarbon indicator integration across formations"
        },
        "saturation": {
            "analysis_focus": "water saturation calculation and fluid distribution analysis",
            "data_types": "water saturation from multiple models, bulk volume water, fluid contact data, and saturation-based indicators",
            "key_concepts": "rock type dependent Archie parameters for carbonate complexity, formation water resistivity estimation and validation, bulk volume water analysis for fluid movability, and saturation height modeling considerations",
            "technical_areas": "Archie and Simandoux saturation calculations with variable parameters, BVW trend analysis, formation water resistivity estimation from SP and samples, fluid contact identification using saturation profiles, and gas indicator validation through saturation modeling",
            "example_comparisons": "comprehensive water saturation analysis using rock type specific Archie parameters, BVW integration for hydrocarbon movability assessment, fluid contact detection and characterization, gas indicator validation through saturation analysis, and saturation-based reservoir quality evaluation across formations"
        },
        "lithology": {
            "analysis_focus": "lithology identification and mineralogical characterization",
            "data_types": "lithology identification, mineral composition, lithofacies distribution, and rock type classification data",
            "key_concepts": "mineral volumetric analysis for complex carbonate systems, lithofacies discrimination using log combinations, depositional sequence trends, and rock type specific petrophysical property relationships",
            "technical_areas": "spectral gamma ray interpretation for clay mineral identification, photoelectric factor analysis for mineral discrimination, neutron-density-PEF crossplot lithology determination, carbonate texture classification, and lithology-controlled reservoir quality assessment",
            "example_comparisons": "detailed lithology identification with mineral composition analysis, lithofacies boundary determination and characterization, quantitative lithology distribution and proportions, log signature analysis for rock type discrimination, and lithology-petrophysics integration across formations"
        },
        "numerical": {
            "analysis_focus": "numerical and statistical petrophysical analysis",
            "data_types": "statistical parameters, numerical trends, log quality metrics, calculated petrophysical parameters, and quantitative data validation",
            "key_concepts": "formation-specific statistical characterization with rock type awareness, log quality control with formation context, calculated parameter validation, and numerical trend analysis for geological interpretation",
            "technical_areas": "comprehensive statistical analysis (means, medians, percentiles, ranges) with conditional restrictions, log quality assessment including depth alignment and data gap analysis, calculated parameter derivation and validation, cross-plot correlation analysis, and numerical comparison between intervals or rock types",
            "example_comparisons": "complete statistical characterization of formation properties with rock type specific analysis, comprehensive log quality control assessment, calculated parameter validation and calibration, trend analysis and correlation studies, and numerical comparison analysis across formations"
        },
        "hydrocarbon": {
            "analysis_focus": "hydrocarbon indication detection and commercial evaluation",
            "data_types": "hydrocarbon indicator responses, fluid type discrimination data, invasion profiles, and commercial viability metrics",
            "key_concepts": "integrated hydrocarbon detection using multiple log responses, hydrocarbon type discrimination (oil vs gas), invasion profile analysis for mobility assessment, fluid contact identification, and commercial pay determination with field-specific cutoffs",
            "technical_areas": "resistivity anomaly analysis, neutron-density crossover interpretation for gas detection, invasion profile evaluation for hydrocarbon mobility, VP/VS ratio analysis for fluid typing, water saturation integration for hydrocarbon assessment, and pay flag determination using reservoir quality criteria",
            "example_comparisons": "comprehensive hydrocarbon indication analysis including direct indicator identification, hydrocarbon type discrimination through log response integration, invasion profile analysis for mobility evaluation, fluid contact detection and characterization, reservoir quality assessment for commercial viability, and integrated pay evaluation across formations"
        }
    }
    
    def __init__(self, client, model_name: str = None, use_plots: bool = False, analysis_type: str = "porosity",
                 depth_unit: str = "m"):
        """
        Initialize the unified cross-formation auditor.
        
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
        return (f"You are an expert petrophysical auditor specializing in cross-formation well log analysis. "
                f"Your role is to ensure QA pairs require and demonstrate proper cross-formation comparative analysis "
                f"while maintaining technical accuracy and proper formatting.{plot_message}")
    
    def _generate_audit_prompt(self, question: str, answer: str, reasoning: str,
                             well_name: str, formation_names: List[str],
                             main_category: str, sub_category: str, formations_context_str: str,
                             has_cross_formation_focus_q: bool, has_cross_formation_focus_a: bool,
                             formations_mentioned_in_answer: int, plot_info: str,
                             formations_with_plots: List[str],
                             complete_formation_data_for_audit: Dict[str, Any]) -> str:
        """Generate the audit prompt for the specified analysis type."""
        
        # Build plot-specific sections
        plot_sections = self._build_plot_sections(formations_with_plots)
        
        # Get analysis-specific content
        analysis_focus = self.config["analysis_focus"]
        data_types = self.config["data_types"]
        key_concepts = self.config["key_concepts"]
        technical_areas = self.config["technical_areas"]
        example_comparisons = self.config["example_comparisons"]

        print("Complete Formation Data for Audit: ",complete_formation_data_for_audit.keys())

        data_available_lines = _build_data_available_section(formation_names, complete_formation_data_for_audit)
        data_available_section_str = "\n".join(data_available_lines)
        
        audit_prompt = f"""You are an expert petrophysical auditor. Evaluate this cross-formation {analysis_focus} QA pair for a well log analysis system.

**QA PAIR TO AUDIT:**
Question: {question}
Answer: {answer}
Reasoning: {reasoning}

**CONTEXT:**
- Well: {well_name}
- Formations Analyzed: {', '.join(formation_names)} ({len(formation_names)} formations)
- Category: {main_category.replace('_', ' ').title()} / {sub_category.replace('_', ' ').title()}
- Formation Data Summary: {formations_context_str}
- Using Plots: {self.use_plots}
{plot_info}

**COMPLETE FORMATION DATA FOR AUDIT (Use this comprehensive data to verify all claims in the answer):**
{json.dumps(data_available_section_str)}

**CROSS-FORMATION AUDIT CRITERIA:**

1. **Cross-Formation Focus** (CRITICAL):
   - Question must explicitly require analysis across multiple formations: {', '.join(formation_names)}
   - Answer must compare/contrast {example_comparisons}
   - Cannot be answerable by analyzing just one formation
   - Must demonstrate clear differences, similarities, or patterns across formations
   - Current assessment: Question has cross-formation indicators: {has_cross_formation_focus_q}, Answer has cross-formation analysis: {has_cross_formation_focus_a}
   - Formations mentioned in answer: {formations_mentioned_in_answer}/{len(formation_names)}

2. **Hierarchical Cross-Formation Analysis Structure** (CRITICAL):
   - Answer must follow proper hierarchical approach: Well → Formation Comparison → Individual Formation → Zone (only if zones are present) → Lithology Interval analysis
   - Must account for lithology interval variations within each formation and compare across formations
   - Zone-level analysis should only be included when zones are actually present in the formation data
   - Analysis should address different intervals separately when they exhibit different characteristics
   - Should aggregate interval results to formation-level conclusions for meaningful cross-formation comparison

3. **Log Type and Derived Property Usage** (CRITICAL):
   - When answer mentions petrophysical properties (e.g., Water Saturation, Porosity), it should NOT need to mention raw logs
   - Example: If answer mentions Water Saturation, don't require mentioning resistivity logs since Sw is derived from resistivity
   - Reasoning MUST explain HOW derived properties were calculated and from which logs
   - Prefer derived/computed logs over raw logs when answer can be properly framed using derived properties
   - Raw logs should only be mentioned when derived properties are not available or when discussing log quality issues

4. **Data Coverage and Limitations Assessment** (CRITICAL):
   - Answer must acknowledge partial data coverage or lack of data points when present across formations
   - Must mention if logs only cover part of formations and analysis is based on partial coverage
   - Should identify and acknowledge missing logs that would improve cross-formation analysis certainty
   - Must acknowledge when external data (geological, core, etc.) would reduce uncertainty in comparisons
   - Example: Cross-formation lithology questions should acknowledge missing geological/core data if relevant

5. **Units and Physical Sensibility** (CRITICAL):
   - Check that all numerical values make physical sense with their corresponding units across all formations
   - Example: Porosity in v/v should not exceed 1.0; porosity in % should not exceed 100%
   - Permeability values should be in appropriate ranges for the rock types in each formation
   - Saturation values should sum appropriately and be within physical limits for all formations
   - Verify unit consistency throughout the cross-formation answer

6. **Technical Reasoning Quality** (CRITICAL):
   - Reasoning must explain ALL necessary information about computations and logic used for cross-formation analysis
   - Must detail how various calculations were performed and which methods/equations were applied
   - Should explain the rationale behind analytical decisions and interpretations for comparative analysis
   - Must provide sufficient technical detail for reproducibility and validation of cross-formation conclusions

{plot_sections['integration_section']}

7. **{analysis_focus.title()} Cross-Formation Analysis Quality**:
   - Focus on ALL available {analysis_focus}-related data and statistics from the JSON for all formations
   - Proper interpretation of {data_types} and trends across formations
   - Discussion of {key_concepts} in cross-formation context
   - Understanding of {technical_areas} with comparative formation analysis
   - Correct use of ALL available {analysis_focus} statistics for meaningful cross-formation comparison

8. **Data Accuracy and Validity** (CRITICAL):
   - Answer must be supported ONLY by data provided in the "COMPLETE FORMATION DATA FOR AUDIT" section above
   - Verify ALL numerical values, statistics, and claims against the provided formation data for each formation
   - No fabricated data or unsupported claims
   - Proper use of ALL available log data from each formation
   - Correct citations of formation-specific statistics with accurate values for all formations
   - Check that log availability matches what's stated in the complete formation data for each formation
   - Verify this is the best cross-formation analysis possible with the given input information
   - Ensure petrophysical interpretations are sensible given the available data across formations

9. **Answer Completeness**:
   - Addresses the question fully with cross-formation comparative perspective
   - Provides specific examples or data points from multiple formations
   - Discusses implications, limitations, and patterns across formations
   - Uses comparative language and quantitative analysis across all formations
   - Acknowledges uncertainties and limitations appropriately for cross-formation analysis
   {plot_sections['completeness_item']}

10. **Format Compliance**:
    - All required markers present and correctly formatted

**AUDIT DECISION RULES:**
- **KEEP**: Excellent cross-formation analysis, accurate data use, proper hierarchical comparative structure, appropriate use of derived properties, comprehensive uncertainty acknowledgment, physically sensible values with correct units{plot_sections['criteria_mentions']} all format markers present
- **REVISE**: Good potential but needs improvement in cross-formation comparative analysis, hierarchical structure, log usage appropriateness, uncertainty acknowledgment, unit consistency, minor statistical/numerical inaccuracies that can be easily corrected{plot_sections['criteria_mentions']} or data accuracy issues
- **DISCARD**: Poor cross-formation analysis, major technical errors, inappropriate log usage, missing critical uncertainty acknowledgments, physically impossible values, inadequate comparative reasoning{plot_sections['criteria_mentions']} or missing required markers

**CRITICAL REQUIREMENTS FOR CROSS-FORMATION QA:**
- Must require data from at least 2 formations to answer completely
- Must follow Well → Formation Comparison → Individual Formation → Zone (only if zones are present) → Lithology Interval hierarchical structure
- Must account for lithology interval variations and data coverage limitations across formations
- Must use appropriate log types (prefer derived properties when suitable)
- Must acknowledge missing data and external information needs for cross-formation analysis
- Must provide detailed reasoning explaining all computations and logic for comparative analysis
- All numerical values must be physically sensible with correct units across all formations
- Must provide comparative insights that single-formation analysis cannot achieve
- Must demonstrate clear differences, similarities, or patterns across formations using ACTUAL DATA
- All claims must be verifiable against the "COMPLETE FORMATION DATA FOR AUDIT" provided above
{plot_sections['requirements']}

**VERIFICATION CHECKLIST:**
- Does the answer follow proper hierarchical cross-formation analysis structure?
- Are lithology interval variations properly addressed across formations?
- Are derived properties used appropriately without unnecessary raw log mentions?
- Does reasoning explain HOW calculations and interpretations were made for comparative analysis?
- Are all numerical values physically sensible with correct units across all formations?
- Are data coverage limitations and missing information acknowledged for cross-formation analysis?
- Are all numerical values found in the provided formation statistics for each formation?
- Does the answer represent the best possible cross-formation analysis with given data?
- Are uncertainties and limitations properly communicated for comparative analysis?
- Are the comparative statements supported by actual statistical differences in the data?
- Does the answer use logs that are available for each formation?
- Are any missing logs properly acknowledged as limitations?
{plot_sections['checklist']}

**OUTPUT FORMAT:**
OVERALL_VERDICT: [keep/revise/discard]
CROSS_FORMATION_FOCUS_ASSESSMENT: [Evaluation of cross-formation analysis quality and whether question/answer truly require multiple formations]
HIERARCHICAL_STRUCTURE_ASSESSMENT: [Evaluation of proper Well→Formation Comparison→Individual Formation→Zone (only if zones are present)→Lithology Interval structure and cross-formation interval variation consideration]
LOG_USAGE_APPROPRIATENESS_ASSESSMENT: [Evaluation of appropriate use of derived vs raw logs, and proper explanation in reasoning for cross-formation analysis]
DATA_LIMITATIONS_ACKNOWLEDGMENT_ASSESSMENT: [Evaluation of how well missing data, partial coverage, and external information needs are acknowledged for cross-formation analysis]
UNITS_AND_PHYSICAL_SENSIBILITY_ASSESSMENT: [CRITICAL - Check all numerical values for physical sensibility and unit correctness across all formations]
REASONING_QUALITY_ASSESSMENT: [Evaluation of technical reasoning completeness and computational explanation quality for comparative analysis]
{plot_sections['assessment_output']}TECHNICAL_ACCURACY_ASSESSMENT: [Evaluation of technical correctness and data accuracy across formations]
DATA_SUPPORT_ASSESSMENT: [CRITICAL - Detailed verification of ALL numerical claims against provided formation data for each formation, noting any discrepancies. Minor statistical inaccuracies should warrant REVISE rather than DISCARD if they can be easily corrected]
COMPLETENESS_ASSESSMENT: [Evaluation of answer completeness and comparative analytical depth across formations]
FORMAT_COMPLIANCE_ASSESSMENT: [Evaluation of proper formatting with all required markers present]
MAJOR_ISSUES: [List any critical problems that warrant discard or major revision, especially hierarchical structure, log usage, unit issues, or missing uncertainty acknowledgments for cross-formation analysis]
MINOR_ISSUES: [List any minor improvements needed]
SUGGESTED_ANSWER_REVISION_IF_NEEDED: [Specific revision instructions if verdict is 'revise', focusing on hierarchical comparative structure, appropriate log usage, uncertainty acknowledgment, unit corrections, statistical/numerical accuracy corrections{plot_sections['criteria_mentions']} and cross-formation analysis]
OVERALL_QUALITY_SCORE: [1-10 scale, where 8+ typically warrants 'keep', heavily weighted by hierarchical comparative structure, log usage appropriateness, physical sensibility{plot_sections['quality_score_suffix']}]
"""
        print(f"************************************ Audit Prompt Total tokens********************: {len(encoding.encode(audit_prompt))}")
        return audit_prompt
    
    def _build_plot_sections(self, formations_with_plots: List[str]) -> Dict[str, str]:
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
   - Formations with plots available: {formations_with_plots if formations_with_plots else "None"}
   - Use visual information from plots to validate claims and interpretations in the answer
   - Check if answer conclusions are consistent with visual patterns and trends shown in plots across formations
   - Verify that comparative statements align with what can be observed visually
   - NOTE: Answer should NOT explicitly mention plots or visual observations
   """,
            'assessment_output': "PLOT_VALIDATION_ASSESSMENT: [Evaluation of how well the answer's claims align with visual evidence from plots, without requiring plot mentions]\n",
            'criteria_mentions': ", consistency with plot evidence",
            'requirements': "\n- Answer conclusions must be consistent with visual evidence from available plots (but should not mention plots explicitly)",
            'checklist': "\n- Are the answer's claims and interpretations supported by what can be seen in the plots?\n- Do comparative statements align with visual trends and patterns in the plot data?\n- Are there any contradictions between the answer and visual evidence?",
            'completeness_item': "\n- Conclusions are consistent with available visual evidence (without explicitly referencing plots)",
            'quality_score_suffix': ", and plot consistency"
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
def create_porosity_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a porosity-specific auditor instance."""
    return UnifiedCrossFormationAuditor(client, model_name, use_plots, "porosity")


def create_permeability_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a permeability-specific auditor instance."""
    return UnifiedCrossFormationAuditor(client, model_name, use_plots, "permeability")


def create_saturation_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a saturation-specific auditor instance."""
    return UnifiedCrossFormationAuditor(client, model_name, use_plots, "saturation")


def create_lithology_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a lithology-specific auditor instance."""
    return UnifiedCrossFormationAuditor(client, model_name, use_plots, "lithology")


def create_numerical_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a numerical-specific auditor instance."""
    return UnifiedCrossFormationAuditor(client, model_name, use_plots, "numerical")


def create_hydrocarbon_auditor(client, model_name: str = None, use_plots: bool = False):
    """Create a hydrocarbon-specific auditor instance."""
    return UnifiedCrossFormationAuditor(client, model_name, use_plots, "hydrocarbon")
