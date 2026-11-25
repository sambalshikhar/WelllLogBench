"""
Base auditor class for single-formation well log QA pairs.

This module provides the base functionality for auditing QA pairs
for individual formations across different analysis types (porosity, permeability, etc.).
"""

import json
import traceback
import numpy as np
import re
from typing import Dict, List, Any
from openai import OpenAI
from .utils import encode_image_to_base64, custom_serializer


class BaseSingleFormationAuditor:
    """Base auditor class for single-formation QA pairs."""
    
    DEFAULT_AUDIT_MODEL = "gpt-4o-mini"
    
    def __init__(self, client: OpenAI, model_name: str = None, use_plots: bool = False, analysis_type: str = "generic",
                 depth_unit: str = "m"):
        self.client = client
        self.model_name = model_name or self.DEFAULT_AUDIT_MODEL
        self.use_plots = use_plots
        self.analysis_type = analysis_type
        self.depth_unit = depth_unit
        print(f"Initialized {self.__class__.__name__} with model: {self.model_name}, use_plots: {self.use_plots}")
    
    def _build_formation_audit_data(self, context_data: Dict[str, Any], formation_name: str) -> tuple:
        """Build comprehensive formation data for auditor using ALL data from JSON."""
        formation_audit_data = {}
        formation_context_summary = ""
        
        if formation_name in context_data.get("formations_data", {}):
            fdata = context_data["formations_data"][formation_name]
            depth_range = context_data.get("formation_depth_ranges", {}).get(formation_name, {})
            
            # Store ALL formation data for auditor - no filtering
            formation_audit_info = {
                "formation_name": formation_name,
                "depth_range": depth_range,
                "complete_formation_data": fdata  # Include everything from the JSON
            }
            
            formation_audit_data[formation_name] = formation_audit_info
            
            # Build summary context line for prompt using ALL available data
            if "analysis_results" in fdata and "statistics" in fdata["analysis_results"]:
                stats = fdata["analysis_results"]["statistics"]
                
                # Use ALL statistics available without filtering
                stats_summary = []
                for stat_key, stat_data in stats.items():
                    if isinstance(stat_data, dict) and stat_data.get('count', 0) > 0:
                        mean_val = stat_data.get('mean', 'N/A')
                        count_val = stat_data.get('count', 0)
                        if isinstance(mean_val, (int, float)) and not np.isnan(mean_val):
                            stats_summary.append(f"{stat_key}={mean_val:.3f}({count_val}pts)")
                
                formation_context_summary = (
                    f"{formation_name} ({depth_range.get('start', 0):.1f}-{depth_range.get('end', 0):.1f}{self.depth_unit}): "
                    f"{', '.join(stats_summary[:15]) if stats_summary else 'Data available'}"
                    f"{'...' if len(stats_summary) > 15 else ''}"
                )
        
        return formation_audit_data, formation_context_summary
    
    def _check_formation_focus_indicators(self, question: str, answer: str, formation_name: str) -> tuple:
        """Check for formation-specific analysis indicators in question and answer."""
        formation_focus_indicators = [
            "analyze", "evaluate", "assess", "characterize", "determine", 
            "investigate", "examine", "study", "describe", "interpret",
            f"formation", f"{formation_name}", "this formation", "the formation"
        ]
        
        has_formation_focus_q = (formation_name.lower() in question.lower() or 
                               any(indicator in question.lower() for indicator in formation_focus_indicators))
        has_formation_focus_a = (formation_name.lower() in answer.lower() or 
                               any(indicator in answer.lower() for indicator in formation_focus_indicators))
        
        # Check if formation is mentioned in answer
        formation_mentioned_in_answer = formation_name.lower() in answer.lower()
        
        return has_formation_focus_q, has_formation_focus_a, formation_mentioned_in_answer
    
    def _get_plot_info(self, context_data: Dict[str, Any], formation_name: str) -> tuple:
        """Get plot availability information."""
        plot_info = ""
        formation_with_plots = False
        
        if self.use_plots and context_data.get("formation_plots"):
            formation_plots = context_data["formation_plots"]
            formation_with_plots = formation_name in formation_plots and formation_plots[formation_name]
            if formation_with_plots:
                plot_info = f"- Well log plots were provided for formation: {formation_name}\n"
                plot_info += "- The answer should leverage visual observations from the plots for enhanced analysis.\n"
            else:
                plot_info = f"- No plots available for formation: {formation_name}\n"
        
        return plot_info, formation_with_plots
    
    def _prepare_plot_content_for_audit(self, context_data: Dict[str, Any], formation_name: str) -> List[Dict]:
        """Prepare plot content for API call if using plots."""
        plot_content = []
        
        if self.use_plots and context_data.get("formation_plots"):
            formation_plots = context_data["formation_plots"]
            
            if formation_name in formation_plots and formation_plots[formation_name]:
                # Use the first available plot for the formation
                plot_path = formation_plots[formation_name][0]
                encoded_image = encode_image_to_base64(plot_path)
                if encoded_image:
                    plot_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{encoded_image}",
                            "detail": "high"
                        }
                    })
                    plot_content.append({
                        "type": "text",
                        "text": f"[Formation {formation_name} Well Log Plot - Used in QA generation]"
                    })
        
        return plot_content
    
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
        
        # Extract specific assessments - handle both markdown and plain text formats
        assessments = [
            "FORMATION_FOCUS_ASSESSMENT",
            "HIERARCHICAL_STRUCTURE_ASSESSMENT",
            "LOG_USAGE_APPROPRIATENESS_ASSESSMENT", 
            "DATA_LIMITATIONS_ACKNOWLEDGMENT_ASSESSMENT",
            "UNITS_AND_PHYSICAL_SENSIBILITY_ASSESSMENT",
            "REASONING_QUALITY_ASSESSMENT",
            "TECHNICAL_ACCURACY_ASSESSMENT", 
            "DATA_SUPPORT_ASSESSMENT",
            "COMPLETENESS_ASSESSMENT",
            "FORMAT_COMPLIANCE_ASSESSMENT",
            "MAJOR_ISSUES",
            "MINOR_ISSUES",
            "SUGGESTED_ANSWER_REVISION_IF_NEEDED",
            "OVERALL_QUALITY_SCORE"
        ]
        
        # Add plot assessment if using plots
        if self.use_plots:
            assessments.insert(-4, "PLOT_VALIDATION_ASSESSMENT")  # Insert before the last 4 items
        
        for assessment in assessments:
            # Try multiple patterns for each assessment
            patterns = [
                rf"\*\*{assessment}\*\*:\s*(.+?)(?=\n\*\*[A-Z_]+(?:_ASSESSMENT|_ISSUES|_NEEDED|_SCORE)\*\*:|$)",  # **ASSESSMENT:**
                rf"{assessment}:\s*(.+?)(?=\n[A-Z_]+(?:_ASSESSMENT|_ISSUES|_NEEDED|_SCORE):|$)",  # ASSESSMENT:
            ]
            
            content_found = False
            for pattern in patterns:
                match = re.search(pattern, content, re.IGNORECASE | re.DOTALL)
                if match:
                    extracted_content = match.group(1).strip()
                    # Remove surrounding brackets if present
                    if extracted_content.startswith('[') and extracted_content.endswith(']'):
                        extracted_content = extracted_content[1:-1].strip()
                    audit_result[assessment.lower()] = extracted_content
                    content_found = True
                    break
                    
            # If no content found, set empty string
            if not content_found:
                audit_result[assessment.lower()] = ""
        
        # Extract revision instructions if verdict is revise
        if audit_result.get("overall_verdict") == "revise":
            revision_instructions = audit_result.get("suggested_answer_revision_if_needed", "")
            if revision_instructions:
                audit_result["suggested_answer_revision_if_needed"] = revision_instructions
        
        return audit_result
    
    def audit_single_formation_qa_pair(self, qa_pair: Dict[str, Any], 
                                     context_data: Dict[str, Any],
                                     main_category: str, sub_category: str) -> Dict[str, Any]:
        """Audit a single-formation QA pair for quality, accuracy, and formation focus."""
        question = qa_pair.get("question", "")
        answer = qa_pair.get("answer", "")
        data_support = qa_pair.get("reasoning", "")
        formation_name = qa_pair.get("formation_name", "")
        well_name = context_data.get("well_name", "Unknown")
        
        # Build comprehensive formation data for auditor
        formation_audit_data, formation_context_summary = self._build_formation_audit_data(context_data, formation_name)
        formation_context_str = formation_context_summary
        
        # Check for formation-specific analysis indicators
        has_formation_focus_q, has_formation_focus_a, formation_mentioned_in_answer = self._check_formation_focus_indicators(
            question, answer, formation_name
        )
        
        # Get plot information
        plot_info, formation_with_plots = self._get_plot_info(context_data, formation_name)
        
        # Clean and prepare ALL formation data for auditor
        complete_formation_data_for_audit = {}
        for fname, fdata in formation_audit_data.items():
            complete_formation_data_for_audit[fname] = json.loads(
                json.dumps(fdata, default=custom_serializer)
            )
        
        # Generate the audit prompt
        audit_prompt = self._generate_audit_prompt(
            question, answer, data_support, well_name, formation_name,
            main_category, sub_category, formation_context_str,
            has_formation_focus_q, has_formation_focus_a,
            formation_mentioned_in_answer, plot_info, formation_with_plots,
            context_data
        )
        
        try:
            # Prepare messages for API call
            messages = [
                {"role": "system", "content": self._get_system_message()},
                {"role": "user", "content": audit_prompt}
            ]
            
            # Add plot images if using plots for auditing
            plot_content = self._prepare_plot_content_for_audit(context_data, formation_name)
            if plot_content:
                # Modify the user message to include images
                messages[1] = {
                    "role": "user",
                    "content": [{"type": "text", "text": audit_prompt}] + plot_content
                }
            
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages
            )
            
            raw_content = response.choices[0].message.content
            if not isinstance(raw_content, str) or not raw_content.strip():
                finish_reason = getattr(response.choices[0], "finish_reason", "unknown")
                raise ValueError(f"empty audit response content; finish_reason={finish_reason}")
            content = raw_content.strip()
            audit_result = self._parse_audit_response(content)
            
            print(f"  Single-formation audit complete. Verdict: {audit_result.get('overall_verdict', 'unknown')}")
            return audit_result
            
        except Exception as e:
            print(f"  Single-formation audit error: {e}")
            traceback.print_exc()
            return {
                "overall_verdict": "discard",
                "error": str(e),
                "audit_failure": True
            }
    
    # Abstract methods to be implemented by subclasses
    def _generate_audit_prompt(self, question: str, answer: str, data_support: str,
                             well_name: str, formation_name: str,
                             main_category: str, sub_category: str, formation_context_str: str,
                             has_formation_focus_q: bool, has_formation_focus_a: bool,
                             formation_mentioned_in_answer: bool, plot_info: str,
                             formation_with_plots: bool,
                             complete_formation_data_for_audit: Dict[str, Any]) -> str:
        """Generate the audit prompt. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _generate_audit_prompt")
    
    def _get_system_message(self) -> str:
        """Get the system message for the auditor. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _get_system_message")
