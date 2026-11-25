"""
Base class for multi-well QA auditors.

This module provides the base functionality for auditing
multi-well QA pairs across different analysis types.
"""

from typing import Dict, List, Any
from openai import OpenAI


class BaseMultiWellAuditor:
    """
    Base class for auditing multi-well QA pairs that analyze characteristics 
    across multiple wells for a common formation.
    """
    
    DEFAULT_AUDIT_MODEL = "gpt-4o-mini"
    
    def __init__(self, client: OpenAI, model_name: str = None, use_plots: bool = False, analysis_type: str = "generic",
                 depth_unit: str = "m"):
        """
        Initialize the Base Multi-Well Auditor.
        
        Args:
            client: OpenAI client instance
            model_name: Model name for auditing (optional)
            use_plots: Whether plots are being used in the generation
            analysis_type: Type of analysis being performed
        """
        self.client = client
        self.model_name = model_name or self.DEFAULT_AUDIT_MODEL
        self.use_plots = use_plots
        self.analysis_type = analysis_type
        self.depth_unit = depth_unit
        
        print(f"Initialized {self.__class__.__name__} with model: {self.model_name}")
        print(f"Analysis type: {self.analysis_type}")
        print(f"Using plots: {self.use_plots}")
    
    def _get_system_message(self) -> str:
        """Get the system message for the auditor. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _get_system_message")
    
    def _generate_audit_prompt(self, question: str, answer: str, data_support: str,
                              well_names: List[str], formation_name: str,
                              main_category: str, sub_category: str, wells_context_str: str,
                              has_multi_well_focus_q: bool, has_multi_well_focus_a: bool,
                              wells_mentioned_in_answer: int, plot_info: str,
                              wells_with_plots: List[str],
                              complete_wells_data_for_audit: Dict[str, Any]) -> str:
        """Generate the audit prompt. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement _generate_audit_prompt")
    
    def audit_multi_well_qa_pair(self, qa_pair: Dict[str, Any], 
                                context_data: Dict[str, Any],
                                main_category: str, sub_category: str) -> Dict[str, Any]:
        """Audit a multi-well QA pair. To be implemented by subclasses."""
        raise NotImplementedError("Subclasses must implement audit_multi_well_qa_pair")
    
    def _extract_audit_components(self, content: str) -> Dict[str, Any]:
        """Extract components from audit response content."""
        import re
        
        audit_result = {"audit_content": content}
        
        # Extract verdict
        verdict_match = re.search(r"OVERALL_VERDICT:\s*(\w+)", content, re.IGNORECASE)
        if verdict_match:
            verdict = verdict_match.group(1).lower()
            if verdict in ["keep", "revise", "discard"]:
                audit_result["overall_verdict"] = verdict
            else:
                audit_result["overall_verdict"] = "discard"
        else:
            audit_result["overall_verdict"] = "discard"
        
        # Extract specific assessments - base set
        assessments = [
            "MULTI_WELL_FOCUS_ASSESSMENT",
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
            assessments.insert(1, "PLOT_VALIDATION_ASSESSMENT")
        
        for assessment in assessments:
            pattern = rf"{assessment}:\s*(.+?)(?=\n[A-Z_]+:|$)"
            match = re.search(pattern, content, re.IGNORECASE | re.DOTALL)
            if match:
                audit_result[assessment.lower()] = match.group(1).strip()
        
        return audit_result
    
    def _validate_audit_result(self, audit_result: Dict[str, Any]) -> Dict[str, Any]:
        """Validate and clean up audit result."""
        # Ensure we have a valid verdict
        if audit_result.get("overall_verdict") not in ["keep", "revise", "discard"]:
            audit_result["overall_verdict"] = "discard"
            audit_result["audit_validation_note"] = "Invalid or missing verdict, defaulted to discard"
        
        # Extract revision instructions if verdict is revise
        if audit_result.get("overall_verdict") == "revise":
            revision_instructions = audit_result.get("suggested_answer_revision_if_needed", "")
            if revision_instructions:
                audit_result["suggested_answer_revision_if_needed"] = revision_instructions
            else:
                audit_result["suggested_answer_revision_if_needed"] = "Revision needed but no specific instructions provided"
        
        return audit_result
