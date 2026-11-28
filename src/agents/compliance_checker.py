"""
Clean Compliance Checker for venue guidelines.
"""

from typing import Dict, Any
import logging
from utils.llm_connector import LLMConnector

logger = logging.getLogger(__name__)

class ComplianceChecker:
    """
    Simple compliance checker for venue guidelines.
    
    Checks if paper meets basic submission requirements
    for target publication venues.
    """
    
    def __init__(self, llm_connector: LLMConnector):
        """
        Initialize the Compliance Checker.
        
        Args:
            llm_connector: Configured LLM connector
        """
        self.llm = llm_connector
    
    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Check paper compliance with venue guidelines.
        
        Args:
            data: Dictionary containing paper_content, guidelines, and venue
            
        Returns:
            Dictionary with compliance results
        """
        try:
            logger.info(f"Checking compliance for venue guidelines...")
            
            paper_text = data.get('paper_content', '')
            guidelines = data.get('guidelines', '')
            venue = data.get('venue', 'IEEE Conference')
            
            text = paper_text.lower()
            
            # Basic compliance checks
            compliance_checks = {
                'has_abstract': 'abstract' in text[:1000],
                'has_references': 'references' in text or 'bibliography' in text,
                'word_count_adequate': len(paper_text.split()) >= 2000,
                'structured_format': self._check_structure(text)
            }
            
            # Calculate compliance score
            compliance_score = sum(compliance_checks.values()) / len(compliance_checks) * 100
            
            return {
                'compliance_report': f"Paper meets {sum(compliance_checks.values())} out of {len(compliance_checks)} basic compliance requirements for {venue}.",
                'compliance_score': compliance_score,
                'checks': compliance_checks,
                'guidelines': guidelines
            }
            
        except Exception as e:
            logger.error(f"Compliance check failed: {str(e)}")
            return {
                'compliance_report': f"Compliance check failed: {str(e)}",
                'compliance_score': 0,
                'checks': {},
                'guidelines': data.get('guidelines', ''),
                'error': str(e)
            }
    
    def check(self, paper_text: str, guidelines: str) -> Dict[str, Any]:
        """
        Check paper compliance with venue guidelines.
        
        Args:
            paper_text: Full text content of the research paper
            guidelines: Venue submission guidelines
            
        Returns:
            Dictionary with compliance results
        """
        try:
            logger.info(f"Checking compliance for venue guidelines...")
            
            text = paper_text.lower()
            
            # Basic compliance checks
            compliance_checks = {
                'has_abstract': 'abstract' in text[:1000],
                'has_references': 'references' in text or 'bibliography' in text,
                'word_count_adequate': len(paper_text.split()) >= 2000,
                'structured_format': self._check_structure(text)
            }
            
            # Calculate compliance score
            compliance_score = sum(compliance_checks.values()) / len(compliance_checks) * 100
            
            return {
                'compliance_report': f"Paper meets {sum(compliance_checks.values())} out of {len(compliance_checks)} basic compliance requirements.",
                'compliance_score': compliance_score,
                'checks': compliance_checks,
                'guidelines': guidelines
            }
            
        except Exception as e:
            logger.error(f"Compliance check failed: {str(e)}")
            return {
                'error': str(e),
                'compliance_report': "Compliance check failed",
                'compliance_score': 0,
                'checks': {},
                'guidelines': guidelines
            }
    
    def _check_structure(self, text: str) -> bool:
        """
        Check if paper has proper structure.
        
        Args:
            text: Full text content of the paper
            
        Returns:
            True if paper appears to have proper structure
        """
        # Simple structure check - looks for common academic paper patterns
        has_intro = 'introduction' in text
        has_method = 'methodology' in text or 'method' in text
        has_results = 'results' in text
        has_conclusion = 'conclusion' in text
        
        return has_intro and has_method and has_results and has_conclusion
