"""
Clean Quality Scorer for paper evaluation.
"""

from typing import Dict, Any
import logging
from utils.llm_connector import LLMConnector

logger = logging.getLogger(__name__)

class QualityScorer:
    """
    Simple quality scorer for research papers.
    
    Calculates quality scores based on structure analysis
    and compliance checking results.
    """
    
    def __init__(self, llm_connector: LLMConnector):
        """
        Initialize the Quality Scorer.
        
        Args:
            llm_connector: Configured LLM connector
        """
        self.llm = llm_connector
    
    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate quality score based on analysis and compliance.
        
        Args:
            data: Dictionary containing paper_content and analysis
            
        Returns:
            Dictionary with quality assessment
        """
        try:
            logger.info("Calculating quality score...")
            
            paper_content = data.get('paper_content', '')
            analysis = data.get('analysis', {})
            
            # Extract structure score from analysis
            structure_score = 0
            if isinstance(analysis, dict) and 'analysis' in analysis:
                structure_score = analysis['analysis'].get('structure_score', 0)
            
            # Basic quality metrics
            word_count = len(paper_content.split())
            char_count = len(paper_content)
            
            # Calculate quality scores
            length_score = min(100, (word_count / 3000) * 100)  # Ideal ~3000 words
            structure_score = structure_score
            content_score = min(100, (char_count / 15000) * 100)  # Ideal ~15000 chars
            
            # Calculate overall quality score (weighted average)
            quality_score = (structure_score * 0.4) + (length_score * 0.3) + (content_score * 0.3)
            
            # Quality assessment
            quality_level = "Excellent" if quality_score >= 80 else "Good" if quality_score >= 60 else "Fair" if quality_score >= 40 else "Poor"
            
            return {
                'quality_assessment': f"Paper quality is {quality_level} with score {quality_score:.1f}/100 based on structure, length, and content analysis.",
                'quality_score': quality_score,
                'quality_level': quality_level,
                'metrics': {
                    'word_count': word_count,
                    'char_count': char_count,
                    'length_score': length_score,
                    'structure_score': structure_score,
                    'content_score': content_score
                }
            }
            
        except Exception as e:
            logger.error(f"Quality scoring failed: {str(e)}")
            return {
                'quality_assessment': f"Quality scoring failed: {str(e)}",
                'quality_score': 0,
                'quality_level': "Poor",
                'metrics': {},
                'error': str(e)
            }
    
    def score(self, paper_text: str, analysis_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Alternative method for direct scoring.
        
        Args:
            paper_text: Full text content of the research paper
            analysis_result: Results from structure analysis
            
        Returns:
            Dictionary with quality assessment
        """
        data = {
            'paper_content': paper_text,
            'analysis': analysis_result
        }
        return self.process(data)
    
    def calculate(self, analysis_result: Dict[str, Any], compliance_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Calculate quality score based on analysis and compliance.
        
        Args:
            analysis_result: Results from paper structure analysis
            compliance_result: Results from compliance checking
            
        Returns:
            Dictionary with quality assessment
        """
        try:
            logger.info("Calculating quality score...")
            
            # Extract scores
            structure_score = analysis_result.get('structure_score', 0)
            compliance_score = compliance_result.get('compliance_score', 0)
            
            # Calculate overall quality score (weighted average)
            quality_score = (structure_score * 0.6) + (compliance_score * 0.4)
            
            # Quality assessment
            quality_level = "Excellent" if quality_score >= 80 else "Good" if quality_score >= 60 else "Fair" if quality_score >= 40 else "Poor"
            
            return {
                'quality_score': quality_score,
                'quality_level': quality_level,
                'quality_assessment': f"Paper quality is {quality_level} with score {quality_score}/100 based on structure and compliance analysis."
            }
            
        except Exception as e:
            logger.error(f"Quality scoring failed: {str(e)}")
            return {
                'error': str(e),
                'quality_score': 0,
                'quality_level': "Poor",
                'quality_assessment': "Quality scoring failed"
            }
    
    def calculate_overall_score(self, analysis_result: Dict[str, Any], compliance_result: Dict[str, Any], quality_result: Dict[str, Any]) -> int:
        """
        Calculate overall score for the paper.
        
        Args:
            analysis_result: Results from paper structure analysis
            compliance_result: Results from compliance checking
            quality_result: Results from quality scoring
            
        Returns:
            Overall score from 0-100
        """
        try:
            logger.info("Calculating overall score...")
            
            # Extract individual scores
            structure_score = analysis_result.get('structure_score', 0)
            compliance_score = compliance_result.get('compliance_score', 0)
            quality_score = quality_result.get('quality_score', 0)
            
            # Calculate weighted overall score
            overall_score = int((structure_score * 0.3) + (compliance_score * 0.3) + (quality_score * 0.4))
            
            return overall_score
            
        except Exception as e:
            logger.error(f"Overall score calculation failed: {str(e)}")
            return 0
