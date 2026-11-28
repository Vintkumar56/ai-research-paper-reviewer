"""
Clean Paper Analyzer for basic structure analysis.
"""

from typing import Dict, Any
import logging
from utils.llm_connector import LLMConnector

logger = logging.getLogger(__name__)

class PaperAnalyzer:
    """
    Simple paper structure analyzer.
    
    Analyzes research papers for basic structural elements
    and provides simple scoring based on section presence.
    """
    
    def __init__(self, llm_connector: LLMConnector):
        """
        Initialize the Paper Analyzer.
        
        Args:
            llm_connector: Configured LLM connector
        """
        self.llm = llm_connector
    
    def process(self, paper_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze paper structure and content.
        
        Args:
            paper_data: Dictionary containing paper sections and content
            
        Returns:
            Dictionary with analysis results
        """
        try:
            logger.info("Analyzing paper structure...")
            
            # Extract text from paper data
            if isinstance(paper_data, dict):
                paper_text = str(paper_data)
            else:
                paper_text = str(paper_data)
            
            text = paper_text.lower()
            
            # Basic structure analysis
            structure = {
                'has_abstract': 'abstract' in text[:1000],
                'has_introduction': 'introduction' in text,
                'has_methodology': 'methodology' in text or 'method' in text,
                'has_results': 'results' in text,
                'has_conclusion': 'conclusion' in text,
                'has_references': 'references' in text or 'bibliography' in text
            }
            
            # Calculate structure score
            structure_score = sum(structure.values()) / len(structure) * 100
            
            return {
                'analysis': {
                    'structure': structure,
                    'structure_score': structure_score,
                    'word_count': len(paper_text.split()),
                    'char_count': len(paper_text),
                    'analysis_summary': f"Paper contains {sum(structure.values())} out of {len(structure)} standard sections."
                }
            }
            
        except Exception as e:
            logger.error(f"Paper analysis failed: {str(e)}")
            return {
                'analysis': {
                    'error': str(e),
                    'structure': {},
                    'structure_score': 0,
                    'word_count': 0,
                    'char_count': 0,
                    'analysis_summary': "Analysis failed"
                }
            }
