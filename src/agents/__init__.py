"""
Clean agent modules for research paper review system.

This system runs entirely on local Ollama and requires no API keys.
All LLM operations are performed locally using the llama3 model.
"""

from .paper_analyzer import PaperAnalyzer
from .compliance_checker import ComplianceChecker
from .quality_scorer import QualityScorer
from .evaluation_coordinator import EvaluationCoordinator

__all__ = [
    'PaperAnalyzer',
    'ComplianceChecker',
    'QualityScorer',
    'EvaluationCoordinator'
]
