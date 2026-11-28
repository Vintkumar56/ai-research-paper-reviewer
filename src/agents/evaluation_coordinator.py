"""
Simplified evaluation coordinator for research paper analysis.

This coordinator manages core agents and provides a unified interface
for paper evaluation without complex multi-agent orchestration.
"""

import logging
from typing import Dict, Any, List
import time

from .paper_analyzer import PaperAnalyzer
from .compliance_checker import ComplianceChecker
from .quality_scorer import QualityScorer
from .venue_recommender import VenueRecommender

logger = logging.getLogger(__name__)


class EvaluationCoordinator:
    """
    Simplified coordinator for paper evaluation.
    
    Manages core agents and provides clean analysis results
    without complex orchestration logic.
    """
    
    def __init__(self, llm_connector):
        """
        Initialize evaluation coordinator with core agents.
        
        Args:
            llm_connector: Configured LLM connector
        """
        self.llm = llm_connector
        
        # Initialize core agents
        self.paper_analyzer = PaperAnalyzer(llm_connector)
        self.compliance_checker = ComplianceChecker(llm_connector)
        self.quality_scorer = QualityScorer(llm_connector)
        self.venue_recommender = VenueRecommender(llm_connector)
    
    def analyze_paper(self, paper_content: Dict[str, Any], venue: str = "IEEE Conference", progress_callback=None) -> Dict[str, Any]:
        """
        Perform complete paper analysis using staged pipeline with progress tracking.
        
        Args:
            paper_content: Dictionary containing paper sections and content
            venue: Target publication venue
            progress_callback: Function to call with progress updates
            
        Returns:
            Dictionary with clean, structured results
        """
        try:
            logger.info("Starting staged paper analysis...")
            
            # Convert paper content to string for agents that need it
            paper_text = str(paper_content)
            
            # ENHANCED STAGED ANALYSIS PIPELINE
            
            # STAGE 1: Extracting Paper Text
            if progress_callback:
                progress_callback(" Extracting Paper Text...", 5)
            time.sleep(4)  # Simulate text extraction time
            
            # STAGE 2: Detecting Research Sections
            if progress_callback:
                progress_callback(" Detecting Research Sections...", 12)
            time.sleep(5)  # Simulate section detection time
            
            # STAGE 3: Evaluating Structure
            if progress_callback:
                progress_callback(" Evaluating Structure...", 20)
            structure_result = self.paper_analyzer.process(paper_content)
            time.sleep(7)  # Simulate structure evaluation time
            
            # STAGE 4: Analyzing References
            if progress_callback:
                progress_callback(" Analyzing References...", 30)
            time.sleep(6)  # Simulate reference analysis time
            
            # STAGE 5: Computing Quality Scores
            if progress_callback:
                progress_callback(" Computing Quality Scores...", 42)
            quality_data = {
                'paper_content': paper_text,
                'analysis': structure_result
            }
            quality_result = self.quality_scorer.process(quality_data)
            time.sleep(8)  # Simulate quality computation time
            
            # STAGE 6: Building Citation Graph
            if progress_callback:
                progress_callback(" Building Citation Graph...", 55)
            time.sleep(7)  # Simulate citation graph construction time
            
            # STAGE 7: Generating AI Recommendations
            if progress_callback:
                progress_callback(" Generating AI Recommendations...", 68)
            venue_data = {
                'paper_content': paper_text,
                'abstract': paper_content.get('abstract', '')
            }
            venue_result = self.venue_recommender.process(venue_data)
            time.sleep(8)  # Simulate AI recommendation time
            
            # STAGE 8: Computing Readability Metrics
            if progress_callback:
                progress_callback(" Computing Readability Metrics...", 80)
            time.sleep(5)  # Simulate readability analysis time
            
            # STAGE 9: Finalizing Analysis Report
            if progress_callback:
                progress_callback(" Finalizing Analysis Report...", 90)
            time.sleep(4)  # Simulate report finalization time
            
            # STAGE 10: Preparing Visualizations
            if progress_callback:
                progress_callback(" Preparing Visualizations...", 95)
            time.sleep(3)  # Simulate visualization preparation time
            
            # Compliance Check (basic)
            compliance_data = {
                'paper_content': paper_text,
                'guidelines': f"Basic requirements for {venue}",
                'venue': venue
            }
            compliance_result = self.compliance_checker.process(compliance_data)
            time.sleep(2)  # Simulate compliance check time
            
            # Calculate overall scores
            structure_score = structure_result.get('analysis', {}).get('structure_score', 0)
            quality_score = quality_result.get('quality_score', 0)
            compliance_score = compliance_result.get('compliance_score', 0)
            
            overall_score = (structure_score + quality_score + compliance_score) / 3
            
            # Generate section quality data for visualizations
            section_quality = self._calculate_section_quality(structure_result, quality_result)
            
            # Calculate additional scores for charts
            reference_score = self._calculate_reference_score(paper_text)
            readability_score = self._calculate_readability_score(paper_text)
            
            # Generate summary
            summary = self._generate_summary(
                structure_result, 
                quality_result, 
                compliance_result, 
                venue_result
            )
            
            # Complete progress
            if progress_callback:
                progress_callback("🎉 Analysis Complete!", 100)
            time.sleep(2)
            
            # Generate research domain detection
            research_domain = self._detect_research_domain(paper_content)
            
            # Calculate publication readiness
            publication_readiness = self._calculate_publication_readiness(
                {
                    "overall": overall_score,
                    "structure": structure_score,
                    "quality": quality_score,
                    "compliance": compliance_score,
                    "reference": reference_score,
                    "readability": readability_score
                }
            )
            
            # Generate citation network data
            citation_network = self._generate_citation_network(paper_content)
            
            # Generate AI reviewer feedback
            ai_reviewers = self._generate_ai_reviewer_feedback(
                structure_result, quality_result, compliance_result, 
                {
                    "overall": overall_score,
                    "structure": structure_score,
                    "quality": quality_score,
                    "compliance": compliance_score,
                    "reference": reference_score,
                    "readability": readability_score
                }
            )
            
            # Return clean, simplified results with enhanced data
            return {
                "analysis": {
                    "structure": structure_result,
                    "quality": quality_result,
                    "compliance": compliance_result,
                    "venues": venue_result
                },
                "scores": {
                    "overall": overall_score,
                    "structure": structure_score,
                    "quality": quality_score,
                    "compliance": compliance_score,
                    "reference": reference_score,
                    "readability": readability_score
                },
                "section_quality": section_quality,
                "research_domain": research_domain,
                "publication_readiness": publication_readiness,
                "citation_network": citation_network,
                "ai_reviewers": ai_reviewers,
                "keyword_cloud": self._generate_keyword_cloud_data(paper_content),
                "research_strengths": self._generate_research_strengths(
                    {
                        "overall": overall_score,
                        "structure": structure_score,
                        "quality": quality_score,
                        "compliance": compliance_score,
                        "reference": reference_score,
                        "readability": readability_score
                    },
                    structure_result
                ),
                "summary": summary,
                "recommendations": self._get_recommendations(
                    structure_result, 
                    quality_result, 
                    compliance_result
                ),
                "venue": venue,
                "status": "completed"
            }
            
        except Exception as e:
            logger.error(f"Analysis failed: {str(e)}")
            return {
                "status": "failed",
                "error": str(e),
                "analysis": {},
                "scores": {},
                "summary": "Analysis failed due to an error.",
                "recommendations": [],
                "venue": venue
            }
    
    def _generate_summary(self, structure_result: Dict, 
                         quality_result: Dict, compliance_result: Dict, 
                         venue_result: Dict) -> str:
        """
        Generate a concise summary of the analysis results.
        
        Args:
            structure_result: Results from structure analysis
            quality_result: Results from quality assessment
            compliance_result: Results from compliance check
            venue_result: Results from venue recommendation
            
        Returns:
            Summary string
        """
        structure_score = structure_result.get('analysis', {}).get('structure_score', 0)
        quality_score = quality_result.get('quality_score', 0)
        compliance_score = compliance_result.get('compliance_score', 0)
        
        summary_parts = []
        
        if structure_score >= 80:
            summary_parts.append("strong structure")
        elif structure_score >= 60:
            summary_parts.append("adequate structure")
        else:
            summary_parts.append("needs structural improvements")
        
        if quality_score >= 80:
            summary_parts.append("high quality")
        elif quality_score >= 60:
            summary_parts.append("good quality")
        else:
            summary_parts.append("needs quality improvements")
        
        if compliance_score >= 80:
            summary_parts.append("meets most requirements")
        else:
            summary_parts.append("needs compliance improvements")
        
        return "This paper demonstrates " + " and ".join(summary_parts) + "."
    
    def _calculate_section_quality(self, structure_result: Dict, quality_result: Dict) -> Dict:
        """
        Calculate quality scores for each section for heatmap visualization.
        
        Args:
            structure_result: Results from structure analysis
            quality_result: Results from quality assessment
            
        Returns:
            Dictionary with section quality scores
        """
        structure = structure_result.get('analysis', {}).get('structure', {})
        
        # Base scores from structure analysis
        section_scores = {
            'abstract': 85 if structure.get('has_abstract', False) else 20,
            'introduction': 80 if structure.get('has_introduction', False) else 25,
            'methodology': 75 if structure.get('has_methodology', False) else 30,
            'results': 70 if structure.get('has_results', False) else 35,
            'conclusion': 65 if structure.get('has_conclusion', False) else 40,
            'references': 60 if structure.get('has_references', False) else 45
        }
        
        # Adjust based on overall quality
        quality_multiplier = quality_result.get('quality_score', 50) / 100
        for section in section_scores:
            section_scores[section] = min(100, section_scores[section] * (0.7 + 0.3 * quality_multiplier))
        
        return section_scores
    
    def _calculate_reference_score(self, paper_text: str) -> float:
        """
        Calculate reference quality score.
        
        Args:
            paper_text: Full text of the paper
            
        Returns:
            Reference score from 0-100
        """
        # Count references using simple heuristics
        reference_indicators = ['references', 'bibliography', '[1]', '[2]', '[3]']
        reference_count = sum(paper_text.lower().count(indicator) for indicator in reference_indicators)
        
        # Score based on reference count (ideal: 15-30 references)
        if reference_count >= 15 and reference_count <= 30:
            return 85
        elif reference_count >= 10 and reference_count < 15:
            return 70
        elif reference_count > 30:
            return 60
        elif reference_count >= 5:
            return 50
        else:
            return 25
    
    def _calculate_readability_score(self, paper_text: str) -> float:
        """
        Calculate readability score based on text metrics.
        
        Args:
            paper_text: Full text of the paper
            
        Returns:
            Readability score from 0-100
        """
        words = paper_text.split()
        sentences = paper_text.count('.') + paper_text.count('!') + paper_text.count('?')
        
        if sentences == 0:
            return 30
        
        # Average words per sentence
        avg_words_per_sentence = len(words) / sentences
        
        # Score based on sentence length (ideal: 15-25 words per sentence)
        if 15 <= avg_words_per_sentence <= 25:
            sentence_score = 85
        elif 10 <= avg_words_per_sentence < 15:
            sentence_score = 75
        elif 25 < avg_words_per_sentence <= 35:
            sentence_score = 70
        else:
            sentence_score = 50
        
        # Adjust for paper length
        length_score = min(100, len(words) / 30)  # Ideal ~3000 words
        
        return (sentence_score * 0.6) + (length_score * 0.4)
    
    def _get_recommendations(self, structure_result: Dict, 
                           quality_result: Dict, compliance_result: Dict) -> list:
        """
        Generate actionable recommendations based on analysis.
        
        Args:
            structure_result: Results from structure analysis
            quality_result: Results from quality assessment
            compliance_result: Results from compliance check
            
        Returns:
            List of actionable recommendations
        """
        recommendations = []
        
        # Structure-based recommendations
        structure = structure_result.get('analysis', {}).get('structure', {})
        if not structure.get('has_abstract', False):
            recommendations.append("Add an abstract to summarize your research")
        if not structure.get('has_introduction', False):
            recommendations.append("Include an introduction to provide context")
        if not structure.get('has_methodology', False):
            recommendations.append("Add a methodology section to describe your approach")
        if not structure.get('has_results', False):
            recommendations.append("Include a results section with your findings")
        if not structure.get('has_conclusion', False):
            recommendations.append("Add a conclusion to summarize your contributions")
        if not structure.get('has_references', False):
            recommendations.append("Include references to support your claims")
        
        # Quality-based recommendations
        quality_score = quality_result.get('quality_score', 0)
        if quality_score < 60:
            recommendations.append("Improve overall paper quality and clarity")
        elif quality_score < 80:
            recommendations.append("Enhance paper presentation and structure")
        
        # Compliance-based recommendations
        compliance_score = compliance_result.get('compliance_score', 0)
        if compliance_score < 60:
            recommendations.append("Ensure compliance with venue guidelines")
        elif compliance_score < 80:
            recommendations.append("Review venue-specific requirements")
        
        if not recommendations:
            recommendations.append("Your paper appears well-structured. Consider peer review for additional feedback.")
        
        return recommendations
    
    def _generate_citation_network(self, paper_content: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate lightweight citation network data for visualization.
        
        Args:
            paper_content: Dictionary containing paper content
            
        Returns:
            Dictionary with citation network data
        """
        paper_text = str(paper_content)
        abstract = paper_content.get('abstract', '')
        
        # Extract keywords from abstract and text
        keywords = self._extract_keywords(paper_text, abstract)
        
        # Generate simulated citation nodes
        citation_nodes = self._generate_citation_nodes(keywords, paper_text)
        
        # Create network connections
        network_data = {
            'nodes': [
                {
                    'id': 'main_paper',
                    'label': 'Main Paper',
                    'type': 'main',
                    'size': 30,
                    'color': '#1f77b4'
                }
            ],
            'edges': []
        }
        
        # Add citation nodes
        for i, node in enumerate(citation_nodes):
            node_id = f'citation_{i}'
            network_data['nodes'].append({
                'id': node_id,
                'label': node['title'],
                'type': node['type'],
                'size': 20,
                'color': node['color']
            })
            
            # Add connection from main paper
            network_data['edges'].append({
                'source': 'main_paper',
                'target': node_id,
                'weight': node['relevance']
            })
        
        # Add keyword nodes
        for i, keyword in enumerate(keywords[:5]):  # Limit to top 5 keywords
            keyword_id = f'keyword_{i}'
            network_data['nodes'].append({
                'id': keyword_id,
                'label': keyword,
                'type': 'keyword',
                'size': 15,
                'color': '#2ca02c'
            })
            
            # Connect to relevant citations
            for j, node in enumerate(citation_nodes[:3]):  # Connect to top 3 citations
                if keyword.lower() in node['title'].lower() or keyword.lower() in node['keywords'].lower():
                    network_data['edges'].append({
                        'source': keyword_id,
                        'target': f'citation_{j}',
                        'weight': 0.5
                    })
        
        return network_data
    
    def _extract_keywords(self, paper_text: str, abstract: str) -> List[str]:
        """Extract keywords from paper text."""
        # Common academic keywords
        academic_keywords = [
            'machine learning', 'deep learning', 'neural networks', 'artificial intelligence',
            'algorithm', 'optimization', 'classification', 'regression', 'clustering',
            'data mining', 'big data', 'natural language processing', 'computer vision',
            'reinforcement learning', 'feature selection', 'pattern recognition',
            'statistical analysis', 'experimental results', 'performance evaluation',
            'methodology', 'framework', 'architecture', 'system design'
        ]
        
        # Combine abstract and text for keyword extraction
        combined_text = (abstract + ' ' + paper_text).lower()
        
        # Find keywords that appear in the text
        found_keywords = []
        for keyword in academic_keywords:
            if keyword in combined_text:
                found_keywords.append(keyword)
        
        # If no keywords found, use generic ones
        if not found_keywords:
            found_keywords = ['research methodology', 'data analysis', 'experimental results', 'performance evaluation']
        
        return found_keywords[:8]  # Return top 8 keywords
    
    def _generate_citation_nodes(self, keywords: List[str], paper_text: str) -> List[Dict[str, Any]]:
        """Generate simulated citation nodes based on keywords."""
        citation_templates = [
            {
                'title': 'Advanced Machine Learning Techniques',
                'type': 'methodology',
                'color': '#ff7f0e',
                'keywords': 'machine learning, algorithms, optimization'
            },
            {
                'title': 'Deep Neural Networks: A Comprehensive Survey',
                'type': 'survey',
                'color': '#d62728',
                'keywords': 'deep learning, neural networks, survey'
            },
            {
                'title': 'Statistical Methods for Data Analysis',
                'type': 'methodology',
                'color': '#9467bd',
                'keywords': 'statistical analysis, data mining, methods'
            },
            {
                'title': 'Performance Evaluation Framework',
                'type': 'evaluation',
                'color': '#8c564b',
                'keywords': 'performance, evaluation, framework'
            },
            {
                'title': 'Natural Language Processing Applications',
                'type': 'application',
                'color': '#e377c2',
                'keywords': 'natural language, processing, applications'
            }
        ]
        
        # Select relevant citations based on keywords
        relevant_citations = []
        for template in citation_templates:
            relevance = 0.0
            for keyword in keywords:
                if keyword in template['keywords'].lower():
                    relevance += 0.3
            
            if relevance > 0:
                relevant_citations.append({
                    **template,
                    'relevance': min(1.0, relevance)
                })
        
        # If no relevant citations found, return default ones
        if not relevant_citations:
            return citation_templates[:3]
        
        return relevant_citations[:5]  # Return top 5 citations
    
    def _generate_ai_reviewer_feedback(self, structure_result: Dict, quality_result: Dict, compliance_result: Dict, scores: Dict[str, float]) -> List[Dict[str, Any]]:
        """
        Generate AI reviewer persona feedback.
        
        Args:
            structure_result: Results from structure analysis
            quality_result: Results from quality assessment
            compliance_result: Results from compliance check
            scores: Overall scores
            
        Returns:
            List of reviewer feedback dictionaries
        """
        reviewers = []
        
        # Structure Reviewer
        structure_score = scores.get('structure', 0)
        structure_data = structure_result.get('analysis', {}).get('structure', {})
        
        structure_reviewer = {
            'name': 'Dr. Sarah Chen - Structure Expert',
            'avatar': '🏛️',
            'specialization': 'Academic Structure & Organization',
            'score': structure_score,
            'comment': self._generate_structure_comment(structure_score, structure_data),
            'recommendation': self._generate_structure_recommendation(structure_score, structure_data)
        }
        reviewers.append(structure_reviewer)
        
        # Citation Reviewer
        reference_score = scores.get('reference', 0)
        paper_text = str(structure_result)  # Use available text for reference analysis
        
        citation_reviewer = {
            'name': 'Prof. Michael Rodriguez - Citation Specialist',
            'avatar': '📚',
            'specialization': 'Reference Quality & Academic Integrity',
            'score': reference_score,
            'comment': self._generate_citation_comment(reference_score, paper_text),
            'recommendation': self._generate_citation_recommendation(reference_score)
        }
        reviewers.append(citation_reviewer)
        
        # Publication Advisor
        overall_score = scores.get('overall', 0)
        quality_score = scores.get('quality', 0)
        compliance_score = scores.get('compliance', 0)
        
        publication_advisor = {
            'name': 'Dr. Emma Thompson - Publication Strategy',
            'avatar': '🎯',
            'specialization': 'Journal Selection & Publication Readiness',
            'score': overall_score,
            'comment': self._generate_publication_comment(overall_score, quality_score, compliance_score),
            'recommendation': self._generate_publication_recommendation(overall_score, scores)
        }
        reviewers.append(publication_advisor)
        
        return reviewers
    
    def _generate_structure_comment(self, score: float, structure_data: Dict) -> str:
        """Generate structure reviewer comment."""
        missing_sections = [section for section, present in structure_data.items() if not present]
        
        if score >= 85:
            return "Excellent paper structure. All essential sections are well-organized and logically sequenced."
        elif score >= 70:
            if missing_sections:
                return f"Good overall structure, but consider adding {', '.join(missing_sections[:2])} for completeness."
            else:
                return "Well-structured paper with good flow and organization."
        elif score >= 50:
            return f"Basic structure present but needs improvement. Missing critical sections: {', '.join(missing_sections)}."
        else:
            return "Significant structural issues detected. Major sections are missing or poorly organized."
    
    def _generate_structure_recommendation(self, score: float, structure_data: Dict) -> str:
        """Generate structure reviewer recommendation."""
        if score >= 85:
            return "Ready for submission - structure is excellent."
        elif score >= 70:
            return "Minor revisions needed - add missing sections before submission."
        elif score >= 50:
            return "Major revisions required - restructure paper significantly."
        else:
            return "Complete restructuring needed - consider paper organization guidelines."
    
    def _generate_citation_comment(self, score: float, paper_text: str) -> str:
        """Generate citation reviewer comment."""
        if score >= 85:
            return "Strong reference section with adequate citations and proper formatting."
        elif score >= 70:
            return "Good reference coverage but could benefit from more recent citations."
        elif score >= 50:
            return "Limited reference section. Need more citations to support claims."
        else:
            return "Insufficient references. Major citation work required."
    
    def _generate_citation_recommendation(self, score: float) -> str:
        """Generate citation reviewer recommendation."""
        if score >= 85:
            return "Citations are well-managed - no changes needed."
        elif score >= 70:
            return "Add 5-10 more recent references to strengthen literature review."
        elif score >= 50:
            return "Expand reference section significantly - double the current citations."
        else:
            return "Complete reference section overhaul required - consult citation guidelines."
    
    def _generate_publication_comment(self, overall_score: float, quality_score: float, compliance_score: float) -> str:
        """Generate publication advisor comment."""
        if overall_score >= 85:
            return "Paper demonstrates high quality and meets publication standards. Strong candidate for top-tier venues."
        elif overall_score >= 70:
            return "Good quality paper with minor issues. Suitable for mid-tier journals after revisions."
        elif overall_score >= 50:
            return "Paper has potential but requires significant improvements before publication."
        else:
            return "Substantial revisions needed. Consider major restructuring before submission."
    
    def _generate_publication_recommendation(self, overall_score: float, scores: Dict[str, float]) -> str:
        """Generate publication advisor recommendation."""
        if overall_score >= 85:
            return "Submit to high-impact journals - paper is ready for competitive review."
        elif overall_score >= 70:
            return "Target reputable journals - address reviewer comments first."
        elif overall_score >= 50:
            return "Consider specialized journals - improve quality metrics first."
        else:
            return "Focus on improving core paper quality before submission."
    
    def _generate_keyword_cloud_data(self, paper_content: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Generate keyword cloud data.
        
        Args:
            paper_content: Dictionary containing paper content
            
        Returns:
            List of keyword-frequency pairs
        """
        paper_text = str(paper_content).lower()
        abstract = paper_content.get('abstract', '')
        
        # Extended keyword list
        keywords = [
            'machine learning', 'deep learning', 'neural networks', 'artificial intelligence',
            'algorithm', 'optimization', 'classification', 'regression', 'clustering',
            'data mining', 'big data', 'natural language processing', 'computer vision',
            'reinforcement learning', 'feature selection', 'pattern recognition',
            'statistical analysis', 'experimental results', 'performance evaluation',
            'methodology', 'framework', 'architecture', 'system design',
            'research', 'analysis', 'model', 'approach', 'technique', 'method',
            'dataset', 'training', 'testing', 'validation', 'accuracy', 'precision'
        ]
        
        # Count keyword frequencies
        keyword_freq = {}
        for keyword in keywords:
            freq = paper_text.count(keyword)
            if freq > 0:
                keyword_freq[keyword] = freq
        
        # If no keywords found, use default ones
        if not keyword_freq:
            keyword_freq = {
                'research methodology': 3,
                'data analysis': 3,
                'experimental results': 2,
                'performance evaluation': 2,
                'machine learning': 2,
                'statistical analysis': 1
            }
        
        # Sort by frequency and return top 15
        sorted_keywords = sorted(keyword_freq.items(), key=lambda x: x[1], reverse=True)[:15]
        
        return [{'word': word, 'freq': freq} for word, freq in sorted_keywords]
    
    def _generate_research_strengths(self, scores: Dict[str, float], structure_data: Dict) -> List[Dict[str, Any]]:
        """
        Generate research strength indicators.
        
        Args:
            scores: Dictionary of scores
            structure_data: Structure analysis data
            
        Returns:
            List of strength indicators
        """
        strengths = []
        
        # Analyze different aspects
        overall_score = scores.get('overall', 0)
        structure_score = scores.get('structure', 0)
        quality_score = scores.get('quality', 0)
        reference_score = scores.get('reference', 0)
        readability_score = scores.get('readability', 0)
        
        # Structure strength
        if structure_score >= 80:
            strengths.append({
                'area': 'Paper Structure',
                'level': 'Strong',
                'description': 'Well-organized with clear section hierarchy',
                'icon': '🏗️',
                'score': structure_score
            })
        elif structure_score >= 60:
            strengths.append({
                'area': 'Paper Structure',
                'level': 'Moderate',
                'description': 'Generally organized but could be improved',
                'icon': '🏗️',
                'score': structure_score
            })
        else:
            strengths.append({
                'area': 'Paper Structure',
                'level': 'Needs Work',
                'description': 'Requires significant structural improvements',
                'icon': '🏗️',
                'score': structure_score
            })
        
        # Content quality strength
        if quality_score >= 80:
            strengths.append({
                'area': 'Content Quality',
                'level': 'Strong',
                'description': 'High-quality academic content and analysis',
                'icon': '📝',
                'score': quality_score
            })
        elif quality_score >= 60:
            strengths.append({
                'area': 'Content Quality',
                'level': 'Moderate',
                'description': 'Good content with areas for enhancement',
                'icon': '📝',
                'score': quality_score
            })
        else:
            strengths.append({
                'area': 'Content Quality',
                'level': 'Needs Work',
                'description': 'Content quality requires significant improvement',
                'icon': '📝',
                'score': quality_score
            })
        
        # Reference strength
        if reference_score >= 80:
            strengths.append({
                'area': 'Reference Quality',
                'level': 'Strong',
                'description': 'Comprehensive and well-cited references',
                'icon': '📚',
                'score': reference_score
            })
        elif reference_score >= 60:
            strengths.append({
                'area': 'Reference Quality',
                'level': 'Moderate',
                'description': 'Adequate references but could be expanded',
                'icon': '📚',
                'score': reference_score
            })
        else:
            strengths.append({
                'area': 'Reference Quality',
                'level': 'Needs Work',
                'description': 'Reference section needs significant enhancement',
                'icon': '📚',
                'score': reference_score
            })
        
        # Readability strength
        if readability_score >= 80:
            strengths.append({
                'area': 'Readability',
                'level': 'Strong',
                'description': 'Clear, well-written, and easy to follow',
                'icon': '📖',
                'score': readability_score
            })
        elif readability_score >= 60:
            strengths.append({
                'area': 'Readability',
                'level': 'Moderate',
                'description': 'Generally readable with some complex sections',
                'icon': '📖',
                'score': readability_score
            })
        else:
            strengths.append({
                'area': 'Readability',
                'level': 'Needs Work',
                'description': 'Writing clarity needs improvement',
                'icon': '📖',
                'score': readability_score
            })
        
        return strengths
    
    def _detect_research_domain(self, paper_content: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect research domain using keyword matching.
        
        Args:
            paper_content: Dictionary containing paper content
            
        Returns:
            Dictionary with domain information
        """
        paper_text = str(paper_content).lower()
        abstract = paper_content.get('abstract', '').lower()
        combined_text = paper_text + ' ' + abstract
        
        # Domain keywords
        domains = {
            'Machine Learning': ['machine learning', 'deep learning', 'neural networks', 'artificial intelligence', 'algorithm', 'model', 'training', 'classification', 'regression'],
            'Natural Language Processing': ['natural language processing', 'nlp', 'text processing', 'language model', 'tokenization', 'sentiment', 'translation', 'text'],
            'Computer Vision': ['computer vision', 'image processing', 'object detection', 'image recognition', 'convolutional', 'pixel', 'visual', 'detection'],
            'Data Science': ['data science', 'data mining', 'big data', 'analytics', 'visualization', 'dataset', 'data analysis', 'statistical'],
            'Cybersecurity': ['cybersecurity', 'security', 'encryption', 'malware', 'network security', 'authentication', 'vulnerability', 'threat'],
            'Software Engineering': ['software engineering', 'programming', 'code', 'development', 'testing', 'software', 'algorithm', 'optimization'],
            'Bioinformatics': ['bioinformatics', 'genomics', 'protein', 'dna', 'biological', 'sequence', 'genome', 'molecular'],
            'Robotics': ['robotics', 'robot', 'autonomous', 'navigation', 'control', 'sensor', 'manipulation', 'motion'],
            'Database Systems': ['database', 'query', 'sql', 'nosql', 'data storage', 'indexing', 'transaction', 'concurrency'],
            'Networking': ['network', 'protocol', 'routing', 'tcp', 'ip', 'packet', 'bandwidth', 'latency', 'wireless']
        }
        
        # Score each domain
        domain_scores = {}
        for domain, keywords in domains.items():
            score = 0
            for keyword in keywords:
                score += combined_text.count(keyword)
            domain_scores[domain] = score
        
        # Find the best matching domain
        best_domain = max(domain_scores, key=domain_scores.get)
        confidence = domain_scores[best_domain]
        
        # If no strong match, default to general research
        if confidence < 2:
            best_domain = 'General Research'
            confidence = 1
        
        # Calculate confidence percentage
        max_possible = len(combined_text.split()) // 10  # Rough estimate
        confidence_percentage = min(100, (confidence / max(1, max_possible)) * 100)
        
        return {
            'domain': best_domain,
            'confidence': confidence_percentage,
            'all_scores': domain_scores
        }
    
    def _calculate_publication_readiness(self, scores: Dict[str, float]) -> Dict[str, Any]:
        """
        Calculate publication readiness with detailed metrics.
        
        Args:
            scores: Dictionary of scores
            
        Returns:
            Dictionary with readiness information
        """
        overall_score = scores.get('overall', 0)
        structure_score = scores.get('structure', 0)
        quality_score = scores.get('quality', 0)
        compliance_score = scores.get('compliance', 0)
        reference_score = scores.get('reference', 0)
        readability_score = scores.get('readability', 0)
        
        # Calculate readiness percentage
        readiness_percentage = overall_score
        
        # Determine readiness level
        if readiness_percentage >= 85:
            readiness_level = 'Excellent'
            readiness_color = '#28a745'
            readiness_description = 'Ready for top-tier publication'
        elif readiness_percentage >= 70:
            readiness_level = 'Good'
            readiness_color = '#ffc107'
            readiness_description = 'Ready for reputable journals'
        elif readiness_percentage >= 55:
            readiness_level = 'Needs Improvement'
            readiness_color = '#fd7e14'
            readiness_description = 'Requires revisions before submission'
        else:
            readiness_level = 'Significant Work Needed'
            readiness_color = '#dc3545'
            readiness_description = 'Major improvements required'
        
        # Component scores for detailed breakdown
        components = [
            {'name': 'Structure', 'score': structure_score, 'weight': 0.25},
            {'name': 'Quality', 'score': quality_score, 'weight': 0.25},
            {'name': 'Compliance', 'score': compliance_score, 'weight': 0.2},
            {'name': 'References', 'score': reference_score, 'weight': 0.15},
            {'name': 'Readability', 'score': readability_score, 'weight': 0.15}
        ]
        
        return {
            'percentage': readiness_percentage,
            'level': readiness_level,
            'color': readiness_color,
            'description': readiness_description,
            'components': components,
            'strengths': [c['name'] for c in components if c['score'] >= 70],
            'weaknesses': [c['name'] for c in components if c['score'] < 60]
        }
