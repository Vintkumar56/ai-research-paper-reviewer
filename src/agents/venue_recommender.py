"""
Simplified Venue Recommender for Research Paper Analysis.
"""

from typing import Dict, Any, List
import logging
from utils.llm_connector import LLMConnector

logger = logging.getLogger(__name__)

class VenueRecommender:
    """
    Simplified venue recommender for research papers.
    
    Provides basic venue recommendations based on paper content
    and target venue preferences.
    """
    
    def __init__(self, llm_connector: LLMConnector):
        """
        Initialize the Venue Recommender.
        
        Args:
            llm_connector: Configured LLM connector
        """
        self.llm = llm_connector
        
        # Basic venue database
        self.venues = {
            "IEEE Conference": {
                "type": "conference",
                "field": "general",
                "prestige": "high",
                "requirements": "6-8 pages, IEEE format"
            },
            "ACM Conference": {
                "type": "conference", 
                "field": "computer_science",
                "prestige": "high",
                "requirements": "ACM format, peer review"
            },
            "Springer Journal": {
                "type": "journal",
                "field": "general",
                "prestige": "medium",
                "requirements": "15-25 pages, Springer format"
            },
            "Nature Journal": {
                "type": "journal",
                "field": "science",
                "prestige": "very_high",
                "requirements": "High impact, rigorous review"
            },
            "Science Journal": {
                "type": "journal", 
                "field": "science",
                "prestige": "very_high",
                "requirements": "Breakthrough research"
            }
        }
    
    def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Recommend venues based on paper content.
        
        Args:
            data: Dictionary containing paper_content and abstract
            
        Returns:
            Dictionary with venue recommendations
        """
        try:
            logger.info("Generating venue recommendations...")
            
            paper_content = data.get('paper_content', '')
            abstract = data.get('abstract', '')
            
            # Analyze paper characteristics
            word_count = len(paper_content.split())
            has_math = any(symbol in paper_content for symbol in ['∑', '∫', '∂', '√'])
            has_code = any(keyword in paper_content.lower() for keyword in ['algorithm', 'code', 'implementation'])
            
            # Generate recommendations
            recommendations = []
            
            for venue_name, venue_info in self.venues.items():
                score = self._calculate_venue_score(
                    word_count, has_math, has_code, venue_info
                )
                
                if score > 30:  # Only include relevant venues
                    recommendations.append({
                        'name': venue_name,
                        'type': venue_info['type'],
                        'field': venue_info['field'],
                        'prestige': venue_info['prestige'],
                        'requirements': venue_info['requirements'],
                        'suitability_score': score,
                        'reason': self._get_recommendation_reason(score, venue_info)
                    })
            
            # Sort by suitability score
            recommendations.sort(key=lambda x: x['suitability_score'], reverse=True)
            
            # Generate summary
            if recommendations:
                top_venue = recommendations[0]
                summary = f"Based on analysis, {top_venue['name']} appears most suitable with {top_venue['suitability_score']:.0f}% match."
            else:
                summary = "No specific venue recommendations could be generated."
            
            return {
                'venue_recommendations': summary,
                'recommended_venues': recommendations[:5],  # Top 5
                'analysis': {
                    'word_count': word_count,
                    'has_mathematical_content': has_math,
                    'has_code_content': has_code,
                    'total_venues_analyzed': len(self.venues)
                }
            }
            
        except Exception as e:
            logger.error(f"Venue recommendation failed: {str(e)}")
            return {
                'venue_recommendations': f"Venue recommendation failed: {str(e)}",
                'recommended_venues': [],
                'analysis': {},
                'error': str(e)
            }
    
    def recommend(self, paper_text: str, abstract: str, preferred_venue: str = "IEEE Conference") -> Dict[str, Any]:
        """
        Alternative method for direct recommendations.
        
        Args:
            paper_text: Full text content of the research paper
            abstract: Paper abstract
            preferred_venue: Preferred target venue
            
        Returns:
            Dictionary with venue recommendations
        """
        data = {
            'paper_content': paper_text,
            'abstract': abstract
        }
        return self.process(data)
    
    def _calculate_venue_score(self, word_count: int, has_math: bool, 
                             has_code: bool, venue_info: Dict) -> float:
        """
        Calculate suitability score for a venue.
        
        Args:
            word_count: Paper word count
            has_math: Whether paper contains mathematical content
            has_code: Whether paper contains code/algorithms
            venue_info: Venue information dictionary
            
        Returns:
            Suitability score from 0-100
        """
        score = 50.0  # Base score
        
        # Adjust based on venue type and paper characteristics
        if venue_info['type'] == 'conference':
            if word_count < 5000:  # Conferences prefer shorter papers
                score += 20
            else:
                score -= 10
        
        if venue_info['type'] == 'journal':
            if word_count > 5000:  # Journals prefer longer papers
                score += 20
            else:
                score -= 10
        
        # Field matching
        if has_code and venue_info['field'] == 'computer_science':
            score += 15
        elif has_math and venue_info['field'] == 'science':
            score += 15
        
        # Prestige adjustment
        prestige_multiplier = {
            'very_high': 0.9,  # Harder to get into
            'high': 1.0,
            'medium': 1.1
        }
        
        score *= prestige_multiplier.get(venue_info['prestige'], 1.0)
        
        return min(100, max(0, score))
    
    def _get_recommendation_reason(self, score: float, venue_info: Dict) -> str:
        """
        Generate recommendation reason for a venue.
        
        Args:
            score: Suitability score
            venue_info: Venue information
            
        Returns:
            Recommendation reason string
        """
        if score >= 80:
            return "Excellent match for this venue"
        elif score >= 60:
            return "Good fit for this venue"
        elif score >= 40:
            return "Consider this venue"
        else:
            return "Less suitable for this venue"
