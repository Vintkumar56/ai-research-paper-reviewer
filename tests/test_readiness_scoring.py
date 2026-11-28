"""
Test suite for Pre-Submission Readiness Scoring system.

This test suite validates:
- Readiness scoring calculation and weighting
- Academic quality and compliance score integration
- Readiness level determination and interpretation
- Configurable scoring weights
- Historical tracking and statistics
- Error handling and edge cases
"""

import pytest
import tempfile
import os
from unittest.mock import patch, MagicMock

# Import modules we're testing
from src.scoring import ReadinessScorer, ScoringWeights, ReadinessScore
from src.agents import ReadinessCoordinator, ReadinessEvaluationRequest


class TestScoringWeights:
    """Test cases for ScoringWeights class."""
    
    def test_default_weights(self):
        """Test default weight configuration."""
        weights = ScoringWeights()
        
        # Validate main weights
        assert weights.academic_quality == 0.6
        assert weights.guideline_compliance == 0.4
        
        # Validate academic sub-weights
        assert weights.clarity_weight == 0.25
        assert weights.coherence_weight == 0.25
        assert weights.argument_strength_weight == 0.25
        assert weights.completeness_weight == 0.15
        assert weights.academic_tone_weight == 0.10
        
        # Validate compliance sub-weights
        assert weights.formatting_weight == 0.30
        assert weights.structure_weight == 0.25
        assert weights.citation_weight == 0.20
        assert weights.content_weight == 0.15
        assert weights.venue_specific_weight == 0.10
        
        # Validate severity penalties
        assert weights.critical_penalty == 0.5
        assert weights.high_penalty == 0.3
        assert weights.medium_penalty == 0.15
        assert weights.low_penalty == 0.05
    
    def test_weight_validation(self):
        """Test weight validation."""
        # Valid weights
        valid_weights = ScoringWeights()
        assert valid_weights.validate() is True
        
        # Invalid main weights (don't sum to 1.0)
        invalid_weights = ScoringWeights()
        invalid_weights.academic_quality = 0.7
        invalid_weights.guideline_compliance = 0.4  # Sum = 1.1
        assert invalid_weights.validate() is False
        
        # Invalid academic sub-weights
        invalid_weights = ScoringWeights()
        invalid_weights.clarity_weight = 0.3
        invalid_weights.coherence_weight = 0.3  # Academic sum > 1.0
        assert invalid_weights.validate() is False
        
        # Invalid compliance sub-weights
        invalid_weights = ScoringWeights()
        invalid_weights.formatting_weight = 0.4
        invalid_weights.structure_weight = 0.4  # Compliance sum > 1.0
        assert invalid_weights.validate() is False
    
    def test_custom_weights(self):
        """Test custom weight configuration."""
        custom_weights = ScoringWeights(
            academic_quality=0.7,
            guideline_compliance=0.3,
            clarity_weight=0.3,
            formatting_weight=0.35
        )
        
        assert custom_weights.academic_quality == 0.7
        assert custom_weights.guideline_compliance == 0.3
        assert custom_weights.clarity_weight == 0.3
        assert custom_weights.formatting_weight == 0.35


class TestReadinessScorer:
    """Test cases for ReadinessScorer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.scorer = ReadinessScorer()
    
    def test_scorer_initialization(self):
        """Test scorer initialization."""
        assert self.scorer is not None
        assert isinstance(self.scorer.weights, ScoringWeights)
        assert hasattr(self.scorer, 'READINESS_THRESHOLDS')
        assert hasattr(self.scorer, 'ACCEPTANCE_LIKELIHOOD')
        assert hasattr(self.scorer, 'stats')
    
    def test_readiness_thresholds(self):
        """Test readiness level thresholds."""
        thresholds = self.scorer.READINESS_THRESHOLDS
        
        assert thresholds['excellent'] == 90
        assert thresholds['good'] == 80
        assert thresholds['acceptable'] == 70
        assert thresholds['needs_work'] == 60
        assert thresholds['poor'] == 0
        
        # Test threshold ordering
        assert thresholds['excellent'] > thresholds['good']
        assert thresholds['good'] > thresholds['acceptable']
        assert thresholds['acceptable'] > thresholds['needs_work']
        assert thresholds['needs_work'] > thresholds['poor']
    
    def test_acceptance_likelihood_mapping(self):
        """Test acceptance likelihood mapping."""
        likelihood = self.scorer.ACCEPTANCE_LIKELIHOOD
        
        assert 'excellent' in likelihood
        assert 'good' in likelihood
        assert 'acceptable' in likelihood
        assert 'needs_work' in likelihood
        assert 'poor' in likelihood
        
        # Check that excellent has highest likelihood
        assert 'Very High' in likelihood['excellent']
        assert '85%+' in likelihood['excellent']
    
    def test_calculate_academic_score(self):
        """Test academic quality score calculation."""
        # Mock academic evaluation
        academic_evaluation = {
            'section_evaluations': {
                'abstract': {
                    'criteria_scores': {
                        'clarity': {'score': 85},
                        'coherence': {'score': 80},
                        'argument_strength': {'score': 75},
                        'completeness': {'score': 82},
                        'academic_tone': {'score': 88}
                    }
                },
                'introduction': {
                    'criteria_scores': {
                        'clarity': {'score': 90},
                        'coherence': {'score': 85},
                        'argument_strength': {'score': 80},
                        'completeness': {'score': 78},
                        'academic_tone': {'score': 92}
                    }
                }
            }
        }
        
        score, breakdown = self.scorer._calculate_academic_score(academic_evaluation)
        
        # Validate score
        assert isinstance(score, float)
        assert 0 <= score <= 100
        
        # Validate breakdown
        assert isinstance(breakdown, dict)
        assert 'clarity' in breakdown
        assert 'coherence' in breakdown
        assert 'argument_strength' in breakdown
        assert 'completeness' in breakdown
        assert 'academic_tone' in breakdown
        
        # Check that breakdown values are reasonable
        for criterion, criterion_score in breakdown.items():
            assert 0 <= criterion_score <= 100
    
    def test_calculate_compliance_score(self):
        """Test guideline compliance score calculation."""
        # Mock compliance report
        compliance_report = {
            'section_reports': {
                'abstract': {
                    'violations': [
                        {
                            'violation_type': 'length_violation',
                            'severity': 'high',
                            'description': 'Abstract too long'
                        },
                        {
                            'violation_type': 'citation_violation',
                            'severity': 'critical',
                            'description': 'Abstract contains citations'
                        }
                    ]
                },
                'introduction': {
                    'violations': [
                        {
                            'violation_type': 'structure_violation',
                            'severity': 'medium',
                            'description': 'Missing problem statement'
                        }
                    ]
                }
            }
        }
        
        score, breakdown = self.scorer._calculate_compliance_score(compliance_report)
        
        # Validate score
        assert isinstance(score, float)
        assert 0 <= score <= 100
        
        # Validate breakdown
        assert isinstance(breakdown, dict)
        assert 'formatting' in breakdown
        assert 'structure' in breakdown
        assert 'citation' in breakdown
        assert 'content' in breakdown
        assert 'venue_specific' in breakdown
        
        # Check that breakdown values are reasonable
        for category, category_score in breakdown.items():
            assert 0 <= category_score <= 100
    
    def test_violation_categorization(self):
        """Test violation categorization."""
        test_cases = [
            ('format_length', 'formatting'),
            ('column_format', 'formatting'),
            ('font_size', 'formatting'),
            ('structure_missing', 'structure'),
            ('section_incomplete', 'structure'),
            ('citation_style', 'citation'),
            ('reference_format', 'citation'),
            ('content_abstract', 'content'),
            ('introduction_content', 'content'),
            ('venue_specific_rule', 'venue_specific')
        ]
        
        for violation_type, expected_category in test_cases:
            category = self.scorer._categorize_violation(violation_type)
            assert category == expected_category
    
    def test_severity_penalty_calculation(self):
        """Test severity penalty calculation."""
        penalties = {
            'critical': self.scorer.weights.critical_penalty * 100,
            'high': self.scorer.weights.high_penalty * 100,
            'medium': self.scorer.weights.medium_penalty * 100,
            'low': self.scorer.weights.low_penalty * 100
        }
        
        for severity, expected_penalty in penalties.items():
            penalty = self.scorer._get_severity_penalty(severity)
            assert penalty == expected_penalty
        
        # Test unknown severity (should default to low penalty)
        unknown_penalty = self.scorer._get_severity_penalty('unknown')
        assert unknown_penalty == self.scorer.weights.low_penalty * 100
    
    def test_score_combination(self):
        """Test score combination using weights."""
        # Test with default weights (60% academic, 40% compliance)
        academic_score = 80.0
        compliance_score = 70.0
        
        combined = self.scorer._combine_scores(academic_score, compliance_score)
        expected = (80.0 * 0.6) + (70.0 * 0.4)  # 48 + 28 = 76
        assert combined == expected
        
        # Test with perfect scores
        combined = self.scorer._combine_scores(100.0, 100.0)
        assert combined == 100.0
        
        # Test with zero scores
        combined = self.scorer._combine_scores(0.0, 0.0)
        assert combined == 0.0
    
    def test_readiness_level_determination(self):
        """Test readiness level determination."""
        test_cases = [
            (95, 'excellent'),
            (90, 'excellent'),
            (85, 'good'),
            (80, 'good'),
            (75, 'acceptable'),
            (70, 'acceptable'),
            (65, 'needs_work'),
            (60, 'needs_work'),
            (55, 'poor'),
            (0, 'poor')
        ]
        
        for score, expected_level in test_cases:
            level = self.scorer._determine_readiness_level(score)
            assert level == expected_level
    
    def test_interpretation_generation(self):
        """Test interpretation generation."""
        test_cases = [
            (95, 'excellent'),
            (85, 'good'),
            (75, 'acceptable'),
            (65, 'needs_work'),
            (55, 'poor')
        ]
        
        for score, readiness_level in test_cases:
            interpretation = self.scorer._generate_interpretation(score, readiness_level)
            
            assert isinstance(interpretation, str)
            assert len(interpretation) > 50
            assert str(score) in interpretation
            assert readiness_level in interpretation.lower()
    
    def test_strengths_identification(self):
        """Test strengths identification."""
        academic_breakdown = {
            'clarity': 90,
            'coherence': 85,
            'argument_strength': 75,
            'completeness': 70,
            'academic_tone': 88
        }
        
        compliance_breakdown = {
            'formatting': 95,
            'structure': 80,
            'citation': 85,
            'content': 75,
            'venue_specific': 90
        }
        
        strengths = self.scorer._identify_strengths(academic_breakdown, compliance_breakdown)
        
        assert isinstance(strengths, list)
        assert len(strengths) > 0
        assert len(strengths) <= 5  # Limited to top 5
        
        # Check that high scores are identified as strengths
        strength_text = ' '.join(strengths).lower()
        assert 'clarity' in strength_text or 'formatting' in strength_text
    
    def test_improvement_areas_identification(self):
        """Test improvement areas identification."""
        academic_breakdown = {
            'clarity': 90,
            'coherence': 85,
            'argument_strength': 55,  # Low score
            'completeness': 60,       # Low score
            'academic_tone': 88
        }
        
        compliance_breakdown = {
            'formatting': 95,
            'structure': 65,         # Needs improvement
            'citation': 85,
            'content': 70,           # Needs improvement
            'venue_specific': 90
        }
        
        improvements = self.scorer._identify_improvement_areas(academic_breakdown, compliance_breakdown)
        
        assert isinstance(improvements, list)
        assert len(improvements) > 0
        assert len(improvements) <= 5  # Limited to top 5
        
        # Check that low scores are identified as improvements
        improvement_text = ' '.join(improvements).lower()
        assert 'argument' in improvement_text or 'structure' in improvement_text
    
    def test_priority_actions_generation(self):
        """Test priority actions generation."""
        improvement_areas = [
            'Major improvement needed in argument_strength',
            'Improve clarity',
            'Significant structure compliance issues'
        ]
        
        # Test for different readiness levels
        for readiness_level in ['excellent', 'good', 'acceptable', 'needs_work', 'poor']:
            actions = self.scorer._generate_priority_actions(improvement_areas, readiness_level)
            
            assert isinstance(actions, list)
            assert len(actions) > 0
            assert len(actions) <= 8  # Limited to 8
            
            # Check that actions are relevant to readiness level
            actions_text = ' '.join(actions).lower()
            if readiness_level in ['poor', 'needs_work']:
                assert 'critical' in actions_text or 'major' in actions_text
    
    def test_calculation_explanation(self):
        """Test calculation explanation generation."""
        academic_score = 82.5
        compliance_score = 78.3
        overall_score = 80.7
        
        academic_breakdown = {
            'clarity': 85,
            'coherence': 80,
            'argument_strength': 75,
            'completeness': 82,
            'academic_tone': 88
        }
        
        compliance_breakdown = {
            'formatting': 90,
            'structure': 75,
            'citation': 85,
            'content': 70,
            'venue_specific': 80
        }
        
        explanation = self.scorer._generate_calculation_explanation(
            academic_score, compliance_score, overall_score,
            academic_breakdown, compliance_breakdown
        )
        
        assert isinstance(explanation, str)
        assert len(explanation) > 200
        assert "Score Calculation Explanation" in explanation
        assert str(overall_score) in explanation
        assert str(academic_score) in explanation
        assert str(compliance_score) in explanation
        assert "Weight Calculation" in explanation
    
    def test_complete_readiness_score_calculation(self):
        """Test complete readiness score calculation."""
        # Mock evaluation data
        academic_evaluation = {
            'section_evaluations': {
                'abstract': {
                    'criteria_scores': {
                        'clarity': {'score': 85},
                        'coherence': {'score': 80},
                        'argument_strength': {'score': 75},
                        'completeness': {'score': 82},
                        'academic_tone': {'score': 88}
                    }
                }
            }
        }
        
        compliance_report = {
            'section_reports': {
                'abstract': {
                    'violations': [
                        {
                            'violation_type': 'length_violation',
                            'severity': 'medium',
                            'description': 'Abstract slightly long'
                        }
                    ]
                }
            }
        }
        
        # Calculate readiness score
        score = self.scorer.calculate_readiness_score(
            academic_evaluation=academic_evaluation,
            compliance_report=compliance_report,
            venue="IEEE Conference",
            paper_info={'title': 'Test Paper'}
        )
        
        # Validate comprehensive score
        assert isinstance(score, ReadinessScore)
        assert 0 <= score.overall_score <= 100
        assert 0 <= score.academic_quality_score <= 100
        assert 0 <= score.guideline_compliance_score <= 100
        assert score.readiness_level in ['excellent', 'good', 'acceptable', 'needs_work', 'poor']
        assert len(score.interpretation) > 50
        assert score.acceptance_likelihood in self.scorer.ACCEPTANCE_LIKELIHOOD.values()
        assert isinstance(score.key_strengths, list)
        assert isinstance(score.improvement_areas, list)
        assert isinstance(score.priority_actions, list)
        assert len(score.calculation_explanation) > 200
    
    def test_weight_updates(self):
        """Test weight updates."""
        # Create custom weights
        custom_weights = ScoringWeights(
            academic_quality=0.7,
            guideline_compliance=0.3
        )
        
        # Update weights
        success = self.scorer.update_weights(custom_weights)
        assert success is True
        assert self.scorer.weights.academic_quality == 0.7
        assert self.scorer.weights.guideline_compliance == 0.3
        
        # Try invalid weights
        invalid_weights = ScoringWeights()
        invalid_weights.academic_quality = 0.8
        invalid_weights.guideline_compliance = 0.4  # Sum = 1.2
        
        success = self.scorer.update_weights(invalid_weights)
        assert success is False
        # Original weights should remain
        assert self.scorer.weights.academic_quality == 0.7
    
    def test_statistics_tracking(self):
        """Test statistics tracking."""
        # Calculate multiple scores to generate statistics
        for i in range(3):
            academic_evaluation = {
                'section_evaluations': {
                    'abstract': {
                        'criteria_scores': {
                            'clarity': {'score': 80 + i},
                            'coherence': {'score': 75 + i},
                            'argument_strength': {'score': 70 + i},
                            'completeness': {'score': 78 + i},
                            'academic_tone': {'score': 85 + i}
                        }
                    }
                }
            }
            
            compliance_report = {
                'section_reports': {
                    'abstract': {
                        'violations': []
                    }
                }
            }
            
            self.scorer.calculate_readiness_score(
                academic_evaluation=academic_evaluation,
                compliance_report=compliance_report,
                venue=f"Venue {i}"
            )
        
        # Check statistics
        stats = self.scorer.get_statistics()
        
        assert stats['papers_scored'] == 3
        assert stats['average_score'] > 0
        assert 'venue_averages' in stats
        assert 'readiness_percentages' in stats
        assert len(stats['historical_scores']) == 3
    
    def test_score_export(self):
        """Test score export functionality."""
        # Create a mock score
        score = ReadinessScore(
            overall_score=85.5,
            academic_quality_score=88.0,
            guideline_compliance_score=82.0,
            readiness_level='good',
            interpretation='Good readiness for submission',
            acceptance_likelihood='High (65-85% chance)',
            key_strengths=['Strong clarity', 'Good formatting'],
            improvement_areas=['Improve arguments'],
            priority_actions=['Strengthen methodology'],
            calculation_explanation='Detailed calculation explanation'
        )
        
        # Test JSON export
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            json_path = f.name
        
        try:
            success = self.scorer.export_score(score, json_path, 'json')
            assert success is True
            assert os.path.exists(json_path)
            
            # Check file content
            with open(json_path, 'r') as f:
                content = f.read()
                assert '85.5' in content
                assert 'good' in content
                assert 'High (65-85% chance)' in content
                
        finally:
            if os.path.exists(json_path):
                os.unlink(json_path)
        
        # Test text export
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            txt_path = f.name
        
        try:
            success = self.scorer.export_score(score, txt_path, 'txt')
            assert success is True
            assert os.path.exists(txt_path)
            
            # Check file content
            with open(txt_path, 'r') as f:
                content = f.read()
                assert 'PRE-SUBMISSION READINESS SCORE REPORT' in content
                assert '85.5' in content
                assert 'Good readiness' in content
                
        finally:
            if os.path.exists(txt_path):
                os.unlink(txt_path)
    
    def test_score_comparison(self):
        """Test multiple score comparison."""
        # Create multiple scores
        scores = [
            ReadinessScore(
                overall_score=90.0,
                academic_quality_score=92.0,
                guideline_compliance_score=88.0,
                readiness_level='excellent'
            ),
            ReadinessScore(
                overall_score=75.0,
                academic_quality_score=78.0,
                guideline_compliance_score=72.0,
                readiness_level='acceptable'
            ),
            ReadinessScore(
                overall_score=60.0,
                academic_quality_score=65.0,
                guideline_compliance_score=55.0,
                readiness_level='needs_work'
            )
        ]
        
        comparison = self.scorer.compare_scores(scores)
        
        assert comparison['total_papers'] == 3
        assert 'overall_statistics' in comparison
        assert 'academic_statistics' in comparison
        assert 'compliance_statistics' in comparison
        assert 'readiness_distribution' in comparison
        assert 'top_performers' in comparison
        assert 'improvement_needed' in comparison
        
        # Check top performers
        assert len(comparison['top_performers']) == 3
        assert comparison['top_performers'][0]['overall_score'] == 90.0
        
        # Check improvement needed
        assert len(comparison['improvement_needed']) == 1
        assert comparison['improvement_needed'][0]['overall_score'] == 60.0


class TestReadinessCoordinator:
    """Test cases for ReadinessCoordinator class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock components
        self.mock_academic_reviewer = MagicMock()
        self.mock_compliance_integration = MagicMock()
        self.mock_readiness_scorer = MagicMock()
        
        # Create coordinator
        self.coordinator = ReadinessCoordinator(
            academic_reviewer=self.mock_academic_reviewer,
            compliance_integration=self.mock_compliance_integration,
            readiness_scorer=self.mock_readiness_scorer
        )
    
    def test_coordinator_initialization(self):
        """Test coordinator initialization."""
        assert self.coordinator is not None
        assert self.coordinator.academic_reviewer == self.mock_academic_reviewer
        assert self.coordinator.compliance_integration == self.mock_compliance_integration
        assert self.coordinator.readiness_scorer == self.mock_readiness_scorer
        assert hasattr(self.coordinator, 'stats')
    
    def test_evaluate_readiness_success(self):
        """Test successful readiness evaluation."""
        # Mock ingestion result
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion_result = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test abstract'},
            metadata=ExtractedMetadata(
                title="Test Paper",
                authors=["John Doe"],
                abstract="Test abstract"
            )
        )
        
        # Mock academic evaluation
        mock_academic_evaluation = MagicMock()
        mock_academic_evaluation.overall_score = 85.0
        
        # Mock compliance report
        mock_compliance_report = MagicMock()
        mock_compliance_report.overall_score = 80.0
        
        # Mock readiness score
        mock_readiness_score = MagicMock()
        mock_readiness_score.overall_score = 82.5
        mock_readiness_score.readiness_level = 'good'
        mock_readiness_score.acceptance_likelihood = 'High (65-85% chance)'
        mock_readiness_score.to_dict.return_value = {'overall_score': 82.5}
        
        # Setup mocks
        self.coordinator.ingestion_pipeline.ingest_file.return_value = mock_ingestion_result
        self.coordinator._perform_academic_review.return_value = mock_academic_evaluation
        self.coordinator._perform_compliance_check.return_value = mock_compliance_report
        self.coordinator._calculate_readiness_score.return_value = mock_readiness_score
        
        # Create request
        request = ReadinessEvaluationRequest(
            file_path="test.pdf",
            target_venue="IEEE Conference",
            paper_info={'title': 'Test Paper'}
        )
        
        # Evaluate readiness
        result = self.coordinator.evaluate_readiness(request)
        
        # Validate result
        assert isinstance(result, ReadinessEvaluationResult)
        assert result.request == request
        assert result.ingestion_result.success
        assert result.academic_evaluation == mock_academic_evaluation
        assert result.compliance_report == mock_compliance_report
        assert result.readiness_score == mock_readiness_score
        assert len(result.overall_assessment) > 0
        assert len(result.submission_recommendation) > 0
    
    def test_evaluate_readiness_ingestion_failure(self):
        """Test readiness evaluation with ingestion failure."""
        # Mock failed ingestion
        mock_ingestion_result = IngestionResult(
            success=False,
            file_path="test.pdf",
            error_message="File not found"
        )
        
        self.coordinator.ingestion_pipeline.ingest_file.return_value = mock_ingestion_result
        
        # Create request
        request = ReadinessEvaluationRequest(
            file_path="nonexistent.pdf",
            target_venue="IEEE Conference"
        )
        
        # Evaluate readiness
        result = self.coordinator.evaluate_readiness(request)
        
        # Validate error handling
        assert isinstance(result, ReadinessEvaluationResult)
        assert result.ingestion_result.success is False
        assert "File not found" in result.ingestion_result.error_message
        assert "evaluation failed" in result.overall_assessment.lower()
    
    def test_batch_evaluation(self):
        """Test batch readiness evaluation."""
        # Mock successful evaluation
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion_result = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test'},
            metadata=ExtractedMetadata(title="Test")
        )
        
        self.coordinator.ingestion_pipeline.ingest_file.return_value = mock_ingestion_result
        self.coordinator._perform_academic_review.return_value = MagicMock()
        self.coordinator._perform_compliance_check.return_value = MagicMock()
        self.coordinator._calculate_readiness_score.return_value = MagicMock()
        
        # Create multiple requests
        requests = [
            ReadinessEvaluationRequest(file_path="paper1.pdf", target_venue="IEEE"),
            ReadinessEvaluationRequest(file_path="paper2.pdf", target_venue="ACM"),
            ReadinessEvaluationRequest(file_path="paper3.pdf", target_venue="Springer")
        ]
        
        # Evaluate batch
        results = self.coordinator.evaluate_batch(requests)
        
        # Validate batch results
        assert len(results) == 3
        assert all(isinstance(r, ReadinessEvaluationResult) for r in results)
        assert all(r.ingestion_result.success for r in results)
    
    def test_statistics_tracking(self):
        """Test coordinator statistics tracking."""
        # Mock successful evaluation
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion_result = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test'},
            metadata=ExtractedMetadata(title="Test")
        )
        
        mock_readiness_score = MagicMock()
        mock_readiness_score.overall_score = 85.0
        
        self.coordinator.ingestion_pipeline.ingest_file.return_value = mock_ingestion_result
        self.coordinator._perform_academic_review.return_value = MagicMock()
        self.coordinator._perform_compliance_check.return_value = MagicMock()
        self.coordinator._calculate_readiness_score.return_value = mock_readiness_score
        
        # Perform evaluation to generate stats
        request = ReadinessEvaluationRequest(file_path="test.pdf", target_venue="IEEE")
        self.coordinator.evaluate_readiness(request)
        
        # Get statistics
        stats = self.coordinator.get_statistics()
        
        # Validate statistics
        assert 'total_evaluations' in stats
        assert 'successful_evaluations' in stats
        assert 'success_rate' in stats
        assert 'venue_evaluation_counts' in stats
        assert 'component_success_rates' in stats
        assert stats['total_evaluations'] == 1
        assert stats['successful_evaluations'] == 1
        assert stats['success_rate'] == 1.0
    
    def test_export_evaluation_result(self):
        """Test evaluation result export."""
        # Create mock result
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test abstract'},
            metadata=ExtractedMetadata(title="Test Paper")
        )
        
        mock_readiness_score = MagicMock()
        mock_readiness_score.overall_score = 85.0
        mock_readiness_score.readiness_level = 'good'
        mock_readiness_score.acceptance_likelihood = 'High (65-85% chance)'
        mock_readiness_score.to_dict.return_value = {'overall_score': 85.0}
        
        result = ReadinessEvaluationResult(
            request=ReadinessEvaluationRequest(file_path="test.pdf", target_venue="IEEE"),
            ingestion_result=mock_ingestion,
            academic_evaluation=MagicMock(),
            compliance_report=MagicMock(),
            readiness_score=mock_readiness_score,
            overall_assessment="Good readiness for submission",
            submission_recommendation="Submit after minor improvements"
        )
        
        # Test JSON export
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            json_path = f.name
        
        try:
            success = self.coordinator.export_evaluation_result(result, json_path, 'json')
            assert success is True
            assert os.path.exists(json_path)
            
            # Check file content
            with open(json_path, 'r') as f:
                content = f.read()
                assert "Test Paper" in content
                assert "85.0" in content
                
        finally:
            if os.path.exists(json_path):
                os.unlink(json_path)
        
        # Test text export
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            txt_path = f.name
        
        try:
            success = self.coordinator.export_evaluation_result(result, txt_path, 'txt')
            assert success is True
            assert os.path.exists(txt_path)
            
            # Check file content
            with open(txt_path, 'r') as f:
                content = f.read()
                assert "COMPREHENSIVE READINESS EVALUATION REPORT" in content
                assert "Test Paper" in content
                assert "Good readiness" in content
                
        finally:
            if os.path.exists(txt_path):
                os.unlink(txt_path)


class TestIntegration:
    """Integration tests for the complete readiness scoring system."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
    
    def teardown_method(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_end_to_end_readiness_workflow(self):
        """Test complete end-to-end readiness workflow."""
        # Create sample evaluation data
        academic_evaluation = {
            'section_evaluations': {
                'abstract': {
                    'criteria_scores': {
                        'clarity': {'score': 85},
                        'coherence': {'score': 80},
                        'argument_strength': {'score': 75},
                        'completeness': {'score': 82},
                        'academic_tone': {'score': 88}
                    }
                },
                'introduction': {
                    'criteria_scores': {
                        'clarity': {'score': 90},
                        'coherence': {'score': 85},
                        'argument_strength': {'score': 80},
                        'completeness': {'score': 78},
                        'academic_tone': {'score': 92}
                    }
                }
            },
            'overall_score': 83.0
        }
        
        compliance_report = {
            'section_reports': {
                'abstract': {
                    'violations': [
                        {
                            'violation_type': 'length_violation',
                            'severity': 'medium',
                            'description': 'Abstract slightly over limit'
                        }
                    ]
                },
                'introduction': {
                    'violations': []
                }
            },
            'overall_score': 85.0
        }
        
        # Test scoring
        scorer = ReadinessScorer()
        score = scorer.calculate_readiness_score(
            academic_evaluation=academic_evaluation,
            compliance_report=compliance_report,
            venue="IEEE Conference",
            paper_info={'title': 'Integration Test Paper'}
        )
        
        # Validate complete workflow
        assert isinstance(score, ReadinessScore)
        assert 0 <= score.overall_score <= 100
        assert score.readiness_level in ['excellent', 'good', 'acceptable', 'needs_work', 'poor']
        assert len(score.key_strengths) > 0
        assert len(score.calculation_explanation) > 200
        
        # Test export
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            export_path = f.name
        
        try:
            success = scorer.export_score(score, export_path, 'json')
            assert success is True
            assert os.path.exists(export_path)
            
            # Verify export content
            with open(export_path, 'r') as f:
                content = f.read()
                assert 'overall_score' in content
                assert 'readiness_level' in content
                assert 'calculation_explanation' in content
                
        finally:
            if os.path.exists(export_path):
                os.unlink(export_path)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
