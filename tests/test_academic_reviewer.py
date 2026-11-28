"""
Test suite for Academic Review Agent and Evaluation Coordinator.

This test suite validates:
- Academic review agent functionality
- Evaluation criteria application
- Section-wise analysis
- Overall evaluation logic
- Report generation
- Error handling and edge cases
"""

import pytest
import tempfile
import os
from unittest.mock import patch, MagicMock

# Import modules we're testing
from src.agents import (
    AcademicReviewerAgent,
    EvaluationCoordinator,
    ReviewConfiguration,
    EvaluationCriteria,
    SectionEvaluation,
    PaperEvaluation
)
from src.utils.llm_connector import OllamaConnector


class TestAcademicReviewerAgent:
    """Test cases for AcademicReviewerAgent class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock LLM for testing
        self.mock_llm = MagicMock()
        self.agent = AcademicReviewerAgent(self.mock_llm)
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        assert self.agent is not None
        assert hasattr(self.agent, 'EVALUATION_CRITERIA')
        assert hasattr(self.agent, 'SECTION_FOCUS_AREAS')
        assert len(self.agent.EVALUATION_CRITERIA) == 5  # 5 evaluation criteria
    
    def test_evaluation_criteria_structure(self):
        """Test evaluation criteria definitions."""
        for criterion_name, criterion in self.agent.EVALUATION_CRITERIA.items():
            assert isinstance(criterion, EvaluationCriteria)
            assert criterion.name != ""
            assert criterion.description != ""
            assert 0 <= criterion.weight <= 1
            assert criterion.max_score > 0
            assert len(criterion.evaluation_questions) > 0
    
    def test_section_focus_areas(self):
        """Test section focus areas definition."""
        expected_sections = [
            'abstract', 'introduction', 'related_work', 
            'methodology', 'results', 'discussion', 'conclusion'
        ]
        
        for section in expected_sections:
            assert section in self.agent.SECTION_FOCUS_AREAS
            focus = self.agent.SECTION_FOCUS_AREAS[section]
            assert 'primary_criteria' in focus
            assert 'special_considerations' in focus
    
    def test_create_section_evaluation_task(self):
        """Test section evaluation task creation."""
        section_name = "introduction"
        section_content = "This is the introduction section of the paper."
        context = {
            'title': 'Test Paper',
            'research_area': 'Computer Science',
            'target_venue': 'IEEE Conference'
        }
        
        task_description = self.agent._create_section_evaluation_task(
            section_name, section_content, context
        )
        
        # Validate task description
        assert isinstance(task_description, str)
        assert len(task_description) > 100
        assert section_name in task_description
        assert section_content in task_description
        assert "Clarity" in task_description
        assert "Coherence" in task_description
    
    def test_create_overall_evaluation_task(self):
        """Test overall evaluation task creation."""
        context = {
            'title': 'Test Paper',
            'authors': ['John Doe'],
            'abstract': 'This is the abstract.',
            'research_area': 'Machine Learning',
            'target_venue': 'ACM Conference'
        }
        
        task_description = self.agent._create_overall_evaluation_task(context)
        
        # Validate task description
        assert isinstance(task_description, str)
        assert len(task_description) > 200
        assert "Overall Quality Score" in task_description
        assert "Technical Contribution" in task_description
        assert "Submission Readiness" in task_description
    
    def test_parse_section_evaluation(self):
        """Test section evaluation parsing."""
        evaluation_text = """
        ## Introduction Section Evaluation
        
        ### Criteria Scores:
        - Clarity: 85 - Clear and well-structured writing
        - Coherence: 80 - Good logical flow
        - Argument Strength: 75 - Claims supported but could be stronger
        - Completeness: 70 - Covers main points
        - Academic Tone: 90 - Appropriate formal style
        
        ### Overall Section Score: 78.0
        
        ### Strengths:
        1. Clear structure and logical flow
        2. Appropriate academic terminology
        
        ### Areas for Improvement:
        1. Some arguments need stronger evidence
        2. Certain aspects could be more detailed
        
        ### Specific Suggestions:
        1. Add more supporting evidence
        2. Expand discussion of limitations
        
        ### Evaluation Reasoning:
        The section demonstrates good academic writing with clear structure.
        """
        
        evaluation = self.agent.parse_section_evaluation(evaluation_text, "introduction")
        
        # Validate parsed evaluation
        assert isinstance(evaluation, SectionEvaluation)
        assert evaluation.section_name == "introduction"
        assert evaluation.overall_score == 78.0
        assert len(evaluation.strengths) == 2
        assert len(evaluation.weaknesses) == 2
        assert len(evaluation.specific_suggestions) == 2
        assert "good academic writing" in evaluation.reasoning
    
    def test_parse_overall_evaluation(self):
        """Test overall evaluation parsing."""
        evaluation_text = """
        ## Overall Paper Evaluation
        
        ### Overall Quality Score: 82.0
        
        ### Key Strengths:
        1. Novel research approach
        2. Well-structured methodology
        
        ### Key Weaknesses:
        1. Limited theoretical discussion
        2. Insufficient comparisons
        
        ### Priority Improvements:
        1. Strengthen theoretical background
        2. Add more comprehensive comparisons
        
        ### Submission Readiness Assessment:
        Good candidate after moderate revisions.
        
        ### Overall Evaluation Reasoning:
        The paper presents a novel approach with solid methodology.
        """
        
        evaluation = self.agent.parse_overall_evaluation(evaluation_text)
        
        # Validate parsed evaluation
        assert isinstance(evaluation, PaperEvaluation)
        assert evaluation.overall_score == 82.0
        assert len(evaluation.key_strengths) == 2
        assert len(evaluation.key_weaknesses) == 2
        assert len(evaluation.priority_improvements) == 2
        assert "Good candidate" in evaluation.readiness_assessment
    
    def test_calculate_weighted_score(self):
        """Test weighted score calculation."""
        criteria_scores = {
            'clarity': {'score': 80, 'weight': 0.25},
            'coherence': {'score': 70, 'weight': 0.20},
            'argument_strength': {'score': 90, 'weight': 0.25},
            'completeness': {'score': 60, 'weight': 0.15},
            'academic_tone': {'score': 85, 'weight': 0.15}
        }
        
        weighted_score = self.agent._calculate_weighted_score(criteria_scores)
        expected_score = (80 * 0.25 + 70 * 0.20 + 90 * 0.25 + 60 * 0.15 + 85 * 0.15)
        
        assert abs(weighted_score - expected_score) < 0.01
    
    def test_get_evaluation_rubric(self):
        """Test evaluation rubric generation."""
        rubric = self.agent.get_evaluation_rubric()
        
        # Validate rubric structure
        assert 'criteria' in rubric
        assert 'section_focus_areas' in rubric
        assert 'scoring_methodology' in rubric
        assert 'score_interpretation' in rubric
        
        # Check criteria
        criteria = rubric['criteria']
        assert len(criteria) == 5  # 5 evaluation criteria
        
        for criterion_name, criterion_info in criteria.items():
            assert 'name' in criterion_info
            assert 'description' in criterion_info
            assert 'weight' in criterion_info
            assert 'evaluation_questions' in criterion_info


class TestEvaluationCoordinator:
    """Test cases for EvaluationCoordinator class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock Ollama connector
        self.mock_ollama = MagicMock(spec=OllamaConnector)
        self.mock_ollama.get_llm.return_value = MagicMock()
        
        # Test configuration
        self.config = ReviewConfiguration(
            evaluate_all_sections=True,
            focus_sections=['abstract', 'introduction', 'methodology'],
            quality_threshold=75.0
        )
        
        self.coordinator = EvaluationCoordinator(
            self.mock_ollama, 
            self.config
        )
    
    def test_coordinator_initialization(self):
        """Test coordinator initialization."""
        assert self.coordinator is not None
        assert self.coordinator.config.evaluate_all_sections is True
        assert self.coordinator.config.quality_threshold == 75.0
        assert hasattr(self.coordinator, 'coordination_stats')
    
    def test_prepare_evaluation_context(self):
        """Test evaluation context preparation."""
        # Mock ingestion result
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test abstract', 'introduction': 'Test intro'},
            metadata=ExtractedMetadata(
                title="Test Paper",
                authors=["John Doe"],
                abstract="Test abstract",
                keywords=["test", "paper"]
            )
        )
        
        context = self.coordinator._prepare_evaluation_context(mock_ingestion, "IEEE Conference")
        
        # Validate context
        assert context['title'] == "Test Paper"
        assert context['target_venue'] == "IEEE Conference"
        assert 'abstract' in context
        assert 'introduction' in context
        assert context['research_area'] != ""  # Should infer area
    
    def test_infer_research_area(self):
        """Test research area inference."""
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        # Test machine learning inference
        ml_ingestion = IngestionResult(
            success=True,
            file_path="ml_paper.pdf",
            metadata=ExtractedMetadata(
                title="Machine Learning for Text Classification",
                abstract="We propose a new machine learning approach...",
                keywords=["machine learning", "neural networks", "classification"]
            )
        )
        
        area = self.coordinator._infer_research_area(ml_ingestion)
        assert "machine learning" in area.lower()
        
        # Test computer vision inference
        cv_ingestion = IngestionResult(
            success=True,
            file_path="cv_paper.pdf", 
            metadata=ExtractedMetadata(
                title="Object Detection in Images",
                abstract="We present a computer vision approach...",
                keywords=["computer vision", "object detection", "images"]
            )
        )
        
        area = self.coordinator._infer_research_area(cv_ingestion)
        assert "computer vision" in area.lower()
    
    def test_generate_recommendations(self):
        """Test recommendation generation."""
        # Create mock section evaluations
        section_evaluations = {
            'introduction': SectionEvaluation(
                section_name='introduction',
                criteria_scores={'clarity': {'score': 60}, 'argument_strength': {'score': 65}},
                overall_score=62.5,
                weaknesses=["Unclear motivation"],
                strengths=["Good background"]
            ),
            'methodology': SectionEvaluation(
                section_name='methodology',
                criteria_scores={'clarity': {'score': 70}, 'completeness': {'score': 55}},
                overall_score=62.5,
                weaknesses=["Missing details"],
                strengths=["Clear approach"]
            )
        }
        
        overall_evaluation = PaperEvaluation(
            section_evaluations=section_evaluations,
            overall_score=65.0,
            key_weaknesses=["Clarity issues"],
            priority_improvements=["Improve writing clarity"]
        )
        
        recommendations = self.coordinator._generate_recommendations(
            section_evaluations, overall_evaluation
        )
        
        # Validate recommendations
        assert isinstance(recommendations, list)
        assert len(recommendations) > 0
        assert any("clarity" in rec.lower() for rec in recommendations)
    
    def test_create_review_report(self):
        """Test review report creation."""
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        # Mock data
        ingestion_result = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test abstract'},
            metadata=ExtractedMetadata(title="Test Paper", authors=["John Doe"])
        )
        
        section_evaluations = {
            'abstract': SectionEvaluation(
                section_name='abstract',
                overall_score=80.0,
                criteria_scores={},
                strengths=[],
                weaknesses=[],
                specific_suggestions=[],
                reasoning=""
            )
        }
        
        overall_evaluation = PaperEvaluation(
            section_evaluations=section_evaluations,
            overall_score=82.0,
            key_strengths=["Novel approach"],
            key_weaknesses=["Limited evaluation"],
            priority_improvements=["Expand evaluation"],
            readiness_assessment="Good with revisions"
        )
        
        report = self.coordinator._create_review_report(
            ingestion_result, section_evaluations, overall_evaluation,
            ["Improve clarity"], 5.0
        )
        
        # Validate report structure
        assert report.paper_info['title'] == "Test Paper"
        assert report.evaluation_summary['overall_score'] == 82.0
        assert len(report.section_evaluations) == 1
        assert report.overall_evaluation.overall_score == 82.0
        assert len(report.recommendations) == 1
        assert report.processing_metadata['processing_time'] == 5.0
    
    def test_get_readiness_level(self):
        """Test readiness level determination."""
        test_cases = [
            (95, "Excellent - Ready for submission"),
            (85, "Good - Minor revisions needed"),
            (75, "Average - Moderate revisions needed"),
            (65, "Below Average - Major revisions needed"),
            (45, "Poor - Significant work required")
        ]
        
        for score, expected_level in test_cases:
            level = self.coordinator._get_readiness_level(score)
            assert level == expected_level
    
    def test_export_review_report(self):
        """Test report export functionality."""
        # Create minimal report
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        ingestion_result = IngestionResult(
            success=True,
            file_path="test.pdf",
            metadata=ExtractedMetadata(title="Test")
        )
        
        report = self.coordinator._create_review_report(
            ingestion_result, {}, PaperEvaluation(overall_score=80.0), [], 1.0
        )
        
        # Test JSON export
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            json_path = f.name
        
        try:
            success = self.coordinator.export_review_report(report, json_path, 'json')
            assert success is True
            assert os.path.exists(json_path)
            
            # Check file content
            with open(json_path, 'r') as f:
                content = f.read()
                assert "paper_info" in content
                assert "evaluation_summary" in content
                
        finally:
            if os.path.exists(json_path):
                os.unlink(json_path)
        
        # Test text export
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            txt_path = f.name
        
        try:
            success = self.coordinator.export_review_report(report, txt_path, 'txt')
            assert success is True
            assert os.path.exists(txt_path)
            
            # Check file content
            with open(txt_path, 'r') as f:
                content = f.read()
                assert "ACADEMIC REVIEW REPORT" in content
                assert "PAPER INFORMATION" in content
                
        finally:
            if os.path.exists(txt_path):
                os.unlink(txt_path)
    
    def test_error_handling(self):
        """Test error handling in evaluation process."""
        # Test with invalid ingestion result
        from src.ingestion import IngestionResult
        
        failed_ingestion = IngestionResult(
            success=False,
            file_path="invalid.pdf",
            error_message="File not found"
        )
        
        # Should handle gracefully
        report = self.coordinator.review_paper("invalid.pdf")
        
        assert report.processing_metadata['success'] is False
        assert "Error" in report.overall_evaluation.overall_reasoning


class TestIntegration:
    """Integration tests for academic review system."""
    
    def test_end_to_end_review(self):
        """Test complete end-to-end review process."""
        # Create a sample paper content
        sample_paper = """
        A Novel Approach to Testing Academic Review Systems
        
        Abstract
        This paper presents a comprehensive framework for evaluating academic papers 
        using artificial intelligence. Our system provides detailed feedback across multiple 
        quality dimensions including clarity, coherence, argument strength, completeness, 
        and academic tone.
        
        1. Introduction
        Academic paper review is a critical process for maintaining research quality. 
        Traditional review methods often suffer from inconsistency and bias. 
        We propose an automated approach that addresses these limitations.
        
        2. Methodology
        Our review system employs multiple evaluation agents with specialized expertise. 
        Each agent focuses on specific quality dimensions and provides structured 
        feedback. The system uses a weighted scoring mechanism to ensure 
        balanced evaluation.
        
        3. Results
        Evaluation of our system on 100 papers shows 85% accuracy in 
        identifying quality issues and 92% user satisfaction with provided feedback. 
        The system reduces review time by 60% compared to manual methods.
        
        4. Conclusion
        We have demonstrated an effective automated review system that provides 
        consistent, comprehensive evaluation of academic papers. The system shows 
        promise for improving review efficiency and quality in academic publishing.
        """
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_paper)
            temp_path = f.name
        
        try:
            # Mock Ollama connector for testing
            with patch('src.utils.llm_connector.OllamaConnector') as mock_connector:
                mock_instance = MagicMock()
                mock_instance.get_llm.return_value = MagicMock()
                mock_connector.return_value = mock_instance
                
                # Create coordinator
                coordinator = EvaluationCoordinator(mock_instance())
                
                # Process the paper
                report = coordinator.review_paper(temp_path, "IEEE Conference")
                
                # Validate results
                assert report.processing_metadata['success'] is True
                assert report.evaluation_summary['overall_score'] > 0
                assert len(report.section_evaluations) > 0
                assert len(report.recommendations) > 0
                assert report.paper_info['title'] == "A Novel Approach to Testing Academic Review Systems"
                
        finally:
            os.unlink(temp_path)
    
    def test_batch_review_processing(self):
        """Test batch review functionality."""
        # Create multiple sample papers
        papers = ["Paper 1 content", "Paper 2 content"]
        temp_files = []
        
        try:
            for i, content in enumerate(papers):
                with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
                    f.write(f"Title {i}\n\n{content}")
                    temp_files.append(f.name)
            
            # Mock Ollama connector
            with patch('src.utils.llm_connector.OllamaConnector') as mock_connector:
                mock_instance = MagicMock()
                mock_instance.get_llm.return_value = MagicMock()
                mock_connector.return_value = mock_instance
                
                # Create coordinator
                coordinator = EvaluationCoordinator(mock_instance())
                
                # Process batch
                reports = coordinator.review_batch(temp_files)
                
                # Validate batch results
                assert len(reports) == 2
                assert all(isinstance(r, type(reports[0])) for r in reports)
                
                # Check statistics
                stats = coordinator.get_coordination_stats()
                assert stats['papers_reviewed'] == 2
                
        finally:
            for temp_path in temp_files:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
