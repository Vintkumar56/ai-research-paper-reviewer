"""
Test suite for Guideline Compliance Agent and integration.

This test suite validates:
- Guideline compliance agent functionality
- Violation detection and classification
- Venue-specific compliance checking
- Integration with RAG system
- Result parsing and reporting
- Error handling and edge cases
"""

import pytest
import tempfile
import os
from unittest.mock import patch, MagicMock

# Import modules we're testing
from src.agents import (
    GuidelineComplianceAgent,
    ComplianceIntegration,
    ComplianceAnalysisRequest,
    ComplianceViolation,
    SectionComplianceReport,
    OverallComplianceReport
)


class TestGuidelineComplianceAgent:
    """Test cases for GuidelineComplianceAgent class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock LLM for testing
        self.mock_llm = MagicMock()
        self.agent = GuidelineComplianceAgent(self.mock_llm)
    
    def test_agent_initialization(self):
        """Test agent initialization."""
        assert self.agent is not None
        assert hasattr(self.agent, 'VIOLATION_PATTERNS')
        assert hasattr(self.agent, 'VENUE_REQUIREMENTS')
        assert len(self.agent.VENUE_REQUIREMENTS) >= 3  # IEEE, ACM, Springer
    
    def test_violation_patterns_structure(self):
        """Test violation patterns structure."""
        for section_name, patterns in self.agent.VIOLATION_PATTERNS.items():
            assert isinstance(patterns, dict)
            for pattern_name, pattern_list in patterns.items():
                assert isinstance(pattern_list, list)
                for pattern in pattern_list:
                    assert len(pattern) == 3  # (regex, violation_type, description)
    
    def test_venue_requirements_structure(self):
        """Test venue requirements structure."""
        for venue_name, requirements in self.agent.VENUE_REQUIREMENTS.items():
            assert isinstance(requirements, dict)
            # Check for common requirement categories
            for section_name, section_reqs in requirements.items():
                assert isinstance(section_reqs, dict)
    
    def test_create_section_compliance_task(self):
        """Test section compliance task creation."""
        section_name = "abstract"
        section_content = "This is a test abstract for compliance checking."
        venue = "IEEE"
        retrieved_guidelines = {
            'formatting': [
                {
                    'title': 'Abstract Length',
                    'content': 'Abstract should be 250-500 words',
                    'importance': 'high'
                }
            ]
        }
        context = {
            'title': 'Test Paper',
            'research_area': 'Computer Science',
            'paper_type': 'research_paper'
        }
        
        task_description = self.agent._create_section_compliance_task(
            section_name, section_content, venue, retrieved_guidelines, context
        )
        
        # Validate task description
        assert isinstance(task_description, str)
        assert len(task_description) > 200
        assert section_name in task_description
        assert venue in task_description
        assert "Compliance Analysis" in task_description
        assert "Violations Found" in task_description
    
    def test_create_overall_compliance_task(self):
        """Test overall compliance task creation."""
        venue = "ACM"
        paper_content = {
            'abstract': 'Test abstract',
            'introduction': 'Test introduction',
            'methodology': 'Test methodology'
        }
        retrieved_guidelines = {
            'general': [
                {
                    'title': 'General Guidelines',
                    'content': 'General formatting requirements',
                    'importance': 'medium'
                }
            ]
        }
        context = {
            'title': 'Test Paper',
            'authors': ['John Doe'],
            'research_area': 'Machine Learning'
        }
        
        task_description = self.agent._create_overall_compliance_task(
            venue, paper_content, retrieved_guidelines, context
        )
        
        # Validate task description
        assert isinstance(task_description, str)
        assert len(task_description) > 300
        assert venue in task_description
        assert "Overall Compliance Assessment" in task_description
        assert "Acceptance Likelihood" in task_description
    
    def test_parse_section_compliance_result(self):
        """Test section compliance result parsing."""
        result_text = """
        ## Abstract Section Compliance Analysis
        
        ### Compliance Score: 75
        
        ### Violations Found:
        1. **length_violation** - high
           - **Description**: Abstract exceeds recommended length
           - **Guideline Reference**: Abstract length requirements
           - **Impact Explanation**: Long abstracts may be rejected
           - **Specific Suggestion**: Reduce abstract length
           - **Confidence**: 0.8
        
        ### Strengths:
        1. Clear contribution statement
        2. Appropriate technical level
        
        ### Venue-Specific Notes:
        IEEE requires abstracts to be concise.
        
        ### Overall Assessment:
        Abstract shows good compliance with minor issues.
        """
        
        report = self.agent.parse_section_compliance_result(result_text, "abstract")
        
        # Validate parsed report
        assert isinstance(report, SectionComplianceReport)
        assert report.section_name == "abstract"
        assert report.compliance_score == 75.0
        assert len(report.violations) == 1
        assert len(report.strengths) == 2
        assert "IEEE requires" in report.venue_specific_notes
        assert "good compliance" in report.overall_assessment
    
    def test_parse_overall_compliance_result(self):
        """Test overall compliance result parsing."""
        result_text = """
        ## Overall Compliance Assessment for IEEE
        
        ### Overall Compliance Score: 82
        
        ### Acceptance Likelihood: High
        
        ### Critical Issues (Must Fix):
        1. **citation_violation** - critical
           - **Description**: Abstract contains citations
           - **Impact**: Automatic rejection
           - **Fix Priority**: Immediate
        
        ### Section Compliance Summary:
        - Abstract: 75 - Needs improvement
        - Introduction: 85 - Good
        - Methodology: 90 - Excellent
        
        ### Priority Actions:
        1. Remove citations from abstract
        2. Improve abstract length
        3. Review formatting requirements
        
        ### Overall Assessment:
        Paper shows strong potential with minor compliance issues.
        """
        
        report = self.agent.parse_overall_compliance_result(result_text, "IEEE")
        
        # Validate parsed report
        assert isinstance(report, OverallComplianceReport)
        assert report.venue == "IEEE"
        assert report.overall_score == 82.0
        assert report.acceptance_likelihood == "high"
        assert len(report.critical_issues) == 1
        assert len(report.priority_actions) == 3
        assert "strong potential" in report.overall_assessment
    
    def test_extract_violations(self):
        """Test violation extraction from analysis text."""
        text = """
        1. **length_violation** - high
           - Description: Abstract too long
           - Guideline Reference: Length requirements
           - Impact Explanation: May be rejected
           - Specific Suggestion: Shorten abstract
           - Confidence: 0.9
        
        2. **citation_violation** - critical
           - Description: Contains citations
           - Guideline Reference: Citation policy
           - Impact Explanation: Automatic rejection
           - Specific Suggestion: Remove citations
           - Confidence: 0.95
        """
        
        violations = self.agent._extract_violations(text)
        
        assert len(violations) == 2
        assert violations[0].violation_type == "length_violation"
        assert violations[0].severity == "high"
        assert violations[1].violation_type == "citation_violation"
        assert violations[1].severity == "critical"
    
    def test_get_venue_specific_patterns(self):
        """Test venue-specific pattern retrieval."""
        ieee_patterns = self.agent.get_venue_specific_patterns("IEEE")
        assert isinstance(ieee_patterns, dict)
        assert 'abstract' in ieee_patterns
        assert 'formatting' in ieee_patterns
        
        # Test non-existent venue
        unknown_patterns = self.agent.get_venue_specific_patterns("Unknown")
        assert unknown_patterns == {}
    
    def test_update_venue_requirements(self):
        """Test venue requirements update."""
        new_requirements = {
            'abstract': {'max_words': 300, 'no_citations': True},
            'new_category': {'new_requirement': 'value'}
        }
        
        self.agent.update_venue_requirements("NewVenue", new_requirements)
        
        updated_patterns = self.agent.get_venue_specific_patterns("NewVenue")
        assert updated_patterns['abstract']['max_words'] == 300
        assert updated_patterns['new_category']['new_requirement'] == 'value'
    
    def test_get_supported_venues(self):
        """Test supported venues list."""
        venues = self.agent.get_supported_venues()
        assert isinstance(venues, list)
        assert "IEEE" in venues
        assert "ACM" in venues
        assert "Springer" in venues
    
    def test_add_violation_pattern(self):
        """Test adding new violation patterns."""
        self.agent.add_violation_pattern(
            section="test_section",
            pattern_name="test_pattern",
            regex_pattern=r"test.*pattern",
            violation_type="test_violation",
            description="Test violation description"
        )
        
        assert "test_section" in self.agent.VIOLATION_PATTERNS
        assert "test_pattern" in self.agent.VIOLATION_PATTERNS["test_section"]
        
        pattern_list = self.agent.VIOLATION_PATTERNS["test_section"]["test_pattern"]
        assert len(pattern_list) == 1
        assert pattern_list[0][1] == "test_violation"
    
    def test_generate_compliance_summary(self):
        """Test compliance summary generation."""
        # Create mock overall report
        section_reports = {
            'abstract': SectionComplianceReport(
                section_name='abstract',
                compliance_score=75.0,
                violations=[],
                strengths=[],
                venue_specific_notes="",
                overall_assessment=""
            )
        }
        
        overall_report = OverallComplianceReport(
            venue="IEEE",
            overall_score=82.0,
            section_reports=section_reports,
            critical_issues=[],
            venue_specific_requirements={},
            acceptance_likelihood="high",
            priority_actions=[]
        )
        
        summary = self.agent.generate_compliance_summary(overall_report)
        
        assert summary['venue'] == "IEEE"
        assert summary['overall_score'] == 82.0
        assert summary['acceptance_likelihood'] == "high"
        assert 'venue_compliance' in summary
        assert 'risk_factors' in summary
        assert 'improvement_potential' in summary


class TestComplianceIntegration:
    """Test cases for ComplianceIntegration class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock RAG engine
        self.mock_rag = MagicMock()
        
        # Mock compliance agent
        self.mock_agent = MagicMock()
        
        # Create integration
        self.integration = ComplianceIntegration(
            rag_engine=self.mock_rag,
            compliance_agent=self.mock_agent
        )
    
    def test_integration_initialization(self):
        """Test integration initialization."""
        assert self.integration is not None
        assert self.integration.rag_engine == self.mock_rag
        assert self.integration.compliance_agent == self.mock_agent
        assert hasattr(self.integration, 'stats')
    
    def test_analyze_compliance_success(self):
        """Test successful compliance analysis."""
        # Mock ingestion result
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion_result = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test abstract', 'introduction': 'Test intro'},
            metadata=ExtractedMetadata(
                title="Test Paper",
                authors=["John Doe"],
                abstract="Test abstract"
            )
        )
        
        # Mock RAG guidelines
        mock_guidelines = {
            'formatting': [
                {
                    'title': 'Formatting Guidelines',
                    'content': 'IEEE formatting requirements',
                    'importance': 'high'
                }
            ]
        }
        
        # Mock compliance reports
        mock_section_report = SectionComplianceReport(
            section_name='abstract',
            compliance_score=85.0,
            violations=[],
            strengths=['Clear content'],
            venue_specific_notes="",
            overall_assessment=""
        )
        
        mock_overall_report = OverallComplianceReport(
            venue="IEEE",
            overall_score=85.0,
            section_reports={'abstract': mock_section_report},
            critical_issues=[],
            venue_specific_requirements={},
            acceptance_likelihood="high",
            priority_actions=[]
        )
        
        # Setup mocks
        self.integration.ingestion_pipeline.ingest_file.return_value = mock_ingestion_result
        self.integration._retrieve_guidelines.return_value = mock_guidelines
        self.integration._perform_compliance_analysis.return_value = ({'abstract': mock_section_report}, mock_overall_report)
        self.mock_agent.generate_compliance_summary.return_value = {'test': 'summary'}
        
        # Create request
        request = ComplianceAnalysisRequest(
            file_path="test.pdf",
            target_venue="IEEE",
            paper_info={'title': 'Test Paper'}
        )
        
        # Analyze compliance
        result = self.integration.analyze_compliance(request)
        
        # Validate result
        assert isinstance(result, ComplianceAnalysisResult)
        assert result.request == request
        assert result.ingestion_result.success
        assert result.rag_guidelines == mock_guidelines
        assert 'abstract' in result.section_reports
        assert result.overall_report.venue == "IEEE"
        assert result.compliance_summary == {'test': 'summary'}
    
    def test_analyze_compliance_ingestion_failure(self):
        """Test compliance analysis with ingestion failure."""
        # Mock failed ingestion
        mock_ingestion_result = IngestionResult(
            success=False,
            file_path="test.pdf",
            error_message="File not found"
        )
        
        self.integration.ingestion_pipeline.ingest_file.return_value = mock_ingestion_result
        
        # Create request
        request = ComplianceAnalysisRequest(
            file_path="nonexistent.pdf",
            target_venue="IEEE"
        )
        
        # Analyze compliance
        result = self.integration.analyze_compliance(request)
        
        # Validate error handling
        assert isinstance(result, ComplianceAnalysisResult)
        assert result.ingestion_result.success is False
        assert result.overall_report.overall_score == 0.0
        assert "File not found" in result.ingestion_result.error_message
    
    def test_retrieve_guidelines(self):
        """Test guideline retrieval."""
        # Mock ingestion result
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion_result = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test abstract'},
            metadata=ExtractedMetadata(title="Test Paper")
        )
        
        # Mock RAG response
        mock_checklist = {
            'formatting': [{'title': 'Format', 'content': 'Requirements'}],
            'general': [{'title': 'General', 'content': 'Guidelines'}]
        }
        
        mock_venue_guidelines = MagicMock()
        mock_venue_guidelines.retrieved_guidelines = [{'title': 'Venue', 'content': 'Specific'}]
        
        self.mock_rag.get_compliance_checklist.return_value = mock_checklist
        self.mock_rag.get_venue_specific_guidelines.return_value = mock_venue_guidelines
        
        # Retrieve guidelines
        guidelines = self.integration._retrieve_guidelines(mock_ingestion_result, "IEEE")
        
        # Validate guidelines
        assert 'formatting' in guidelines
        assert 'general' in guidelines
        assert 'venue_specific' in guidelines
        assert len(guidelines['venue_specific']) == 1
    
    def test_perform_compliance_analysis(self):
        """Test compliance analysis performance."""
        # Mock ingestion result
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion_result = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test abstract'},
            metadata=ExtractedMetadata(title="Test Paper")
        )
        
        # Create request
        request = ComplianceAnalysisRequest(
            file_path="test.pdf",
            target_venue="IEEE",
            paper_info={'title': 'Test Paper'}
        )
        
        # Mock analysis results
        mock_section_report = SectionComplianceReport(
            section_name='abstract',
            compliance_score=80.0,
            violations=[],
            strengths=[],
            venue_specific_notes="",
            overall_assessment=""
        )
        
        mock_overall_report = OverallComplianceReport(
            venue="IEEE",
            overall_score=80.0,
            section_reports={'abstract': mock_section_report},
            critical_issues=[],
            venue_specific_requirements={},
            acceptance_likelihood="medium",
            priority_actions=[]
        )
        
        # Test analysis
        section_reports, overall_report = self.integration._perform_compliance_analysis(
            mock_ingestion_result, {}, request
        )
        
        # Validate mock analysis
        assert 'abstract' in section_reports
        assert overall_report.venue == "IEEE"
        assert overall_report.overall_score == 80.0
    
    def test_infer_research_area(self):
        """Test research area inference."""
        # Mock ingestion result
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
        
        area = self.integration._infer_research_area(ml_ingestion)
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
        
        area = self.integration._infer_research_area(cv_ingestion)
        assert "computer vision" in area.lower()
    
    def test_analyze_batch(self):
        """Test batch compliance analysis."""
        # Create multiple requests
        requests = [
            ComplianceAnalysisRequest(file_path="paper1.pdf", target_venue="IEEE"),
            ComplianceAnalysisRequest(file_path="paper2.pdf", target_venue="ACM"),
            ComplianceAnalysisRequest(file_path="paper3.pdf", target_venue="Springer")
        ]
        
        # Mock successful analysis
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion_result = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test'},
            metadata=ExtractedMetadata(title="Test")
        )
        
        self.integration.ingestion_pipeline.ingest_file.return_value = mock_ingestion_result
        self.integration._retrieve_guidelines.return_value = {}
        self.integration._perform_compliance_analysis.return_value = ({}, OverallComplianceReport(
            venue="Test", overall_score=80.0, section_reports={}, critical_issues=[],
            venue_specific_requirements={}, acceptance_likelihood="medium", priority_actions=[]
        ))
        self.mock_agent.generate_compliance_summary.return_value = {}
        
        # Analyze batch
        results = self.integration.analyze_batch(requests)
        
        # Validate batch results
        assert len(results) == 3
        assert all(isinstance(r, ComplianceAnalysisResult) for r in results)
        assert all(r.ingestion_result.success for r in results)
    
    def test_get_statistics(self):
        """Test statistics retrieval."""
        # Mock successful analysis
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion_result = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test'},
            metadata=ExtractedMetadata(title="Test")
        )
        
        self.integration.ingestion_pipeline.ingest_file.return_value = mock_ingestion_result
        self.integration._retrieve_guidelines.return_value = {}
        self.integration._perform_compliance_analysis.return_value = ({}, OverallComplianceReport(
            venue="IEEE", overall_score=85.0, section_reports={}, critical_issues=[],
            venue_specific_requirements={}, acceptance_likelihood="high", priority_actions=[]
        ))
        self.mock_agent.generate_compliance_summary.return_value = {}
        
        # Perform analysis to generate stats
        request = ComplianceAnalysisRequest(file_path="test.pdf", target_venue="IEEE")
        self.integration.analyze_compliance(request)
        
        # Get statistics
        stats = self.integration.get_statistics()
        
        # Validate statistics
        assert 'total_analyses' in stats
        assert 'successful_analyses' in stats
        assert 'failed_analyses' in stats
        assert 'success_rate' in stats
        assert 'venue_analysis_counts' in stats
        assert 'venue_average_scores' in stats
        assert stats['total_analyses'] == 1
        assert stats['successful_analyses'] == 1
        assert stats['success_rate'] == 1.0
        assert 'IEEE' in stats['venue_analysis_counts']
    
    def test_export_analysis_result(self):
        """Test analysis result export."""
        # Create mock result
        from src.ingestion import IngestionResult, ExtractedMetadata
        
        mock_ingestion = IngestionResult(
            success=True,
            file_path="test.pdf",
            sections={'abstract': 'Test abstract'},
            metadata=ExtractedMetadata(title="Test Paper")
        )
        
        mock_section_report = SectionComplianceReport(
            section_name='abstract',
            compliance_score=85.0,
            violations=[],
            strengths=['Good content'],
            venue_specific_notes="",
            overall_assessment=""
        )
        
        result = ComplianceAnalysisResult(
            request=ComplianceAnalysisRequest(file_path="test.pdf", target_venue="IEEE"),
            ingestion_result=mock_ingestion,
            rag_guidelines={},
            section_reports={'abstract': mock_section_report},
            overall_report=OverallComplianceReport(
                venue="IEEE", overall_score=85.0, section_reports={}, critical_issues=[],
                venue_specific_requirements={}, acceptance_likelihood="high", priority_actions=[]
            ),
            compliance_summary={'score': 85.0},
            processing_metadata={'processing_time': 1.5}
        )
        
        # Test JSON export
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            json_path = f.name
        
        try:
            success = self.integration.export_analysis_result(result, json_path, 'json')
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
            success = self.integration.export_analysis_result(result, txt_path, 'txt')
            assert success is True
            assert os.path.exists(txt_path)
            
            # Check file content
            with open(txt_path, 'r') as f:
                content = f.read()
                assert "GUIDELINE COMPLIANCE ANALYSIS REPORT" in content
                assert "Test Paper" in content
                
        finally:
            if os.path.exists(txt_path):
                os.unlink(txt_path)


class TestIntegration:
    """Integration tests for the complete compliance system."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
    
    def teardown_method(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_end_to_end_compliance_workflow(self):
        """Test complete end-to-end compliance workflow."""
        # Create a sample paper content
        sample_paper = """
        Abstract
        This is a test abstract that is too long and contains citations [1]. 
        It exceeds the recommended word count and has formatting issues.
        
        1. Introduction
        This introduction is quite brief and doesn't provide sufficient background.
        It lacks proper problem statement and research gap identification.
        
        2. Methodology
        The methodology section lacks sufficient detail for reproducibility.
        Important parameters are not specified.
        
        3. Results
        Results are presented without proper statistical analysis.
        No figures or tables are included.
        
        4. Conclusion
        Conclusion doesn't properly summarize contributions.
        Limitations are not acknowledged.
        """
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_paper)
            temp_path = f.name
        
        try:
            # Mock components for integration testing
            with patch('src.agents.compliance_integration.IngestionPipeline') as mock_pipeline, \
                 patch('src.agents.compliance_integration.RAGEngine') as mock_rag, \
                 patch('src.agents.compliance_integration.GuidelineComplianceAgent') as mock_agent:
                
                # Setup mocks
                mock_pipeline_instance = MagicMock()
                from src.ingestion import IngestionResult, ExtractedMetadata
                
                mock_pipeline_instance.ingest_file.return_value = IngestionResult(
                    success=True,
                    file_path=temp_path,
                    sections={
                        'abstract': sample_paper.split('Abstract\n')[1].split('1. Introduction')[0].strip(),
                        'introduction': sample_paper.split('1. Introduction\n')[1].split('2. Methodology')[0].strip(),
                        'methodology': sample_paper.split('2. Methodology\n')[1].split('3. Results')[0].strip(),
                        'results': sample_paper.split('3. Results\n')[1].split('4. Conclusion')[0].strip(),
                        'conclusion': sample_paper.split('4. Conclusion\n')[1].strip()
                    },
                    metadata=ExtractedMetadata(
                        title="Test Compliance Paper",
                        authors=["Test Author"],
                        abstract="Test abstract"
                    )
                )
                mock_pipeline.return_value = mock_pipeline_instance
                
                mock_rag_instance = MagicMock()
                mock_rag_instance.get_compliance_checklist.return_value = {
                    'formatting': [{'title': 'Format', 'content': 'Requirements'}],
                    'structure': [{'title': 'Structure', 'content': 'Requirements'}]
                }
                mock_rag_instance.get_venue_specific_guidelines.return_value = MagicMock()
                mock_rag_instance.get_venue_specific_guidelines.return_value.retrieved_guidelines = []
                mock_rag.return_value = mock_rag_instance
                
                mock_agent_instance = MagicMock()
                mock_agent_instance.VIOLATION_PATTERNS = {
                    'abstract': {'length': [(r'.{500,}', 'too_long', 'Abstract too long')]},
                    'introduction': {'length': [(r'.{0,200}', 'too_short', 'Introduction too short')]}
                }
                mock_agent_instance.generate_compliance_summary.return_value = {
                    'overall_score': 65.0,
                    'acceptance_likelihood': 'medium'
                }
                mock_agent.return_value = mock_agent_instance
                
                # Create integration
                integration = ComplianceIntegration(mock_rag_instance, mock_agent_instance, mock_pipeline_instance)
                
                # Create request
                request = ComplianceAnalysisRequest(
                    file_path=temp_path,
                    target_venue="IEEE",
                    paper_info={'title': 'Test Compliance Paper'}
                )
                
                # Analyze compliance
                result = integration.analyze_compliance(request)
                
                # Validate results
                assert isinstance(result, ComplianceAnalysisResult)
                assert result.ingestion_result.success
                assert result.request.target_venue == "IEEE"
                assert len(result.section_reports) > 0
                assert result.overall_report.venue == "IEEE"
                assert 'compliance_summary' in result.__dict__
                
        finally:
            os.unlink(temp_path)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
