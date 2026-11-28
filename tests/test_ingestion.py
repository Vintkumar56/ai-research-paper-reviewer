"""
Test suite for the document ingestion pipeline.

This test suite validates:
- PDF and text file parsing
- Section splitting accuracy
- Content extraction quality
- Pipeline end-to-end functionality
- Error handling and edge cases
"""

import pytest
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

# Import the modules we're testing
from src.ingestion import (
    DocumentParser, 
    AdvancedSectionSplitter, 
    ContentExtractor, 
    IngestionPipeline,
    ingest_paper
)


class TestDocumentParser:
    """Test cases for DocumentParser class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.parser = DocumentParser()
    
    def test_init(self):
        """Test parser initialization."""
        assert self.parser is not None
        assert hasattr(self.parser, 'available_pdf_extractors')
        assert len(self.parser.available_pdf_extractors) > 0
    
    def test_parse_text_file(self):
        """Test parsing a simple text file."""
        # Create a temporary text file
        sample_text = """
        Abstract
        This is a sample abstract for testing purposes.
        
        1. Introduction
        This is the introduction section of the paper.
        
        2. Methodology
        This section describes the methodology used.
        
        3. Results
        These are the results of our study.
        
        4. Conclusion
        This is the conclusion of the paper.
        """
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_text)
            temp_path = f.name
        
        try:
            # Parse the file
            sections = self.parser.parse_document(temp_path)
            
            # Validate results
            assert isinstance(sections, dict)
            assert len(sections) >= 3  # Should find at least 3 sections
            
            # Check for expected sections
            expected_sections = ['abstract', 'introduction', 'methodology', 'results', 'conclusion']
            found_sections = [s.lower() for s in sections.keys()]
            
            for expected in expected_sections:
                assert any(expected in found for found in found_sections), f"Missing section: {expected}"
        
        finally:
            # Clean up
            os.unlink(temp_path)
    
    def test_parse_unsupported_format(self):
        """Test parsing an unsupported file format."""
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as f:
            f.write(b"test content")
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError, match="Unsupported file format"):
                self.parser.parse_document(temp_path)
        finally:
            os.unlink(temp_path)
    
    def test_parse_nonexistent_file(self):
        """Test parsing a non-existent file."""
        with pytest.raises(FileNotFoundError):
            self.parser.parse_document("nonexistent_file.pdf")
    
    @patch('src.ingestion.document_parser.HAS_PYMUPDF', False)
    @patch('src.ingestion.document_parser.HAS_PDFPLUMBER', False)
    @patch('src.ingestion.document_parser.HAS_PYPDF2', False)
    def test_no_pdf_extractors(self):
        """Test behavior when no PDF extractors are available."""
        with pytest.raises(ImportError, match="No PDF extraction library available"):
            DocumentParser()


class TestAdvancedSectionSplitter:
    """Test cases for AdvancedSectionSplitter class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.splitter = AdvancedSectionSplitter()
    
    def test_split_standard_paper(self):
        """Test splitting a standard academic paper."""
        sample_text = """
        Abstract
        This is the abstract of the paper. It contains important information about the research.
        
        1. Introduction
        This is the introduction section. It provides background and motivation.
        
        2. Related Work
        This section discusses related work in the field.
        
        3. Methodology
        This section describes the proposed methodology.
        
        4. Results
        This section presents the experimental results.
        
        5. Discussion
        This section discusses the implications of the results.
        
        6. Conclusion
        This is the conclusion section.
        
        References
        [1] Author A. Title of paper. Journal, 2023.
        [2] Author B. Another paper. Conference, 2022.
        """
        
        sections = self.splitter.split_sections(sample_text)
        
        # Validate results
        assert isinstance(sections, dict)
        assert len(sections) >= 5  # Should find most sections
        
        # Check for key sections
        expected_sections = ['abstract', 'introduction', 'methodology', 'results', 'conclusion', 'references']
        found_sections = [s.lower() for s in sections.keys()]
        
        for expected in expected_sections:
            assert any(expected in found for found in found_sections), f"Missing section: {expected}"
    
    def test_split_unnumbered_sections(self):
        """Test splitting paper with unnumbered sections."""
        sample_text = """
        Abstract
        This is the abstract.
        
        Introduction
        This is the introduction.
        
        Related Work
        This discusses related work.
        
        Methodology
        This describes the method.
        
        Results
        These are the results.
        
        Conclusion
        This concludes the paper.
        """
        
        sections = self.splitter.split_sections(sample_text)
        
        assert len(sections) >= 4
        assert 'abstract' in sections
        assert 'introduction' in sections
        assert 'methodology' in sections
    
    def test_split_minimal_content(self):
        """Test splitting with minimal content."""
        sample_text = """
        Abstract
        Short abstract.
        
        Introduction
        Short introduction.
        """
        
        sections = self.splitter.split_sections(sample_text)
        
        assert len(sections) >= 2
        assert 'abstract' in sections
        assert 'introduction' in sections
    
    def test_heuristic_detection(self):
        """Test heuristic-based section detection."""
        splitter = AdvancedSectionSplitter(use_heuristics=True)
        
        sample_text = """
        ABSTRACT
        This is an abstract in all caps.
        
        INTRODUCTION
        This is an introduction in all caps.
        
        1. METHODOLOGY
        This is a numbered section in all caps.
        """
        
        sections = splitter.split_sections(sample_text)
        
        # Should detect sections using heuristics
        assert len(sections) >= 2
    
    def test_get_detection_stats(self):
        """Test detection statistics."""
        sample_text = "Abstract\nThis is abstract.\n\nIntroduction\nThis is intro."
        
        sections = self.splitter.split_sections(sample_text)
        stats = self.splitter.get_detection_stats()
        
        assert isinstance(stats, dict)
        assert 'regex_matches' in stats
        assert 'heuristic_matches' in stats
        assert 'fallback_matches' in stats


class TestContentExtractor:
    """Test cases for ContentExtractor class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.extractor = ContentExtractor()
    
    def test_extract_metadata(self):
        """Test metadata extraction."""
        sample_text = """
        A Novel Approach to Machine Learning
        John Smith and Jane Doe
        University of Technology
        john.smith@university.edu
        
        Abstract
        This paper presents a novel approach to machine learning...
        
        Keywords: machine learning, neural networks, artificial intelligence
        
        1. Introduction
        Machine learning has become increasingly important...
        
        References
        [1] Smith J. Machine Learning Basics. Journal of AI, 2023.
        """
        
        metadata = self.extractor.extract_metadata(sample_text)
        
        assert isinstance(metadata, type(metadata))  # Should return ExtractedMetadata
        assert metadata.title != ""
        assert len(metadata.authors) > 0
        assert metadata.abstract != ""
        assert len(metadata.keywords) > 0
    
    def test_extract_references(self):
        """Test reference extraction."""
        sample_text = """
        References
        [1] Smith J. A Survey of Machine Learning. Journal of AI, 2023, 15(2): 123-145.
        [2] Doe J. Neural Networks: A Comprehensive Study. Conference on ML, 2022: 456-467.
        [3] Brown A. Deep Learning Fundamentals. Book Publisher, 2021.
        """
        
        references = self.extractor.extract_references(sample_text)
        
        assert isinstance(references, list)
        assert len(references) >= 2
        
        # Check reference structure
        for ref in references:
            assert hasattr(ref, 'index')
            assert hasattr(ref, 'title')
            assert hasattr(ref, 'authors')
            assert hasattr(ref, 'year')
    
    def test_extract_citations(self):
        """Test citation extraction."""
        sample_text = """
        Introduction
        Recent studies have shown that machine learning is effective [1, 2]. 
        Smith et al. [3] proposed a new method that achieved state-of-the-art results.
        According to Jones [4], this approach has several advantages.
        """
        
        citations = self.extractor.extract_citations(sample_text)
        
        assert isinstance(citations, list)
        assert len(citations) >= 3
        
        # Check citation structure
        for citation in citations:
            assert hasattr(citation, 'text')
            assert hasattr(citation, 'context')
    
    def test_extract_figures_and_tables(self):
        """Test figure and table extraction."""
        sample_text = """
        Figure 1: Architecture of the proposed system.
        This figure shows the main components.
        
        Table 1: Performance comparison of different methods.
        The table includes accuracy and speed metrics.
        
        Fig. 2: Results visualization.
        This shows the experimental results.
        """
        
        figures, tables = self.extractor.extract_figures_and_tables(sample_text)
        
        assert isinstance(figures, list)
        assert isinstance(tables, list)
        assert len(figures) >= 2
        assert len(tables) >= 1
        
        # Check figure structure
        for fig in figures:
            assert 'number' in fig
            assert 'caption' in fig
        
        # Check table structure
        for table in tables:
            assert 'number' in table
            assert 'caption' in table
    
    def test_get_extraction_stats(self):
        """Test extraction statistics."""
        sample_text = "Sample text for testing."
        
        # Perform some extractions
        self.extractor.extract_metadata(sample_text)
        self.extractor.extract_references(sample_text)
        
        stats = self.extractor.get_extraction_stats()
        
        assert isinstance(stats, dict)
        assert 'metadata_extracted' in stats
        assert 'references_extracted' in stats


class TestIngestionPipeline:
    """Test cases for IngestionPipeline class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.pipeline = IngestionPipeline()
    
    def test_ingest_text_file(self):
        """Test ingesting a text file."""
        sample_text = """
        Abstract
        This is a test abstract for the ingestion pipeline.
        
        1. Introduction
        This is the introduction section.
        
        2. Methodology
        This describes the methodology.
        
        3. Results
        These are the results.
        
        4. Conclusion
        This is the conclusion.
        
        References
        [1] Test Author. Test Paper. Test Journal, 2023.
        """
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_text)
            temp_path = f.name
        
        try:
            result = self.pipeline.ingest_file(temp_path)
            
            # Validate result
            assert result.success is True
            assert result.error_message == ""
            assert len(result.sections) >= 3
            assert result.metadata.title != ""
            assert result.processing_time > 0
            assert result.quality_score > 0
            
        finally:
            os.unlink(temp_path)
    
    def test_ingest_invalid_file(self):
        """Test ingesting an invalid file."""
        with tempfile.NamedTemporaryFile(suffix='.xyz', delete=False) as f:
            f.write(b"test content")
            temp_path = f.name
        
        try:
            result = self.pipeline.ingest_file(temp_path)
            
            assert result.success is False
            assert result.error_message != ""
            assert result.processing_time > 0
            
        finally:
            os.unlink(temp_path)
    
    def test_ingest_nonexistent_file(self):
        """Test ingesting a non-existent file."""
        result = self.pipeline.ingest_file("nonexistent_file.txt")
        
        assert result.success is False
        assert "does not exist" in result.error_message
    
    def test_batch_ingestion(self):
        """Test batch ingestion of multiple files."""
        # Create multiple temporary files
        temp_files = []
        sample_text = """
        Abstract
        Test abstract.
        
        Introduction
        Test introduction.
        """
        
        try:
            for i in range(3):
                with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
                    f.write(f"File {i}\n{sample_text}")
                    temp_files.append(f.name)
            
            # Ingest batch
            results = self.pipeline.ingest_batch(temp_files)
            
            assert len(results) == 3
            assert all(isinstance(r, type(results[0])) for r in results)  # All same type
            
            # Check success rate
            successful = sum(1 for r in results if r.success)
            assert successful >= 2  # At least 2 should succeed
            
        finally:
            for temp_path in temp_files:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
    
    def test_pipeline_configuration(self):
        """Test pipeline configuration options."""
        # Test with different configurations
        pipeline1 = IngestionPipeline(use_heuristics=False)
        pipeline2 = IngestionPipeline(extract_references=False)
        pipeline3 = IngestionPipeline(quality_check=False)
        
        assert pipeline1.use_heuristics is False
        assert pipeline2.extract_references is False
        assert pipeline3.quality_check is False
    
    def test_get_pipeline_stats(self):
        """Test pipeline statistics."""
        # Process a file to generate stats
        sample_text = "Abstract\nTest.\n\nIntroduction\nTest intro."
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_text)
            temp_path = f.name
        
        try:
            self.pipeline.ingest_file(temp_path)
            stats = self.pipeline.get_pipeline_stats()
            
            assert isinstance(stats, dict)
            assert 'files_processed' in stats
            assert 'successful_extractions' in stats
            assert 'failed_extractions' in stats
            assert 'success_rate' in stats
            assert 'average_processing_time' in stats
            
            assert stats['files_processed'] >= 1
            
        finally:
            os.unlink(temp_path)
    
    def test_export_result(self):
        """Test result export functionality."""
        sample_text = """
        Abstract
        Test abstract.
        
        Introduction
        Test introduction.
        """
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_text)
            input_path = f.name
        
        try:
            # Process file
            result = self.pipeline.ingest_file(input_path)
            
            # Test JSON export
            with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
                json_path = f.name
            
            try:
                success = self.pipeline.export_result(result, json_path, 'json')
                assert success is True
                assert os.path.exists(json_path)
                
                # Check file content
                with open(json_path, 'r') as f:
                    content = f.read()
                    assert 'success' in content
                    assert 'sections' in content
                    
            finally:
                if os.path.exists(json_path):
                    os.unlink(json_path)
            
            # Test text export
            with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
                txt_path = f.name
            
            try:
                success = self.pipeline.export_result(result, txt_path, 'txt')
                assert success is True
                assert os.path.exists(txt_path)
                
                # Check file content
                with open(txt_path, 'r') as f:
                    content = f.read()
                    assert 'Research Paper Ingestion Report' in content
                    assert 'METADATA' in content
                    
            finally:
                if os.path.exists(txt_path):
                    os.unlink(txt_path)
                    
        finally:
            os.unlink(input_path)


class TestConvenienceFunctions:
    """Test cases for convenience functions."""
    
    def test_ingest_paper_function(self):
        """Test the convenience ingest_paper function."""
        sample_text = """
        Abstract
        Test abstract for convenience function.
        
        Introduction
        Test introduction.
        """
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(sample_text)
            temp_path = f.name
        
        try:
            result = ingest_paper(temp_path)
            
            assert result.success is True
            assert len(result.sections) >= 2
            assert result.metadata.title != ""
            
        finally:
            os.unlink(temp_path)


# Integration tests
class TestIntegration:
    """Integration tests for the complete ingestion system."""
    
    def test_end_to_end_processing(self):
        """Test complete end-to-end processing."""
        # Create a realistic research paper sample
        paper_text = """
        A Novel Approach to Document Analysis
        John Smith¹, Jane Doe²
        ¹University of Technology, john.smith@tech.edu
        ²Research Institute, jane.doe@research.org
        
        Abstract
        This paper presents a novel approach to automatic document analysis using 
        advanced machine learning techniques. Our method achieves state-of-the-art 
        performance on standard benchmarks while requiring minimal computational resources.
        The proposed system can process various document types including academic papers,
        technical reports, and business documents.
        
        Keywords: document analysis, machine learning, natural language processing
        
        1. Introduction
        Document analysis has become increasingly important in the digital age. 
        With the exponential growth of digital documents, automated analysis tools 
        are essential for efficient information extraction and processing. 
        Traditional methods often fail to handle the complexity and variety of 
        modern documents [1, 2].
        
        Recent advances in deep learning have shown promising results for document 
        understanding tasks [3]. However, most existing approaches require large 
        amounts of labeled data and significant computational resources.
        
        2. Related Work
        Smith et al. [4] proposed a convolutional neural network approach for 
        document classification. Their method achieved 85% accuracy on the 
        standard dataset but requires extensive training data.
        
        Johnson and Brown [5] introduced a transformer-based model for document 
        layout analysis. While their approach shows impressive results, it suffers 
        from high computational complexity.
        
        3. Methodology
        Our approach combines the strengths of convolutional and transformer 
        architectures while addressing their limitations. We propose a hybrid 
        model that processes documents at multiple levels of granularity.
        
        The system consists of three main components: (1) a pre-processing module 
        that normalizes document format, (2) a feature extraction module that 
        captures both local and global document features, and (3) a classification 
        module that makes final predictions.
        
        4. Results
        We evaluated our method on three standard datasets: DocumentNet, 
        PaperSet, and ReportBase. Our approach achieves 92% accuracy on 
        DocumentNet, 89% on PaperSet, and 94% on ReportBase.
        
        Table 1: Performance comparison with existing methods
        Method | DocumentNet | PaperSet | ReportBase
        Smith et al. | 85% | 78% | 82%
        Johnson et al. | 88% | 82% | 86%
        Our Method | 92% | 89% | 94%
        
        Figure 1: Architecture of the proposed document analysis system.
        The figure shows the three main components and their interactions.
        
        5. Discussion
        The results demonstrate that our approach significantly outperforms 
        existing methods across all datasets. The improvements are particularly 
        notable for complex documents with multiple sections and varied layouts.
        
        6. Conclusion
        We have presented a novel approach to document analysis that combines 
        the strengths of multiple deep learning architectures. Our method 
        achieves state-of-the-art performance while maintaining computational 
        efficiency. Future work will focus on extending the approach to 
        multilingual documents and real-time processing scenarios.
        
        References
        [1] Smith A. Document Processing: A Survey. Journal of AI, 2022, 15(3): 234-251.
        [2] Brown B. Modern Document Analysis Techniques. Conference on NLP, 2021: 123-134.
        [3] Johnson C. Deep Learning for Documents. Book Publisher, 2023.
        [4] Smith A. et al. CNN for Document Classification. IEEE Transactions, 2022, 45(2): 156-168.
        [5] Johnson D. and Brown E. Transformers for Document Layout. ACL Proceedings, 2023: 789-801.
        """
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(paper_text)
            temp_path = f.name
        
        try:
            # Process with full pipeline
            pipeline = IngestionPipeline(
                use_heuristics=True,
                extract_references=True,
                extract_citations=True,
                extract_figures=True,
                quality_check=True
            )
            
            result = pipeline.ingest_file(temp_path)
            
            # Comprehensive validation
            assert result.success is True
            assert result.error_message == ""
            assert result.quality_score > 70  # Should be high quality
            
            # Check sections
            assert len(result.sections) >= 6
            expected_sections = ['abstract', 'introduction', 'related_work', 'methodology', 'results', 'conclusion', 'references']
            found_sections = [s.lower() for s in result.sections.keys()]
            
            for expected in expected_sections:
                assert any(expected in found for found in found_sections), f"Missing section: {expected}"
            
            # Check metadata
            assert result.metadata.title != ""
            assert len(result.metadata.authors) >= 2
            assert result.metadata.abstract != ""
            assert len(result.metadata.keywords) >= 2
            assert result.metadata.year > 0
            
            # Check references
            assert len(result.references) >= 4
            for ref in result.references:
                assert ref.index > 0
                assert ref.title != ""
                assert ref.year > 0
            
            # Check citations
            assert len(result.citations) >= 5
            for citation in result.citations:
                assert citation.text != ""
                assert citation.context != ""
            
            # Check figures and tables
            assert len(result.figures) >= 1
            assert len(result.tables) >= 1
            
            # Check processing metrics
            assert result.processing_time > 0
            assert len(result.warnings) == 0  # Should be no warnings for good quality
            
        finally:
            os.unlink(temp_path)


if __name__ == "__main__":
    # Run the tests
    pytest.main([__file__, "-v"])
