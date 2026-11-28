"""
Test suite for RAG engine and compliance checking.

This test suite validates:
- Guideline storage and management
- Embedding generation and caching
- Retrieval engine functionality
- RAG pipeline integration
- Compliance checking logic
- Error handling and edge cases
"""

import pytest
import tempfile
import os
from unittest.mock import patch, MagicMock

# Import modules we're testing
from src.rag import (
    GuidelineStore, 
    EmbeddingManager, 
    RetrievalEngine, 
    RAGEngine, 
    ComplianceChecker,
    GuidelineDocument,
    GuidelineChunk
)


class TestGuidelineStore:
    """Test cases for GuidelineStore class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.store = GuidelineStore(self.temp_dir)
    
    def teardown_method(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_store_initialization(self):
        """Test store initialization."""
        assert self.store is not None
        assert os.path.exists(self.store.storage_dir)
        assert isinstance(self.store.documents, dict)
        assert isinstance(self.store.metadata, dict)
    
    def test_add_guideline_document(self):
        """Test adding a guideline document."""
        doc_id = self.store.add_guideline_document(
            venue="IEEE",
            publisher="IEEE",
            category="formatting",
            title="Test Guideline",
            content="This is a test guideline for formatting.",
            tags=["test", "formatting"],
            priority="high"
        )
        
        assert doc_id is not None
        assert doc_id in self.store.documents
        
        document = self.store.documents[doc_id]
        assert document.venue == "IEEE"
        assert document.title == "Test Guideline"
        assert document.category == "formatting"
        assert document.priority == "high"
    
    def test_chunk_document(self):
        """Test document chunking."""
        # Add a document first
        doc_id = self.store.add_guideline_document(
            venue="IEEE",
            publisher="IEEE",
            category="formatting",
            title="Test Guideline",
            content="This is section 1. This is section 2. This is section 3. " * 10,
            tags=["test"],
            priority="medium"
        )
        
        # Chunk the document
        chunks = self.store.chunk_document(doc_id, strategy='semantic')
        
        assert len(chunks) > 0
        assert all(isinstance(chunk, GuidelineChunk) for chunk in chunks)
        assert all(chunk.document_id == doc_id for chunk in chunks)
    
    def test_search_guidelines(self):
        """Test guideline search."""
        # Add test documents
        self.store.add_guideline_document(
            venue="IEEE",
            publisher="IEEE",
            category="formatting",
            title="Formatting Guidelines",
            content="Papers should be formatted in two columns with proper margins.",
            tags=["formatting", "columns"],
            priority="high"
        )
        
        self.store.add_guideline_document(
            venue="ACM",
            publisher="ACM",
            category="content",
            title="Content Guidelines",
            content="Abstract should be concise and summarize the paper contributions.",
            tags=["content", "abstract"],
            priority="medium"
        )
        
        # Search for formatting guidelines
        results = self.store.search_guidelines("formatting columns", limit=5)
        
        assert len(results) > 0
        assert any("Formatting Guidelines" in result.get('metadata', {}).get('document_title', '') for result in results)
    
    def test_get_venue_guidelines(self):
        """Test getting venue-specific guidelines."""
        # Add IEEE guidelines
        self.store.add_guideline_document(
            venue="IEEE",
            publisher="IEEE",
            category="formatting",
            title="IEEE Formatting",
            content="IEEE formatting requirements.",
            tags=["ieee", "formatting"],
            priority="high"
        )
        
        # Add ACM guidelines
        self.store.add_guideline_document(
            venue="ACM",
            publisher="ACM",
            category="formatting",
            title="ACM Formatting",
            content="ACM formatting requirements.",
            tags=["acm", "formatting"],
            priority="high"
        )
        
        # Get IEEE guidelines
        ieee_guidelines = self.store.get_venue_guidelines("IEEE")
        
        assert len(ieee_guidelines) == 1
        assert ieee_guidelines[0]['venue'] == "IEEE"
        assert "IEEE Formatting" in ieee_guidelines[0]['title']
    
    def test_delete_document(self):
        """Test document deletion."""
        # Add a document
        doc_id = self.store.add_guideline_document(
            venue="IEEE",
            publisher="IEEE",
            category="test",
            title="Test Document",
            content="Test content",
            tags=["test"],
            priority="low"
        )
        
        assert doc_id in self.store.documents
        
        # Delete the document
        success = self.store.delete_document(doc_id)
        
        assert success is True
        assert doc_id not in self.store.documents
    
    def test_get_statistics(self):
        """Test statistics generation."""
        # Add some documents
        self.store.add_guideline_document(
            venue="IEEE",
            publisher="IEEE",
            category="formatting",
            title="IEEE Formatting",
            content="IEEE formatting requirements.",
            tags=["ieee"],
            priority="high"
        )
        
        self.store.add_guideline_document(
            venue="ACM",
            publisher="ACM",
            category="content",
            title="ACM Content",
            content="ACM content requirements.",
            tags=["acm"],
            priority="medium"
        )
        
        stats = self.store.get_statistics()
        
        assert stats['total_documents'] == 2
        assert 'IEEE' in stats['venues']
        assert 'ACM' in stats['venues']
        assert 'formatting' in stats['categories']
        assert 'content' in stats['categories']


class TestEmbeddingManager:
    """Test cases for EmbeddingManager class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        from src.rag.embedding_manager import EmbeddingConfig
        
        self.config = EmbeddingConfig(
            model_name="all-MiniLM-L6-v2",
            batch_size=2,
            cache_embeddings=True
        )
        
        # Mock sentence-transformers for testing
        self.mock_model = MagicMock()
        self.mock_model.encode.return_value = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    
    @patch('src.rag.embedding_manager.HAS_SENTENCE_TRANSFORMERS', True)
    @patch('src.rag.embedding_manager.SentenceTransformer')
    def test_embedding_generation(self, mock_sentence_transformer):
        """Test text embedding generation."""
        # Setup mock
        mock_sentence_transformer.return_value = self.mock_model
        
        # Create manager
        manager = EmbeddingManager(self.config)
        
        # Generate embeddings
        texts = ["This is a test sentence.", "Another test sentence."]
        result = manager.embed_texts(texts)
        
        # Validate results
        assert result is not None
        assert len(result.chunk_ids) == 2
        assert result.embeddings.shape[0] == 2
        assert result.embeddings.shape[1] == 3  # Mock dimension
        assert result.model_name == self.config.model_name
    
    @patch('src.rag.embedding_manager.HAS_SENTENCE_TRANSFORMERS', False)
    def test_no_sentence_transformers(self):
        """Test behavior when sentence-transformers is not available."""
        with pytest.raises(ImportError):
            EmbeddingManager(self.config)
    
    @patch('src.rag.embedding_manager.HAS_SENTENCE_TRANSFORMERS', True)
    @patch('src.rag.embedding_manager.SentenceTransformer')
    def test_similarity_computation(self, mock_sentence_transformer):
        """Test similarity computation."""
        # Setup mock
        mock_sentence_transformer.return_value = self.mock_model
        
        # Create manager
        manager = EmbeddingManager(self.config)
        
        # Test similarity
        embedding1 = [0.1, 0.2, 0.3]
        embedding2 = [0.1, 0.2, 0.3]
        
        similarity = manager.compute_similarity(embedding1, embedding2, 'cosine')
        
        assert isinstance(similarity, float)
        assert 0 <= similarity <= 1
    
    def test_model_info(self):
        """Test model information retrieval."""
        with patch('src.rag.embedding_manager.HAS_SENTENCE_TRANSFORMERS', True):
            with patch('src.rag.embedding_manager.SentenceTransformer', return_value=self.mock_model):
                manager = EmbeddingManager(self.config)
                info = manager.get_model_info()
                
                assert info['name'] == self.config.model_name
                assert 'dimension' in info
                assert 'description' in info


class TestRetrievalEngine:
    """Test cases for RetrievalEngine class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock embedding manager
        self.mock_embedding_manager = MagicMock()
        
        # Mock embedding config
        mock_config = MagicMock()
        mock_config.embedding_dim = 384
        self.mock_embedding_manager.config = mock_config
        
        # Create retrieval engine
        from src.rag.retrieval_engine import RetrievalConfig
        config = RetrievalConfig(top_k=5, similarity_threshold=0.7)
        
        with patch('src.rag.retrieval_engine.HAS_FAISS', True):
            self.engine = RetrievalEngine(self.mock_embedding_manager, config)
    
    def test_engine_initialization(self):
        """Test engine initialization."""
        assert self.engine is not None
        assert self.engine.config.top_k == 5
        assert self.engine.config.similarity_threshold == 0.7
    
    @patch('src.rag.retrieval_engine.HAS_FAISS', False)
    def test_no_faiss(self):
        """Test behavior when FAISS is not available."""
        from src.rag.retrieval_engine import RetrievalConfig
        config = RetrievalConfig()
        
        engine = RetrievalEngine(self.mock_embedding_manager, config)
        
        # Should handle gracefully
        success = engine.build_index([])
        assert success is False
    
    def test_filter_chunks(self):
        """Test chunk filtering."""
        # Create test chunks
        from src.rag.guideline_store import GuidelineChunk
        
        chunks = [
            GuidelineChunk(
                id="chunk1",
                document_id="doc1",
                chunk_index=0,
                content="IEEE formatting guidelines",
                metadata={'venue': 'IEEE', 'category': 'formatting'}
            ),
            GuidelineChunk(
                id="chunk2",
                document_id="doc2",
                chunk_index=0,
                content="ACM content guidelines",
                metadata={'venue': 'ACM', 'category': 'content'}
            )
        ]
        
        self.engine.chunks = chunks
        
        # Filter by venue
        ieee_chunks = self.engine._filter_chunks(venue='IEEE')
        assert len(ieee_chunks) == 1
        assert ieee_chunks[0].metadata['venue'] == 'IEEE'
        
        # Filter by category
        formatting_chunks = self.engine._filter_chunks(category='formatting')
        assert len(formatting_chunks) == 1
        assert formatting_chunks[0].metadata['category'] == 'formatting'


class TestRAGEngine:
    """Test cases for RAGEngine class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create RAG engine with mocked components
        with patch('src.rag.rag_engine.GuidelineStore') as mock_store, \
             patch('src.rag.rag_engine.EmbeddingManager') as mock_manager, \
             patch('src.rag.rag_engine.RetrievalEngine') as mock_engine:
            
            # Setup mocks
            mock_store_instance = MagicMock()
            mock_store_instance.get_statistics.return_value = {'total_documents': 5}
            mock_store.return_value = mock_store_instance
            
            mock_manager_instance = MagicMock()
            mock_manager_instance.config.embedding_dim = 384
            mock_manager_instance.get_statistics.return_value = {'total_embeddings': 10}
            mock_manager.return_value = mock_manager_instance
            
            mock_engine_instance = MagicMock()
            mock_engine_instance.get_statistics.return_value = {'index_size': 10}
            mock_engine.return_value = mock_engine_instance
            
            self.rag = RAGEngine(self.temp_dir)
    
    def teardown_method(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_rag_initialization(self):
        """Test RAG engine initialization."""
        assert self.rag is not None
        assert hasattr(self.rag, 'guideline_store')
        assert hasattr(self.rag, 'embedding_manager')
        assert hasattr(self.rag, 'retrieval_engine')
    
    def test_retrieve_guidelines(self):
        """Test guideline retrieval."""
        # Mock retrieval results
        mock_results = [
            {
                'content': 'IEEE formatting guidelines',
                'metadata': {'venue': 'IEEE', 'category': 'formatting'},
                'similarity_score': 0.9
            }
        ]
        
        self.rag.retrieval_engine.retrieve_guidelines.return_value = mock_results
        
        # Test retrieval
        result = self.rag.retrieve_guidelines(
            query="formatting guidelines",
            venue="IEEE",
            top_k=5
        )
        
        assert result.query == "formatting guidelines"
        assert result.venue == "IEEE"
        assert len(result.retrieved_guidelines) == 1
        assert result.retrieved_guidelines[0]['content'] == "IEEE formatting guidelines"
    
    def test_inject_guidelines_into_context(self):
        """Test guideline injection into context."""
        # Mock retrieval results
        mock_results = [
            {
                'content': 'IEEE formatting guidelines',
                'metadata': {'venue': 'IEEE', 'category': 'formatting'},
                'similarity_score': 0.9
            }
        ]
        
        self.rag.retrieval_engine.retrieve_guidelines.return_value = mock_results
        
        # Test injection
        context = {
            'title': 'Test Paper',
            'abstract': 'Test abstract content',
            'introduction': 'Test introduction content'
        }
        
        enhanced_context = self.rag.inject_guidelines_into_context(
            context=context,
            venue="IEEE",
            paper_sections=['abstract', 'introduction']
        )
        
        assert 'retrieved_guidelines' in enhanced_context
        assert enhanced_context['guidelines_injected'] is True
        assert 'abstract' in enhanced_context['retrieved_guidelines']
        assert 'introduction' in enhanced_context['retrieved_guidelines']
    
    def test_get_statistics(self):
        """Test statistics retrieval."""
        stats = self.rag.get_statistics()
        
        assert 'config' in stats
        assert 'guideline_store' in stats
        assert 'embedding_manager' in stats
        assert 'retrieval_engine' in stats
        assert 'rag_engine' in stats


class TestComplianceChecker:
    """Test cases for ComplianceChecker class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        # Mock RAG engine
        self.mock_rag = MagicMock()
        
        # Create compliance checker
        self.checker = ComplianceChecker(self.mock_rag)
    
    def test_checker_initialization(self):
        """Test checker initialization."""
        assert self.checker is not None
        assert hasattr(self.checker, 'rag_engine')
        assert hasattr(self.checker, 'severity_weights')
        assert hasattr(self.checker, 'section_weights')
    
    def test_check_compliance(self):
        """Test compliance checking."""
        # Mock RAG response
        mock_guidelines = {
            'formatting': [
                {
                    'title': 'Abstract Length',
                    'content': 'Abstract should be 250-500 words',
                    'importance': 'high',
                    'source': 'venue_specific'
                }
            ],
            'general': []
        }
        
        self.mock_rag.get_compliance_checklist.return_value = mock_guidelines
        
        # Test compliance check
        paper_content = {
            'abstract': 'This is a test abstract that is very long and exceeds the recommended word count limit of 500 words. ' * 10,
            'introduction': 'This is the introduction section with proper content.',
            'methodology': 'This is the methodology section with detailed description.'
        }
        
        report = self.checker.check_compliance(
            paper_content=paper_content,
            target_venue="IEEE Conference",
            paper_info={'title': 'Test Paper'}
        )
        
        # Validate report
        assert report.venue == "IEEE Conference"
        assert report.overall_compliance_score >= 0
        assert isinstance(report.issues, list)
        assert isinstance(report.section_scores, dict)
        assert isinstance(report.recommendations, list)
    
    def test_section_compliance_checking(self):
        """Test section-specific compliance checking."""
        guidelines = {
            'general': [
                {
                    'title': 'Abstract Guidelines',
                    'content': 'Abstract should not contain citations',
                    'importance': 'high',
                    'source': 'venue_specific'
                }
            ]
        }
        
        # Test abstract with citations (violation)
        issues, score = self.checker._check_section_compliance(
            'abstract', 
            'This abstract contains [1] citations.',
            guidelines
        )
        
        assert len(issues) > 0
        assert score < 100.0
        assert issues[0].section == 'abstract'
        assert 'citations' in issues[0].description.lower()
    
    def test_guideline_violation_detection(self):
        """Test guideline violation detection."""
        # Test abstract violations
        violations = self.checker._detect_common_violations(
            'abstract',
            'this is a very long abstract ' * 50 + ' [1] with citations',
            'abstract should be concise and without citations'
        )
        
        assert violations is not None
        assert violations['severity'] in ['critical', 'high', 'medium', 'low']
        assert 'suggestion' in violations
        assert 'confidence' in violations
    
    def test_overall_score_calculation(self):
        """Test overall compliance score calculation."""
        section_scores = {
            'abstract': 80.0,
            'introduction': 90.0,
            'methodology': 85.0,
            'results': 95.0,
            'discussion': 88.0,
            'conclusion': 92.0
        }
        
        overall_score = self.checker._calculate_overall_compliance_score(section_scores)
        
        assert 0 <= overall_score <= 100
        assert isinstance(overall_score, float)
    
    def test_recommendation_generation(self):
        """Test recommendation generation."""
        from src.rag.compliance_checker import ComplianceIssue
        
        issues = [
            ComplianceIssue(
                section='abstract',
                guideline_title='Abstract Length',
                description='Abstract too long',
                severity='high',
                suggestion='Shorten abstract',
                guideline_source='venue',
                confidence=0.9
            ),
            ComplianceIssue(
                section='introduction',
                guideline_title='Introduction Content',
                description='Insufficient background',
                severity='medium',
                suggestion='Add more background',
                guideline_source='venue',
                confidence=0.7
            )
        ]
        
        guidelines = {'general': [], 'formatting': []}
        
        recommendations = self.checker._generate_recommendations(issues, guidelines)
        
        assert len(recommendations) > 0
        assert isinstance(recommendations, list)
        assert all(isinstance(rec, str) for rec in recommendations)
    
    def test_statistics_tracking(self):
        """Test statistics tracking."""
        # Mock RAG response
        mock_guidelines = {'general': [], 'formatting': [], 'structure': [], 'citation': [], 'content': []}
        self.mock_rag.get_compliance_checklist.return_value = mock_guidelines
        
        # Check compliance for multiple papers
        for i in range(3):
            self.checker.check_compliance(
                paper_content={'abstract': f'Test abstract {i}'},
                target_venue="IEEE Conference"
            )
        
        stats = self.checker.get_statistics()
        
        assert stats['papers_checked'] == 3
        assert 'average_compliance_score' in stats
        assert 'venue_check_counts' in stats
        assert 'IEEE Conference' in stats['venue_check_counts']
    
    def test_report_export(self):
        """Test compliance report export."""
        # Create a mock report
        from src.rag.compliance_checker import ComplianceReport
        
        report = ComplianceReport(
            paper_info={'title': 'Test Paper'},
            venue='IEEE Conference',
            overall_compliance_score=85.0,
            issues=[],
            section_scores={'abstract': 90.0},
            guideline_coverage={'formatting': 5},
            recommendations=['No major issues'],
            processing_metadata={'processing_time': 1.5}
        )
        
        # Test JSON export
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            json_path = f.name
        
        try:
            success = self.checker.export_compliance_report(report, json_path, 'json')
            assert success is True
            assert os.path.exists(json_path)
            
            # Check file content
            with open(json_path, 'r') as f:
                content = f.read()
                assert 'Test Paper' in content
                assert '85.0' in content
                
        finally:
            if os.path.exists(json_path):
                os.unlink(json_path)
        
        # Test text export
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            txt_path = f.name
        
        try:
            success = self.checker.export_compliance_report(report, txt_path, 'txt')
            assert success is True
            assert os.path.exists(txt_path)
            
            # Check file content
            with open(txt_path, 'r') as f:
                content = f.read()
                assert 'COMPLIANCE CHECK REPORT' in content
                assert 'IEEE Conference' in content
                
        finally:
            if os.path.exists(txt_path):
                os.unlink(txt_path)


class TestIntegration:
    """Integration tests for the complete RAG system."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
    
    def teardown_method(self):
        """Clean up test fixtures."""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_end_to_end_workflow(self):
        """Test complete end-to-end RAG workflow."""
        # This test would require actual sentence-transformers and FAISS
        # For now, we'll test the integration structure
        
        # Create guideline store
        store = GuidelineStore(self.temp_dir)
        
        # Add sample guidelines
        doc_id = store.add_guideline_document(
            venue="IEEE",
            publisher="IEEE",
            category="formatting",
            title="IEEE Formatting Guidelines",
            content="IEEE papers should be formatted in two columns with proper margins. Abstract should be 250-500 words without citations.",
            tags=["formatting", "ieee"],
            priority="high"
        )
        
        assert doc_id is not None
        
        # Create chunks
        chunks = store.chunk_document(doc_id)
        assert len(chunks) > 0
        
        # Test search functionality
        results = store.search_guidelines("IEEE formatting", limit=5)
        assert len(results) > 0
        
        # Test venue-specific retrieval
        ieee_guidelines = store.get_venue_guidelines("IEEE")
        assert len(ieee_guidelines) == 1
        assert ieee_guidelines[0]['venue'] == 'IEEE'
        
        # Test statistics
        stats = store.get_statistics()
        assert stats['total_documents'] == 1
        assert 'IEEE' in stats['venues']
        assert 'formatting' in stats['categories']


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
