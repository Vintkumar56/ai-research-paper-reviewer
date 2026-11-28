"""
Simplified ingestion pipeline for research papers.

This module provides basic file processing for document ingestion including:
- File format detection
- Basic text extraction from PDF, TXT, and DOCX files
- Simple section identification
"""

import os
import logging
from pathlib import Path
from typing import Dict, Any
import tempfile

logger = logging.getLogger(__name__)

class IngestionPipeline:
    """
    Simplified pipeline for processing research papers.
    
    Handles basic file processing and text extraction
    without complex parsing or metadata extraction.
    """
    
    def __init__(self):
        """Initialize the ingestion pipeline."""
        self.supported_formats = ['.pdf', '.txt', '.docx']
    
    def process_file(self, file_path: str) -> Dict[str, Any]:
        """
        Process a research paper file.
        
        Args:
            file_path: Path to the research paper file
            
        Returns:
            Dictionary with extracted content and basic metadata
        """
        try:
            logger.info(f"Processing file: {file_path}")
            
            # Check file format
            file_ext = Path(file_path).suffix.lower()
            if file_ext not in self.supported_formats:
                raise ValueError(f"Unsupported file format: {file_ext}")
            
            # Extract text based on file type
            if file_ext == '.pdf':
                text = self._extract_pdf_text(file_path)
            elif file_ext == '.txt':
                text = self._extract_txt_text(file_path)
            elif file_ext == '.docx':
                text = self._extract_docx_text(file_path)
            else:
                text = ""
            
            # Basic section identification
            sections = self._identify_sections(text)
            
            # Extract abstract if available
            abstract = self._extract_abstract(text)
            
            return {
                'success': True,
                'file_path': file_path,
                'full_text': text,
                'sections': sections,
                'abstract': abstract,
                'word_count': len(text.split()),
                'char_count': len(text)
            }
            
        except Exception as e:
            logger.error(f"Failed to process file {file_path}: {str(e)}")
            return {
                'success': False,
                'file_path': file_path,
                'error': str(e),
                'full_text': '',
                'sections': {},
                'abstract': '',
                'word_count': 0,
                'char_count': 0
            }
    
    def _extract_pdf_text(self, file_path: str) -> str:
        """Extract text from PDF file."""
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(file_path)
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            return text
        except ImportError:
            try:
                import pdfplumber
                with pdfplumber.open(file_path) as pdf:
                    text = ""
                    for page in pdf.pages:
                        text += page.extract_text() or ""
                return text
            except ImportError:
                raise ImportError("Neither PyMuPDF nor pdfplumber is available for PDF processing")
        except Exception as e:
            raise Exception(f"Failed to extract text from PDF: {str(e)}")
    
    def _extract_txt_text(self, file_path: str) -> str:
        """Extract text from TXT file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            try:
                with open(file_path, 'r', encoding='latin-1') as f:
                    return f.read()
            except Exception as e:
                raise Exception(f"Failed to read text file: {str(e)}")
        except Exception as e:
            raise Exception(f"Failed to read text file: {str(e)}")
    
    def _extract_docx_text(self, file_path: str) -> str:
        """Extract text from DOCX file."""
        try:
            from docx import Document
            doc = Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except ImportError:
            raise ImportError("python-docx is not available for DOCX processing")
        except Exception as e:
            raise Exception(f"Failed to extract text from DOCX: {str(e)}")
    
    def _identify_sections(self, text: str) -> Dict[str, str]:
        """
        Identify basic sections in the paper.
        
        Args:
            text: Full text of the paper
            
        Returns:
            Dictionary with section names and their content
        """
        sections = {}
        text_lower = text.lower()
        
        # Simple section identification using common patterns
        section_patterns = {
            'abstract': r'abstract[\s\n]+(.*?)(?=\n\s*(introduction|keywords|\d+\.))',
            'introduction': r'introduction[\s\n]+(.*?)(?=\n\s*(related\s+work|methodology|methods|background|preliminaries|\d+\.))',
            'methodology': r'(?:methodology|methods)[\s\n]+(.*?)(?=\n\s*(results|experiments|evaluation|\d+\.))',
            'results': r'results[\s\n]+(.*?)(?=\n\s*(discussion|conclusion|future\s+work|\d+\.))',
            'conclusion': r'conclusion[\s\n]+(.*?)(?=\n\s*(references|bibliography|\d+\.))',
            'references': r'(?:references|bibliography)[\s\n]+(.*)'
        }
        
        import re
        
        for section_name, pattern in section_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                section_content = match.group(1).strip()
                if len(section_content) > 50:  # Only include sections with substantial content
                    sections[section_name] = section_content
        
        return sections
    
    def _extract_abstract(self, text: str) -> str:
        """
        Extract abstract from the paper text.
        
        Args:
            text: Full text of the paper
            
        Returns:
            Abstract text if found, empty string otherwise
        """
        import re
        
        # Look for abstract in the first 2000 characters
        early_text = text[:2000].lower()
        
        # Common abstract patterns
        patterns = [
            r'abstract[:\s\n]+(.*?)(?=\n\s*(keywords|introduction|\d+\.|$))',
            r'abstract[\n]+(.*?)(?=\n\s*(keywords|introduction|\d+\.|$))',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, early_text, re.IGNORECASE | re.DOTALL)
            if match:
                abstract = match.group(1).strip()
                # Clean up the abstract
                abstract = re.sub(r'\s+', ' ', abstract)
                if 50 <= len(abstract) <= 1000:  # Reasonable abstract length
                    return abstract
        
        return ""
