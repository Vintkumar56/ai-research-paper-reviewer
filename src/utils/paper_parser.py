"""
Paper parser for extracting text from PDF and text files.
"""

import io
import re
from typing import Dict, Any, Optional
import PyPDF2
from pdfplumber import PDF
import docx


class PaperParser:
    """
    Parser for extracting and structuring content from research papers.
    """
    
    def __init__(self):
        """Initialize the paper parser."""
        self.section_patterns = {
            'abstract': r'(?i)abstract',
            'introduction': r'(?i)(introduction|background|motivation)',
            'methodology': r'(?i)(methodology|methods|approach|technique)',
            'results': r'(?i)(results|experiments|evaluation)',
            'conclusion': r'(?i)(conclusion|conclusions|discussion|future work)',
            'references': r'(?i)(references|bibliography|citations)'
        }
    
    def parse_pdf(self, pdf_file) -> Dict[str, str]:
        """
        Parse a PDF file and extract structured content.
        
        Args:
            pdf_file: Uploaded PDF file object
            
        Returns:
            Dictionary mapping section names to content
        """
        try:
            # Read PDF content
            pdf_bytes = pdf_file.read()
            pdf_stream = io.BytesIO(pdf_bytes)
            
            # Try pdfplumber first (better for text extraction)
            try:
                import pdfplumber
                with pdfplumber.open(pdf_stream) as pdf:
                    full_text = ""
                    for page in pdf.pages:
                        page_text = page.extract_text()
                        if page_text:
                            full_text += page_text + "\n"
            except ImportError:
                # Fallback to PyPDF2
                full_text = self._extract_with_pypdf2(pdf_stream)
            
            # Structure the content
            return self._structure_content(full_text)
        
        except Exception as e:
            raise Exception(f"Error parsing PDF: {str(e)}")
    
    def parse_text(self, text_file) -> Dict[str, str]:
        """
        Parse a text file and extract structured content.
        
        Args:
            text_file: Uploaded text file object
            
        Returns:
            Dictionary mapping section names to content
        """
        try:
            # Read text content
            text_content = text_file.read().decode('utf-8')
            
            # Structure the content
            return self._structure_content(text_content)
        
        except Exception as e:
            raise Exception(f"Error parsing text file: {str(e)}")
    
    def parse_docx(self, docx_file) -> Dict[str, str]:
        """
        Parse a DOCX file and extract structured content.
        
        Args:
            docx_file: Uploaded DOCX file object
            
        Returns:
            Dictionary mapping section names to content
        """
        try:
            # Read DOCX content
            docx_bytes = docx_file.read()
            docx_stream = io.BytesIO(docx_bytes)
            
            doc = docx.Document(docx_stream)
            full_text = ""
            
            for paragraph in doc.paragraphs:
                full_text += paragraph.text + "\n"
            
            # Structure the content
            return self._structure_content(full_text)
        
        except Exception as e:
            raise Exception(f"Error parsing DOCX file: {str(e)}")
    
    def _extract_with_pypdf2(self, pdf_stream) -> str:
        """
        Extract text using PyPDF2 as fallback.
        
        Args:
            pdf_stream: PDF file stream
            
        Returns:
            Extracted text
        """
        text = ""
        pdf_reader = PyPDF2.PdfReader(pdf_stream)
        
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        
        return text
    
    def _structure_content(self, full_text: str) -> Dict[str, str]:
        """
        Structure the extracted text into sections.
        
        Args:
            full_text: Full text of the paper
            
        Returns:
            Dictionary mapping section names to content
        """
        sections = {}
        
        # Clean the text
        cleaned_text = self._clean_text(full_text)
        
        # Find section boundaries
        section_positions = self._find_section_boundaries(cleaned_text)
        
        # Extract content for each section
        sorted_sections = sorted(section_positions.items(), key=lambda x: x[1])
        
        for i, (section_name, start_pos) in enumerate(sorted_sections):
            # Find end position (next section or end of text)
            if i < len(sorted_sections) - 1:
                end_pos = sorted_sections[i + 1][1]
            else:
                end_pos = len(cleaned_text)
            
            # Extract section content
            section_content = cleaned_text[start_pos:end_pos].strip()
            
            # Clean section content
            section_content = self._clean_section_content(section_content, section_name)
            
            if section_content:
                sections[section_name] = section_content
        
        # If no sections were found, put everything in 'introduction'
        if not sections:
            sections['introduction'] = cleaned_text
        
        return sections
    
    def _clean_text(self, text: str) -> str:
        """
        Clean the extracted text.
        
        Args:
            text: Raw text
            
        Returns:
            Cleaned text
        """
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers and headers/footers
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        
        # Fix common PDF extraction issues
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Add space between words
        text = re.sub(r'(\w)-\s*(\w)', r'\1\2', text)  # Fix hyphenated words
        
        return text.strip()
    
    def _clean_section_content(self, content: str, section_name: str) -> str:
        """
        Clean individual section content.
        
        Args:
            content: Raw section content
            section_name: Name of the section
            
        Returns:
            Cleaned section content
        """
        # Remove section header
        for pattern in self.section_patterns.values():
            content = re.sub(pattern, '', content, flags=re.IGNORECASE, count=1)
        
        # Remove common artifacts
        content = re.sub(r'^\s*[A-Z]+\s*$', '', content, flags=re.MULTILINE)  # Remove all-caps lines
        content = re.sub(r'^\s*\d+\.\d+\s*$', '', content, flags=re.MULTILINE)  # Remove section numbers
        
        # Clean whitespace
        content = re.sub(r'\s+', ' ', content)
        
        return content.strip()
    
    def _find_section_boundaries(self, text: str) -> Dict[str, int]:
        """
        Find the positions of different sections in the text.
        
        Args:
            text: Full text of the paper
            
        Returns:
            Dictionary mapping section names to their start positions
        """
        positions = {}
        
        for section_name, pattern in self.section_patterns.items():
            # Look for section headers
            matches = list(re.finditer(pattern, text))
            
            if matches:
                # Use the first match
                positions[section_name] = matches[0].start()
        
        return positions
    
    def extract_metadata(self, text: str) -> Dict[str, Any]:
        """
        Extract metadata from the paper text.
        
        Args:
            text: Full text of the paper
            
        Returns:
            Dictionary containing metadata
        """
        metadata = {}
        
        # Extract title (usually the first line or two)
        lines = text.split('\n')
        title_candidates = []
        
        for i, line in enumerate(lines[:5]):  # Check first 5 lines
            line = line.strip()
            if len(line) > 10 and len(line) < 200:  # Reasonable title length
                if not re.match(r'\d+', line) and not line.isupper():  # Not a page number or header
                    title_candidates.append(line)
        
        if title_candidates:
            metadata['title'] = title_candidates[0]
        
        # Extract authors (look for patterns like "John Doe", "J. Doe", etc.)
        author_pattern = r'([A-Z][a-z]+\s+[A-Z][a-z]+|[A-Z]\.\s*[A-Z][a-z]+)'
        authors = re.findall(author_pattern, text[:1000])  # Search in first 1000 chars
        
        if authors:
            metadata['authors'] = authors[:5]  # Limit to first 5 authors
        
        # Extract keywords (look for "Keywords:" section)
        keyword_match = re.search(r'(?i)keywords?\s*[:\-]\s*(.+)', text)
        if keyword_match:
            keywords = keyword_match.group(1).split(',')
            metadata['keywords'] = [k.strip() for k in keywords[:10]]  # Limit to 10 keywords
        
        # Extract abstract (already handled in section parsing)
        abstract_match = re.search(r'(?i)abstract\s*[:\-]?\s*(.+?)(?=\n\s*(introduction|background|1\.|I\.))', 
                                  text, re.DOTALL)
        if abstract_match:
            metadata['abstract'] = abstract_match.group(1).strip()
        
        return metadata
    
    def get_paper_stats(self, sections: Dict[str, str]) -> Dict[str, Any]:
        """
        Get statistics about the parsed paper.
        
        Args:
            sections: Dictionary of parsed sections
            
        Returns:
            Dictionary containing paper statistics
        """
        stats = {
            'total_sections': len(sections),
            'total_words': 0,
            'section_word_counts': {},
            'has_abstract': 'abstract' in sections,
            'has_references': 'references' in sections
        }
        
        for section_name, content in sections.items():
            word_count = len(content.split())
            stats['section_word_counts'][section_name] = word_count
            stats['total_words'] += word_count
        
        return stats
