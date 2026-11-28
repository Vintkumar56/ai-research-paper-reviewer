"""
Streamlit UI for Research Paper Review System.

This system runs entirely on local Ollama and requires no API keys.
All AI operations are performed locally using the llama3 model.
"""

import streamlit as st
import os
import sys
import time
import tempfile
from typing import Dict, List, Any, Optional
from datetime import datetime
import json

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.llm_connector import LLMConnector
from agents.paper_analyzer import PaperAnalyzer
from agents.compliance_checker import ComplianceChecker
from agents.quality_scorer import QualityScorer
from agents.venue_recommender import VenueRecommender
from ingestion.pipeline import IngestionPipeline


class StreamlitUI:
    """
    Main Streamlit UI class for the research paper review system.
    
    Lightweight initialization - no heavy operations at startup.
    """
    
    def __init__(self):
        """Initialize UI with minimal setup."""
        self.setup_page_config()
        self.initialize_session_state()
        # Note: LLM connector and agents created lazily when needed
        
    def setup_page_config(self):
        """Configure Streamlit page settings."""
        st.set_page_config(
            page_title="Research Paper Review System",
            page_icon="📄",
            layout="wide",
            initial_sidebar_state="expanded"
        )
    
    def initialize_session_state(self):
        """Initialize Streamlit session state variables."""
        if 'backend_initialized' not in st.session_state:
            st.session_state.backend_initialized = False
        if 'uploaded_file' not in st.session_state:
            st.session_state.uploaded_file = None
        if 'paper_content' not in st.session_state:
            st.session_state.paper_content = {}
        if 'analysis_results' not in st.session_state:
            st.session_state.analysis_results = {}
        if 'selected_venue' not in st.session_state:
            st.session_state.selected_venue = "IEEE Conference"
    
    def setup_backend_components(self):
        """Initialize backend components lazily when needed."""
        if not st.session_state.backend_initialized:
            try:
                with st.spinner("Initializing AI components..."):
                    # Initialize LLM connector
                    self.llm_connector = LLMConnector()
                    
                    # Initialize agents (they will create their own LLM connectors when needed)
                    self.paper_analyzer = PaperAnalyzer(self.llm_connector)
                    self.compliance_checker = ComplianceChecker(self.llm_connector)
                    self.quality_scorer = QualityScorer(self.llm_connector)
                    self.venue_selector = VenueRecommender(self.llm_connector)
                    
                    # Initialize other components
                    self.ingestion_pipeline = IngestionPipeline()
                    
                    st.session_state.backend_initialized = True
                    st.success("✅ AI components initialized successfully!")
                    
            except Exception as e:
                st.error(f"❌ Failed to initialize backend: {str(e)}")
                st.session_state.backend_initialized = False
    
    def display_header(self):
        """Display the application header."""
        st.title("📄 Research Paper Review System")
        st.markdown("---")
        st.markdown("""
        **AI-powered research paper evaluation using local Ollama LLM**
        
        Upload your research paper to get comprehensive feedback on:
        - Academic quality and structure
        - Compliance with publication guidelines
        - Submission readiness score
        - Suitable venue recommendations
        
        
        This system uses Ollama locally and does NOT require OpenAI.
        """)
    
    def display_sidebar(self):
        """Display sidebar with controls."""
        st.sidebar.header("🔧 Configuration")
        
        # Venue selection
        venues = ["IEEE Conference", "ACM Conference", "Springer Journal", "Nature Journal", "Science Journal"]
        st.session_state.selected_venue = st.sidebar.selectbox(
            "Target Publication Venue",
            venues,
            index=0
        )
        
        # Model info - only show if backend and LLM connector are initialized
        if st.session_state.backend_initialized and self.llm_connector is not None:
            model_info = self.llm_connector.get_model_info()
            st.sidebar.markdown("---")
            st.sidebar.markdown("### 🤖 Model Information")
            st.sidebar.json(model_info)
        
        # File upload
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 📁 Upload Paper")
        uploaded_file = st.sidebar.file_uploader(
            "Choose a research paper",
            type=['pdf', 'txt', 'docx'],
            help="Upload your research paper for analysis"
        )
        
        if uploaded_file is not None:
            st.session_state.uploaded_file = uploaded_file
            self.process_uploaded_file(uploaded_file)
    
    def process_uploaded_file(self, uploaded_file):
        """Process uploaded file."""
        try:
            with st.spinner("Processing paper..."):
                # Save file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                # Process with ingestion pipeline
                result = self.ingestion_pipeline.process_file(tmp_file_path)
                
                # Update session state
                st.session_state.paper_content = result
                st.success(f"✅ Successfully processed: {uploaded_file.name}")
                
                # Clean up
                os.unlink(tmp_file_path)
                
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
    
    def analyze_paper(self):
        """Analyze uploaded paper."""
        if not st.session_state.paper_content:
            st.warning("⚠️ Please upload a research paper first.")
            return
        
        if st.button("🚀 Start Analysis", type="primary"):
            with st.spinner("🤖 AI is analyzing your paper..."):
                try:
                    # Paper analysis
                    st.info("📝 Analyzing paper structure and content...")
                    analysis_result = self.paper_analyzer.process({
                        'sections': st.session_state.paper_content.get('sections', {})
                    })
                    
                    # Compliance check
                    st.info("📋 Checking compliance with guidelines...")
                    guidelines = self.rag_engine.retrieve_guidelines(
                        st.session_state.paper_content,
                        st.session_state.selected_venue
                    )
                    
                    compliance_result = self.compliance_checker.process({
                        'paper_content': str(st.session_state.paper_content),
                        'guidelines': str(guidelines),
                        'venue': st.session_state.selected_venue
                    })
                    
                    # Quality scoring
                    st.info("📊 Assessing paper quality...")
                    quality_result = self.quality_scorer.process({
                        'paper_content': str(st.session_state.paper_content),
                        'analysis': analysis_result
                    })
                    
                    # Venue recommendations
                    st.info("🎯 Finding suitable venues...")
                    venue_result = self.venue_selector.process({
                        'paper_content': str(st.session_state.paper_content),
                        'abstract': st.session_state.paper_content.get('abstract', '')
                    })
                    
                    # Store results
                    st.session_state.analysis_results = {
                        'analysis': analysis_result,
                        'compliance': compliance_result,
                        'quality': quality_result,
                        'venues': venue_result
                    }
                    
                    st.success("✅ Analysis completed successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Error during analysis: {str(e)}")
    
    def display_results(self):
        """Display analysis results."""
        if not st.session_state.analysis_results:
            st.info("📊 Analysis results will appear here after processing.")
            return
        
        results = st.session_state.analysis_results
        
        # Paper Structure Analysis
        if 'analysis' in results:
            st.markdown("## 📝 Paper Structure Analysis")
            analysis_data = results['analysis']['analysis']
            
            for section_name, analysis in analysis_data.items():
                with st.expander(f"📄 {section_name.title()} Section"):
                    st.markdown(analysis)
        
        # Compliance Check
        if 'compliance' in results:
            st.markdown("## 📋 Compliance Check")
            st.markdown(results['compliance']['compliance_report'])
        
        # Quality Assessment
        if 'quality' in results:
            st.markdown("## 📊 Quality Assessment")
            st.markdown(results['quality']['quality_assessment'])
        
        # Venue Recommendations
        if 'venues' in results:
            st.markdown("## 🎯 Venue Recommendations")
            st.markdown(results['venues']['venue_recommendations'])
        
        # Export results
        st.markdown("---")
        if st.button("📥 Export Results"):
            self.export_results()
    
    def export_results(self):
        """Export analysis results to JSON."""
        results_json = json.dumps(st.session_state.analysis_results, indent=2)
        st.download_button(
            label="📥 Download Analysis Results",
            data=results_json,
            file_name=f"paper_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    
    def run(self):
        """Run the main Streamlit application."""
        self.display_header()
        self.display_sidebar()
        
        st.markdown("---")
        
        # Analysis section
        self.analyze_paper()
        
        # Results section
        self.display_results()
        
        # Footer
        st.markdown("---")
        st.markdown("""
        **About this system:**  
        This research paper review system uses local AI (Ollama with Llama3) to provide comprehensive feedback on academic papers. No external API calls are made, ensuring complete privacy and offline operation.
        """)


def main():
    """Main function to run the Streamlit app."""
    app = StreamlitUI()
    app.run()


if __name__ == "__main__":
    main()
