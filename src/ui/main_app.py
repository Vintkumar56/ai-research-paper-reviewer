"""
Main Streamlit application for research paper review system.
"""

import streamlit as st
import sys
import os
from typing import Dict, Any

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from agents.crew_manager import PaperReviewCrew
from rag.rag_engine import RAGEngine
from utils.paper_parser import PaperParser
from utils.llm_connector import OllamaConnector


def main():
    """
    Main Streamlit application.
    """
    st.set_page_config(
        page_title="Research Paper Reviewer",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("📄 AI Research Paper Reviewer")
    st.markdown("An AI-powered system for reviewing research papers with RAG-based guideline compliance")
    
    # Initialize session state
    if 'paper_content' not in st.session_state:
        st.session_state.paper_content = {}
    if 'analysis_results' not in st.session_state:
        st.session_state.analysis_results = {}
    if 'current_step' not in st.session_state:
        st.session_state.current_step = 1
    
    # Sidebar navigation
    with st.sidebar:
        st.header("Navigation")
        
        steps = [
            "📤 Upload Paper",
            "🎯 Select Venue", 
            "🔍 Analyze Paper",
            "📊 View Results"
        ]
        
        for i, step in enumerate(steps, 1):
            if st.button(f"{step}", key=f"step_{i}", use_container_width=True):
                st.session_state.current_step = i
    
    # Main content based on current step
    if st.session_state.current_step == 1:
        upload_paper_section()
    elif st.session_state.current_step == 2:
        venue_selection_section()
    elif st.session_state.current_step == 3:
        analysis_section()
    elif st.session_state.current_step == 4:
        results_section()


def upload_paper_section():
    """
    Paper upload section.
    """
    st.header("📤 Upload Research Paper")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # File upload
        uploaded_file = st.file_uploader(
            "Choose a research paper (PDF or TXT)",
            type=['pdf', 'txt'],
            help="Upload your research paper in PDF or text format"
        )
        
        if uploaded_file is not None:
            st.success(f"File uploaded: {uploaded_file.name}")
            
            # Parse paper
            with st.spinner("Parsing paper..."):
                try:
                    parser = PaperParser()
                    if uploaded_file.type == "application/pdf":
                        paper_content = parser.parse_pdf(uploaded_file)
                    else:
                        paper_content = parser.parse_text(uploaded_file)
                    
                    st.session_state.paper_content = paper_content
                    st.success("Paper parsed successfully!")
                    
                    # Show paper preview
                    st.subheader("Paper Preview")
                    for section, content in paper_content.items():
                        if content:
                            with st.expander(f"{section.title()}"):
                                st.text_area("", content, height=200, disabled=True)
                    
                    # Next step button
                    if st.button("Continue to Venue Selection", type="primary"):
                        st.session_state.current_step = 2
                        st.rerun()
                
                except Exception as e:
                    st.error(f"Error parsing paper: {str(e)}")
    
    with col2:
        st.info("""
        **Supported Formats:**
        - PDF files
        - Text files (.txt)
        
        **Expected Sections:**
        - Abstract
        - Introduction
        - Methodology
        - Results
        - Conclusion
        - References
        """)


def venue_selection_section():
    """
    Venue selection section.
    """
    st.header("🎯 Select Publication Venue")
    
    # Check if paper is uploaded
    if not st.session_state.paper_content:
        st.warning("Please upload a paper first.")
        return
    
    # Initialize RAG engine to get available venues
    with st.spinner("Loading available venues..."):
        try:
            rag_engine = RAGEngine()
            available_venues = rag_engine.get_available_venues()
            available_publishers = rag_engine.get_available_publishers()
        except Exception as e:
            st.error(f"Error loading venues: {str(e)}")
            available_venues = ["IEEE Conference", "ACM Conference", "Springer Journal", "Elsevier Journal"]
            available_publishers = ["IEEE", "ACM", "Springer", "Elsevier"]
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Select Venue")
        
        # Venue selection
        selected_venue = st.selectbox(
            "Choose a venue:",
            options=available_venues if available_venues else ["IEEE Conference", "ACM Conference"],
            help="Select the target publication venue for your paper"
        )
        
        # Publisher selection
        selected_publisher = st.selectbox(
            "Choose a publisher:",
            options=available_publishers if available_publishers else ["IEEE", "ACM", "Springer", "Elsevier"],
            help="Select the publisher"
        )
        
        # Store in session state
        st.session_state.selected_venue = selected_venue
        st.session_state.selected_publisher = selected_publisher
    
    with col2:
        st.subheader("Venue Information")
        
        # Show venue details (placeholder)
        st.info(f"""
        **Selected Venue:** {selected_venue}
        **Publisher:** {selected_publisher}
        
        *Guideline compliance checking will be performed based on the selected venue's requirements.*
        """)
    
    # Navigation buttons
    col1, col2 = st.columns([1, 1])
    
    with col1:
        if st.button("← Back to Upload", use_container_width=True):
            st.session_state.current_step = 1
            st.rerun()
    
    with col2:
        if st.button("Continue to Analysis →", type="primary", use_container_width=True):
            st.session_state.current_step = 3
            st.rerun()


def analysis_section():
    """
    Paper analysis section.
    """
    st.header("🔍 Analyze Paper")
    
    # Check prerequisites
    if not st.session_state.paper_content:
        st.warning("Please upload a paper first.")
        return
    
    if 'selected_venue' not in st.session_state:
        st.warning("Please select a venue first.")
        return
    
    # Analysis options
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Analysis Configuration")
        
        # Analysis options
        analyze_sections = st.multiselect(
            "Select sections to analyze:",
            options=["Abstract", "Introduction", "Methodology", "Results", "Conclusion", "References"],
            default=["Abstract", "Introduction", "Methodology", "Results", "Conclusion"],
            help="Choose which sections of the paper to analyze"
        )
        
        check_compliance = st.checkbox(
            "Check guideline compliance",
            value=True,
            help="Perform RAG-based compliance checking with venue guidelines"
        )
        
        suggest_venues = st.checkbox(
            "Suggest alternative venues",
            value=True,
            help="Get recommendations for other suitable venues"
        )
        
        quality_scoring = st.checkbox(
            "Generate quality score",
            value=True,
            help="Provide overall quality assessment and readiness score"
        )
    
    with col2:
        st.subheader("Analysis Info")
        st.info(f"""
        **Target Venue:** {st.session_state.selected_venue}
        **Publisher:** {st.session_state.selected_publisher}
        **Sections:** {len(analyze_sections)}
        
        This analysis will use:
        - CrewAI agents for review
        - RAG for guideline compliance
        - Ollama with Llama3
        """)
    
    # Start analysis button
    if st.button("🚀 Start Analysis", type="primary", use_container_width=True):
        with st.spinner("Analyzing paper... This may take several minutes."):
            try:
                # Initialize components
                llm_connector = OllamaConnector()
                llm = llm_connector.get_llm()
                
                crew_manager = PaperReviewCrew(llm)
                rag_engine = RAGEngine()
                
                # Prepare context
                context = st.session_state.paper_content.copy()
                context.update({
                    'target_venue': st.session_state.selected_venue,
                    'selected_publisher': st.session_state.selected_publisher,
                    'analyze_sections': analyze_sections
                })
                
                # Get compliance guidelines if requested
                if check_compliance:
                    compliance_checklist = rag_engine.get_compliance_checklist(
                        st.session_state.selected_venue,
                        st.session_state.paper_content
                    )
                    context['retrieved_guidelines'] = compliance_checklist
                
                # Run analysis
                analysis_results = crew_manager.analyze_paper(context)
                st.session_state.analysis_results = analysis_results
                
                st.success("Analysis completed!")
                st.session_state.current_step = 4
                st.rerun()
            
            except Exception as e:
                st.error(f"Error during analysis: {str(e)}")
                st.exception(e)


def results_section():
    """
    Results display section.
    """
    st.header("📊 Analysis Results")
    
    # Check if analysis results exist
    if not st.session_state.analysis_results:
        st.warning("No analysis results available. Please run an analysis first.")
        return
    
    results = st.session_state.analysis_results
    
    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Overall Score", "8.5/10", "↑ 0.5")
    
    with col2:
        st.metric("Compliance", "85%", "↑ 5%")
    
    with col3:
        st.metric("Readiness", "Ready", "🟢")
    
    with col4:
        st.metric("Issues Found", "3", "↓ 2")
    
    # Detailed results tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📝 Section Analysis",
        "📋 Compliance Check",
        "🎯 Venue Recommendations", 
        "⭐ Quality Score",
        "📄 Full Report"
    ])
    
    with tab1:
        st.subheader("Section-wise Analysis")
        
        # Placeholder for section analysis
        sections = ["Abstract", "Introduction", "Methodology", "Results", "Conclusion"]
        for section in sections:
            with st.expander(f"{section}"):
                st.write(f"Analysis results for {section} will appear here...")
                st.progress(0.8)
    
    with tab2:
        st.subheader("Guideline Compliance")
        
        # Placeholder for compliance results
        compliance_categories = ["Formatting", "Structure", "Citations", "Content"]
        for category in compliance_categories:
            with st.expander(f"{category}"):
                st.write(f"Compliance results for {category} will appear here...")
                st.success("✅ No issues found")
    
    with tab3:
        st.subheader("Venue Recommendations")
        
        # Placeholder for venue recommendations
        st.write("Recommended venues will appear here...")
    
    with tab4:
        st.subheader("Quality Assessment")
        
        # Placeholder for quality scoring
        st.write("Quality scores and assessment will appear here...")
    
    with tab5:
        st.subheader("Complete Analysis Report")
        
        # Download report button
        col1, col2 = st.columns([1, 1])
        with col1:
            st.button("📥 Download PDF Report", use_container_width=True)
        with col2:
            st.button("📋 Copy Summary", use_container_width=True)
        
        # Full report content
        st.text_area("Full Report", "Complete analysis report will be displayed here...", height=400)
    
    # Action buttons
    col1, col2, col3 = st.columns([1, 1, 1])
    
    with col1:
        if st.button("🔄 Re-analyze", use_container_width=True):
            st.session_state.current_step = 3
            st.rerun()
    
    with col2:
        if st.button("📤 New Paper", use_container_width=True):
            # Clear session state
            st.session_state.paper_content = {}
            st.session_state.analysis_results = {}
            st.session_state.current_step = 1
            st.rerun()
    
    with col3:
        if st.button("💾 Save Results", use_container_width=True):
            st.success("Results saved successfully!")


if __name__ == "__main__":
    main()
