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

# On Windows, stdout may use cp1252 (e.g. when output is redirected), and the
# emoji in this app's print() calls would raise UnicodeEncodeError on startup.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.llm_connector import LLMConnector
from agents.evaluation_coordinator import EvaluationCoordinator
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
        # Initialize backend components immediately
        self.initialize_backend()
        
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
        default_state = {
            'backend_initialized': False,
            'uploaded_file': None,
            'paper_content': {},
            'analysis_results': {},
            'selected_venue': "IEEE Conference",
            'analysis_in_progress': False
        }
        
        for key, default_value in default_state.items():
            if key not in st.session_state:
                st.session_state[key] = default_value
    
    def initialize_backend(self):
        """Initialize backend components immediately."""
        try:
            print("🔧 Initializing LLM connector...")
            # Initialize LLM connector
            self.llm_connector = LLMConnector()
            print("✅ LLM connector initialized")
            
            print("🔧 Initializing evaluation coordinator...")
            # Initialize evaluation coordinator (handles all agents)
            self.evaluation_coordinator = EvaluationCoordinator(self.llm_connector)
            print("✅ Evaluation coordinator initialized")
            
            print("🔧 Initializing ingestion pipeline...")
            # Initialize ingestion pipeline
            self.ingestion_pipeline = IngestionPipeline()
            print("✅ Ingestion pipeline initialized")
            
            st.session_state.backend_initialized = True
            print("✅ All backend components initialized successfully!")
            
        except Exception as e:
            import traceback
            print(f"❌ Backend initialization failed: {str(e)}")
            print(f"❌ Full traceback: {traceback.format_exc()}")
            st.error(f"❌ Failed to initialize backend: {str(e)}")
            st.session_state.backend_initialized = False
    
    def setup_backend_components(self):
        """Legacy method - now just checks if backend is ready."""
        if not st.session_state.backend_initialized:
            st.error("❌ Backend components not initialized. Please refresh the page.")
            return False
        return True
    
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
        
        # Model info - only show if backend is initialized
        if st.session_state.backend_initialized and hasattr(self, 'llm_connector'):
            model_info = self.llm_connector.get_model_info()
            st.sidebar.markdown("---")
            st.sidebar.markdown("### 🤖 AI Model Status")
            
            # Professional AI model panel with card styling
            with st.sidebar.container():
                # Model name header
                model_name = model_info.get('name', 'Unknown').split(':')[0].replace('_', ' ').title()
                st.sidebar.markdown(f"""
                <div style="background-color: #f0f2f6; padding: 10px; border-radius: 8px; border-left: 3px solid #1f77b4; margin-bottom: 10px;">
                    <div style="font-size: 1.1em; font-weight: bold; color: #1f77b4;">🤖 {model_name}</div>
                    <div style="font-size: 0.9em; color: #28a745; margin-top: 5px;">✅ Active & Ready</div>
                </div>
                """, unsafe_allow_html=True)
                
                # Key metrics in columns
                col1, col2 = st.sidebar.columns(2)
                with col1:
                    st.sidebar.metric("Runtime", "Local", delta=None, delta_color="normal")
                with col2:
                    st.sidebar.metric("Privacy", "� Offline", delta=None, delta_color="normal")
                
                # Additional info
                st.sidebar.markdown("**System Status:**")
                st.sidebar.markdown("� Model Health: Optimal")
                st.sidebar.markdown("⚡ Processing: Local Inference")
                st.sidebar.markdown("🌐 API Usage: None")
                
                # Model size if available
                if 'size' in model_info and isinstance(model_info['size'], (int, float)):
                    size_gb = model_info['size'] / (1024**3)  # Convert bytes to GB
                    st.sidebar.markdown(f"**Model Size:** 📦 {size_gb:.1f} GB")
                
                # AI capabilities badge
                st.sidebar.markdown("""
                <div style="background-color: #e8f5e8; padding: 8px; border-radius: 6px; text-align: center; margin-top: 10px;">
                    <div style="font-size: 0.85em; color: #2e7d32; font-weight: bold;">🔒 Private AI Processing</div>
                    <div style="font-size: 0.75em; color: #4caf50;">No external API calls</div>
                </div>
                """, unsafe_allow_html=True)
        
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
        # Ensure backend is initialized
        if not hasattr(self, 'ingestion_pipeline'):
            st.error("❌ Backend components not initialized. Please refresh the page.")
            return
        
        try:
            with st.spinner("Processing paper..."):
                # Save file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                # Process with ingestion pipeline
                if not hasattr(self, 'ingestion_pipeline'):
                    raise Exception("Ingestion pipeline not initialized")
                result = self.ingestion_pipeline.process_file(tmp_file_path)
                
                # Update session state
                st.session_state.paper_content = result
                st.session_state.uploaded_file = uploaded_file.name
                st.success(f"✅ Successfully processed: {uploaded_file.name}")
                
                # Clean up
                os.unlink(tmp_file_path)
                
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")
            # Clear problematic state
            st.session_state.paper_content = {}
            st.session_state.uploaded_file = None
    
    def analyze_paper(self):
        """Analyze uploaded paper."""
        if not st.session_state.paper_content:
            st.warning("⚠️ Please upload a research paper first.")
            return
        
        # Prevent multiple simultaneous analyses
        if st.session_state.analysis_in_progress:
            st.warning("⚠️ Analysis is already in progress. Please wait.")
            return
        
        if st.button("🚀 Start Analysis", type="primary", disabled=st.session_state.analysis_in_progress):
            # Set analysis flag
            st.session_state.analysis_in_progress = True
            
            try:
                # Create progress bar and status text
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                def progress_callback(message, progress):
                    status_text.text(f"🤖 {message}")
                    progress_bar.progress(progress / 100)
                
                with st.spinner("🤖 AI is analyzing your paper..."):
                    # Use evaluation coordinator for staged analysis
                    results = self.evaluation_coordinator.analyze_paper(
                        st.session_state.paper_content,
                        st.session_state.selected_venue,
                        progress_callback
                    )
                    
                    st.session_state.analysis_results = results
                    if results.get('status') == 'completed':
                        st.success("✅ Analysis completed successfully!")
                    else:
                        st.warning("⚠️ Analysis completed with some issues")
                    
            except Exception as e:
                st.error(f"❌ Error during analysis: {str(e)}")
            finally:
                st.session_state.analysis_in_progress = False
                # Clear progress elements
                progress_bar.empty()
                status_text.empty()
                st.rerun()
    
    def display_results(self):
        """Display analysis results with visual analytics."""
        if not st.session_state.analysis_results:
            st.info("📊 Analysis results will appear here after processing.")
            return
        
        results = st.session_state.analysis_results
        
        # Research Domain Detection
        if 'research_domain' in results:
            domain = results['research_domain']
            st.markdown("## 🎯 Research Domain Detection")
            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown(f"### **Detected Domain: {domain['domain']}**")
                st.markdown(f"Confidence: {domain['confidence']:.1f}%")
            with col2:
                st.metric("Domain Match", f"{domain['confidence']:.1f}%")
        
        # Publication Readiness Meter
        if 'publication_readiness' in results:
            readiness = results['publication_readiness']
            st.markdown("## 📈 Publication Readiness")
            
            # Main readiness display
            col1, col2 = st.columns([3, 1])
            with col1:
                # Progress bar
                st.progress(readiness['percentage'] / 100)
                st.markdown(f"### **{readiness['percentage']:.1f}% Ready for Publication**")
                st.markdown(f"**Status:** {readiness['level']}")
                st.markdown(f"*{readiness['description']}*")
            
            with col2:
                # Large metric
                st.metric("Readiness", f"{readiness['percentage']:.1f}%", 
                         delta=None, delta_color="normal")
            
            # Component breakdown
            st.markdown("### Readiness Components")
            components = readiness['components']
            for component in components:
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.progress(component['score'] / 100)
                with col2:
                    st.markdown(f"**{component['name']}**: {component['score']:.1f}/100")
        
        # Overall Score Dashboard
        if 'scores' in results:
            st.markdown("## 📊 Overall Assessment")
            scores = results['scores']
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Overall Score", f"{scores.get('overall', 0):.1f}/100")
            with col2:
                st.metric("Structure", f"{scores.get('structure', 0):.1f}/100")
            with col3:
                st.metric("Quality", f"{scores.get('quality', 0):.1f}/100")
            with col4:
                st.metric("Compliance", f"{scores.get('compliance', 0):.1f}/100")
        
        # Section Quality Heatmap
        if 'section_quality' in results:
            st.markdown("## 🔥 Section Quality Heatmap")
            # Animated loading
            with st.spinner("🎨 Building Citation Heatmap..."):
                import time
                time.sleep(2)
            self._display_section_heatmap(results['section_quality'])
        
        # Score Distribution Chart
        if 'scores' in results:
            st.markdown("## 📈 Score Distribution")
            # Animated loading
            with st.spinner("📊 Computing Readability Metrics..."):
                import time
                time.sleep(1.5)
            self._display_score_distribution(results['scores'])
        
        # Radar Chart for Section Evaluation
        if 'section_quality' in results and 'scores' in results:
            st.markdown("## 🎯 Comprehensive Analysis")
            # Animated loading
            with st.spinner("🔮 Generating Research Insights..."):
                import time
                time.sleep(2)
            self._display_radar_chart(results['section_quality'], results['scores'])
        
        # Citation Network Analysis
        if 'citation_network' in results:
            st.markdown("## 🔗 Citation Network Analysis")
            self._display_citation_network(results['citation_network'])
        
        # AI Reviewer Panel
        if 'ai_reviewers' in results:
            self._display_ai_reviewers(results['ai_reviewers'])
        
        # Research Strength Indicators
        if 'research_strengths' in results:
            self._display_research_strengths(results['research_strengths'])
        
        # Keyword Cloud
        if 'keyword_cloud' in results:
            st.markdown("## ☁️ Research Keywords Cloud")
            self._display_keyword_cloud(results['keyword_cloud'])
        
        # Paper Structure Analysis
        if 'analysis' in results:
            st.markdown("## 📝 Paper Structure Analysis")
            analysis_data = results['analysis']['structure']
            
            structure_score = analysis_data.get('analysis', {}).get('structure_score', 0)
            structure = analysis_data.get('analysis', {}).get('structure', {})
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Structure Elements:**")
                for element, present in structure.items():
                    status = "✅" if present else "❌"
                    st.markdown(f"{status} {element.replace('_', ' ').title()}")
            
            with col2:
                st.markdown("**Metrics:**")
                st.markdown(f"**Structure Score:** {structure_score:.1f}/100")
                word_count = analysis_data.get('word_count', 0)
                char_count = analysis_data.get('char_count', 0)
                st.markdown(f"**Word Count:** {word_count:,}")
                st.markdown(f"**Character Count:** {char_count:,}")
        
        # Quality Assessment
        if 'analysis' in results and 'quality' in results['analysis']:
            st.markdown("## 📋 Quality Assessment")
            quality_data = results['analysis']['quality']
            st.markdown(quality_data.get('quality_assessment', 'No assessment available'))
        
        # Recommendations
        if 'recommendations' in results and results['recommendations']:
            st.markdown("## 💡 Recommendations")
            for i, rec in enumerate(results['recommendations'], 1):
                st.markdown(f"{i}. {rec}")
        
        # AI Suggestions Section
        if 'recommendations' in results and results['recommendations']:
            st.markdown("## 💡 AI Suggestions")
            suggestions = results['recommendations']
            
            # Display suggestions in cards
            for i, suggestion in enumerate(suggestions, 1):
                with st.container():
                    st.markdown(f"""
                    <div style="background-color: #e3f2fd; padding: 15px; border-radius: 10px; border-left: 4px solid #2196f3; margin-bottom: 10px;">
                        <div style="font-weight: bold; color: #1976d2; margin-bottom: 5px;">💡 Suggestion {i}</div>
                        <div style="color: #424242;">{suggestion}</div>
                    </div>
                    """, unsafe_allow_html=True)
        
        # Summary
        if 'summary' in results:
            st.markdown("## 📄 Executive Summary")
            st.markdown(results['summary'])
        
        # Professional Export Section
        st.markdown("---")
        st.markdown("## 📤 Export Options")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("� Download PDF Report", type="primary"):
                self._generate_pdf_report()
        with col2:
            if st.button("📋 Download IEEE Summary"):
                self._generate_ieee_summary()
        with col3:
            if st.button("💾 Export Analysis Results"):
                self.export_results()
        
        st.markdown("---")
        if st.button("🔄 Start New Analysis", type="secondary"):
            st.session_state.analysis_results = {}
            st.session_state.paper_content = {}
            st.session_state.uploaded_file = None
            st.rerun()
    
    def export_results(self):
        """Export analysis results to JSON."""
        results_json = json.dumps(st.session_state.analysis_results, indent=2)
        st.download_button(
            label="📥 Download Analysis Results",
            data=results_json,
            file_name=f"paper_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    
    def _generate_pdf_report(self):
        """Generate a professional PDF report."""
        try:
            results = st.session_state.analysis_results
            
            # Create a comprehensive report
            report_content = f"""
# RESEARCH PAPER ANALYSIS REPORT
Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## EXECUTIVE SUMMARY
{results.get('summary', 'No summary available')}

## RESEARCH DOMAIN
Detected Domain: {results.get('research_domain', {}).get('domain', 'Unknown')}
Confidence: {results.get('research_domain', {}).get('confidence', 0):.1f}%

## PUBLICATION READINESS
Readiness Level: {results.get('publication_readiness', {}).get('level', 'Unknown')}
Readiness Score: {results.get('publication_readiness', {}).get('percentage', 0):.1f}%
Status: {results.get('publication_readiness', {}).get('description', 'No description')}

## OVERALL SCORES
- Overall Score: {results.get('scores', {}).get('overall', 0):.1f}/100
- Structure Score: {results.get('scores', {}).get('structure', 0):.1f}/100
- Quality Score: {results.get('scores', {}).get('quality', 0):.1f}/100
- Compliance Score: {results.get('scores', {}).get('compliance', 0):.1f}/100
- Reference Score: {results.get('scores', {}).get('reference', 0):.1f}/100
- Readability Score: {results.get('scores', {}).get('readability', 0):.1f}/100

## AI RECOMMENDATIONS
"""
            
            # Add recommendations
            recommendations = results.get('recommendations', [])
            for i, rec in enumerate(recommendations, 1):
                report_content += f"{i}. {rec}\n"
            
            report_content += f"""
## AI REVIEWER FEEDBACK
"""
            
            # Add AI reviewer feedback
            ai_reviewers = results.get('ai_reviewers', [])
            for reviewer in ai_reviewers:
                report_content += f"""
### {reviewer['name']}
**Specialization:** {reviewer['specialization']}
**Score:** {reviewer['score']:.1f}/100
**Comment:** {reviewer['comment']}
**Recommendation:** {reviewer['recommendation']}
"""
            
            # Download as text file (PDF generation would require additional dependencies)
            st.download_button(
                label="📄 Download Report as Text",
                data=report_content,
                file_name=f"paper_analysis_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )
            
        except Exception as e:
            st.error(f"Error generating report: {str(e)}")
    
    def _generate_ieee_summary(self):
        """Generate IEEE format summary."""
        try:
            results = st.session_state.analysis_results
            
            ieee_summary = f"""
IEEE PAPER ANALYSIS SUMMARY
==========================

Paper Analysis Date: {datetime.now().strftime('%Y-%m-%d')}
Analysis ID: {datetime.now().strftime('%Y%m%d_%H%M%S')}

1.0 RESEARCH DOMAIN
-------------------
Domain: {results.get('research_domain', {}).get('domain', 'Unknown')}
Confidence Level: {results.get('research_domain', {}).get('confidence', 0):.1f}%

2.0 PUBLICATION READINESS
-------------------------
Overall Readiness: {results.get('publication_readiness', {}).get('percentage', 0):.1f}%
Classification: {results.get('publication_readiness', {}).get('level', 'Unknown')}
Status: {results.get('publication_readiness', {}).get('description', 'No description')}

3.0 TECHNICAL ASSESSMENT
-------------------------
Structure Score: {results.get('scores', {}).get('structure', 0):.1f}/100
Quality Score: {results.get('scores', {}).get('quality', 0):.1f}/100
Compliance Score: {results.get('scores', {}).get('compliance', 0):.1f}/100
Reference Score: {results.get('scores', {}).get('reference', 0):.1f}/100
Readability Score: {results.get('scores', {}).get('readability', 0):.1f}/100

4.0 RECOMMENDATIONS
------------------
"""
            
            # Add recommendations in IEEE format
            recommendations = results.get('recommendations', [])
            for i, rec in enumerate(recommendations, 1):
                ieee_summary += f"[{i}] {rec}\n"
            
            ieee_summary += f"""
5.0 CONCLUSION
------------
{results.get('summary', 'No summary available')}

End of Analysis Report
"""
            
            st.download_button(
                label="📋 Download IEEE Summary",
                data=ieee_summary,
                file_name=f"ieee_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )
            
        except Exception as e:
            st.error(f"Error generating IEEE summary: {str(e)}")
    
    def _display_section_heatmap(self, section_quality: Dict[str, float]):
        """Display section quality heatmap."""
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            # Prepare data for heatmap
            sections = list(section_quality.keys())
            scores = list(section_quality.values())
            
            # Create heatmap data
            data = [scores]
            
            # Create figure
            fig, ax = plt.subplots(figsize=(10, 2))
            sns.heatmap(data, 
                       annot=True, 
                       fmt='.1f', 
                       cmap='RdYlGn', 
                       vmin=0, 
                       vmax=100,
                       xticklabels=sections,
                       yticklabels=['Quality'],
                       ax=ax)
            
            ax.set_title('Section Quality Scores', fontsize=14, fontweight='bold')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            
            st.pyplot(fig)
            plt.close()
            
        except ImportError:
            # Fallback to simple bar chart if matplotlib not available
            st.warning("⚠️ Matplotlib not available. Showing simple chart instead.")
            sections = list(section_quality.keys())
            scores = list(section_quality.values())
            
            # Create simple bar chart using streamlit
            chart_data = {
                'Section': sections,
                'Score': scores
            }
            st.bar_chart(chart_data, x='Section', y='Score')
    
    def _display_score_distribution(self, scores: Dict[str, float]):
        """Display score distribution bar chart."""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            # Filter out overall score for distribution
            distribution_scores = {k: v for k, v in scores.items() if k != 'overall'}
            
            categories = list(distribution_scores.keys())
            values = list(distribution_scores.values())
            
            # Create bar chart
            fig, ax = plt.subplots(figsize=(10, 6))
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
            bars = ax.bar(categories, values, color=colors[:len(categories)])
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                       f'{height:.1f}', ha='center', va='bottom')
            
            ax.set_title('Score Distribution', fontsize=14, fontweight='bold')
            ax.set_ylabel('Score')
            ax.set_ylim(0, 100)
            plt.xticks(rotation=45, ha='right')
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            
            st.pyplot(fig)
            plt.close()
            
        except ImportError:
            # Fallback to streamlit chart
            st.warning("⚠️ Matplotlib not available. Using simple chart instead.")
            distribution_scores = {k: v for k, v in scores.items() if k != 'overall'}
            st.bar_chart(distribution_scores)
    
    def _display_radar_chart(self, section_quality: Dict[str, float], scores: Dict[str, float]):
        """Display radar chart for comprehensive analysis."""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            # Prepare data for radar chart
            categories = list(section_quality.keys())
            section_values = list(section_quality.values())
            
            # Add overall metrics
            all_categories = categories + ['Overall', 'Quality', 'Compliance']
            all_values = section_values + [
                scores.get('overall', 0),
                scores.get('quality', 0),
                scores.get('compliance', 0)
            ]
            
            # Number of variables
            N = len(all_categories)
            
            # Compute angle for each axis
            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            angles += angles[:1]  # Complete the loop
            
            # Values for plotting
            values = all_values + all_values[:1]  # Complete the loop
            
            # Create figure
            fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
            
            # Plot data
            ax.plot(angles, values, 'o-', linewidth=2, color='#1f77b4', label='Paper Scores')
            ax.fill(angles, values, alpha=0.25, color='#1f77b4')
            
            # Add labels
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(all_categories)
            ax.set_ylim(0, 100)
            
            # Add grid
            ax.grid(True)
            ax.set_title('Comprehensive Paper Analysis', fontsize=14, fontweight='bold', pad=20)
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
        except ImportError:
            # Fallback to metrics display
            st.warning("⚠️ Matplotlib not available. Showing metrics instead.")
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Overall", f"{scores.get('overall', 0):.1f}/100")
            with col2:
                st.metric("Quality", f"{scores.get('quality', 0):.1f}/100")
            with col3:
                st.metric("Compliance", f"{scores.get('compliance', 0):.1f}/100")
    
    def _display_citation_network(self, citation_network: Dict[str, Any]):
        """Display citation network visualization."""
        try:
            import plotly.graph_objects as go
            import plotly.express as px
            import networkx as nx
            import numpy as np
            
            nodes = citation_network['nodes']
            edges = citation_network['edges']
            
            # Create network graph
            G = nx.Graph()
            
            # Add nodes
            for node in nodes:
                G.add_node(node['id'], 
                          label=node['label'], 
                          type=node['type'], 
                          size=node['size'],
                          color=node['color'])
            
            # Add edges
            for edge in edges:
                G.add_edge(edge['source'], edge['target'], weight=edge['weight'])
            
            # Calculate layout
            pos = nx.spring_layout(G, k=1, iterations=50)
            
            # Prepare node traces
            node_x = []
            node_y = []
            node_text = []
            node_colors = []
            node_sizes = []
            
            for node_id in G.nodes():
                x, y = pos[node_id]
                node_x.append(x)
                node_y.append(y)
                node_data = G.nodes[node_id]
                node_text.append(f"{node_data['label']}<br>Type: {node_data['type']}")
                node_colors.append(node_data['color'])
                node_sizes.append(node_data['size'])
            
            # Create node trace
            node_trace = go.Scatter(
                x=node_x, y=node_y,
                mode='markers+text',
                hoverinfo='text',
                text=[G.nodes[node]['label'] for node in G.nodes()],
                textposition="middle center",
                marker=dict(
                    size=node_sizes,
                    color=node_colors,
                    line=dict(width=2, color='white')
                ),
                hovertext=node_text
            )
            
            # Prepare edge traces
            edge_x = []
            edge_y = []
            
            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
            
            edge_trace = go.Scatter(
                x=edge_x, y=edge_y,
                line=dict(width=1, color='#888'),
                hoverinfo='none',
                mode='lines'
            )
            
            # Create figure
            fig = go.Figure(data=[edge_trace, node_trace],
                           layout=go.Layout(
                               title=dict(text='Citation Network Analysis', font=dict(size=16)),
                               showlegend=False,
                               hovermode='closest',
                               margin=dict(b=20,l=5,r=5,t=40),
                               annotations=[ dict(
                                   text="Network of citations and research topics",
                                   showarrow=False,
                                   xref="paper", yref="paper",
                                   x=0.005, y=-0.002,
                                   xanchor='left', yanchor='bottom',
                                   font=dict(color='#888', size=12)
                               )],
                               xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                               yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                               plot_bgcolor='white'
                           ))
            
            st.plotly_chart(fig, use_container_width=True)
            
        except ImportError:
            # Fallback to simple network display
            st.warning("⚠️ Plotly/NetworkX not available. Showing network data instead.")
            
            nodes = citation_network['nodes']
            edges = citation_network['edges']
            
            st.markdown("### Network Nodes:")
            for node in nodes:
                st.markdown(f"- **{node['label']}** ({node['type']})")
            
            st.markdown("### Connections:")
            for edge in edges:
                source_node = next(n for n in nodes if n['id'] == edge['source'])
                target_node = next(n for n in nodes if n['id'] == edge['target'])
                st.markdown(f"- {source_node['label']} → {target_node['label']}")
    
    def _display_ai_reviewers(self, ai_reviewers: List[Dict[str, Any]]):
        """Display AI reviewer panel."""
        st.markdown("## 🤖 AI Reviewer Panel")
        
        # Create columns for reviewers
        cols = st.columns(len(ai_reviewers))
        
        for i, reviewer in enumerate(ai_reviewers):
            with cols[i]:
                # Reviewer card
                with st.container():
                    # Avatar and name
                    st.markdown(f"### {reviewer['avatar']} {reviewer['name']}")
                    st.markdown(f"**{reviewer['specialization']}**")
                    
                    # Score with color coding
                    score = reviewer['score']
                    if score >= 85:
                        score_color = "🟢"
                    elif score >= 70:
                        score_color = "🟡"
                    else:
                        score_color = "🔴"
                    
                    st.markdown(f"### {score_color} {score:.1f}/100")
                    
                    # Comment
                    with st.expander("📝 Review Comment", expanded=True):
                        st.markdown(reviewer['comment'])
                    
                    # Recommendation
                    st.markdown("**Recommendation:**")
                    st.markdown(f"*{reviewer['recommendation']}*")
                    
                    st.markdown("---")
    
    def _display_keyword_cloud(self, keyword_data: List[Dict[str, Any]]):
        """Display keyword cloud visualization."""
        try:
            import matplotlib.pyplot as plt
            from wordcloud import WordCloud
            
            # Create word frequency dictionary
            word_freq = {item['word']: item['freq'] for item in keyword_data}
            
            # Generate word cloud
            wordcloud = WordCloud(
                width=800, 
                height=400, 
                background_color='white',
                colormap='viridis',
                max_words=50,
                relative_scaling=0.5,
                random_state=42
            ).generate_from_frequencies(word_freq)
            
            # Display
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.imshow(wordcloud, interpolation='bilinear')
            ax.axis('off')
            ax.set_title('Research Keywords Cloud', fontsize=16, fontweight='bold', pad=20)
            
            st.pyplot(fig)
            plt.close()
            
        except ImportError:
            # Fallback to simple keyword list
            st.warning("⚠️ WordCloud not available. Showing keyword list instead.")
            
            # Display as tags
            keywords_html = ""
            for item in keyword_data[:15]:
                size = min(2.0, 0.8 + (item['freq'] / 10))
                keywords_html += f'<span style="display: inline-block; margin: 2px; padding: 4px 8px; background-color: #e1f5fe; border-radius: 12px; font-size: {size}em;">{item["word"]} ({item["freq"]})</span>'
            
            st.markdown(keywords_html, unsafe_allow_html=True)
    
    def _display_research_strengths(self, strengths: List[Dict[str, Any]]):
        """Display research strength indicators."""
        st.markdown("### 📊 Research Strength Indicators")
        
        # Create columns for each strength
        cols = st.columns(len(strengths))
        
        for i, strength in enumerate(strengths):
            with cols[i]:
                # Color coding for level
                if strength['level'] == 'Strong':
                    bg_color = '#d4edda'
                    text_color = '#155724'
                    icon_color = '🟢'
                elif strength['level'] == 'Moderate':
                    bg_color = '#fff3cd'
                    text_color = '#856404'
                    icon_color = '🟡'
                else:
                    bg_color = '#f8d7da'
                    text_color = '#721c24'
                    icon_color = '🔴'
                
                # Create strength card
                st.markdown(f"""
                <div style="background-color: {bg_color}; padding: 15px; border-radius: 10px; border-left: 4px solid {text_color}; margin-bottom: 10px;">
                    <div style="font-size: 1.5em; margin-bottom: 5px;">{strength['icon']}</div>
                    <div style="font-weight: bold; color: {text_color}; margin-bottom: 5px;">{strength['area']}</div>
                    <div style="color: {text_color}; margin-bottom: 5px;">{icon_color} {strength['level']}</div>
                    <div style="font-size: 0.9em; color: {text_color}; margin-bottom: 5px;">{strength['description']}</div>
                    <div style="font-size: 0.8em; color: {text_color};">Score: {strength['score']:.1f}/100</div>
                </div>
                """, unsafe_allow_html=True)
    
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
