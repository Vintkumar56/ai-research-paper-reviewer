"""
Reusable UI components for the research paper review system.
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from typing import Dict, List, Any
import pandas as pd


def render_score_gauge(score: float, title: str = "Score") -> go.Figure:
    """
    Render a gauge chart for scores.
    
    Args:
        score: Score value (0-100)
        title: Title for the gauge
        
    Returns:
        Plotly figure object
    """
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': title},
        delta = {'reference': 80},
        gauge = {
            'axis': {'range': [None, 100]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 50], 'color': "lightgray"},
                {'range': [50, 80], 'color': "gray"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 90
            }
        }
    ))
    
    fig.update_layout(height=300)
    return fig


def render_compliance_chart(compliance_data: Dict[str, float]) -> go.Figure:
    """
    Render a bar chart for compliance scores.
    
    Args:
        compliance_data: Dictionary of category -> score
        
    Returns:
        Plotly figure object
    """
    categories = list(compliance_data.keys())
    scores = list(compliance_data.values())
    
    fig = go.Figure(data=[
        go.Bar(name='Compliance Score', x=categories, y=scores)
    ])
    
    fig.update_layout(
        title="Guideline Compliance by Category",
        xaxis_title="Category",
        yaxis_title="Score (%)",
        height=400
    )
    
    return fig


def render_venue_comparison(venue_data: List[Dict[str, Any]]) -> go.Figure:
    """
    Render a comparison chart for venue recommendations.
    
    Args:
        venue_data: List of venue recommendation dictionaries
        
    Returns:
        Plotly figure object
    """
    venues = [v['name'] for v in venue_data]
    scores = [v['score'] for v in venue_data]
    acceptance_rates = [v.get('acceptance_rate', 0) for v in venue_data]
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='Suitability Score',
        x=venues,
        y=scores,
        yaxis='y',
        offsetgroup=1
    ))
    
    fig.add_trace(go.Scatter(
        name='Acceptance Rate (%)',
        x=venues,
        y=acceptance_rates,
        yaxis='y2',
        mode='markers+lines',
        marker_size=10
    ))
    
    fig.update_layout(
        title="Venue Recommendations Comparison",
        xaxis_title="Venue",
        yaxis=dict(
            title="Suitability Score",
            range=[0, 10]
        ),
        yaxis2=dict(
            title="Acceptance Rate (%)",
            overlaying='y',
            side='right',
            range=[0, 100]
        ),
        height=400
    )
    
    return fig


def render_section_analysis(section_data: Dict[str, Dict[str, Any]]) -> None:
    """
    Render section-wise analysis results.
    
    Args:
        section_data: Dictionary of section -> analysis results
    """
    for section_name, analysis in section_data.items():
        with st.expander(f"📝 {section_name.title()}"):
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.subheader(f"Analysis: {section_name.title()}")
                st.write(analysis.get('feedback', 'Analysis feedback will appear here...'))
                
                # Issues and suggestions
                issues = analysis.get('issues', [])
                if issues:
                    st.write("**Issues Found:**")
                    for issue in issues:
                        st.error(f"• {issue}")
                
                suggestions = analysis.get('suggestions', [])
                if suggestions:
                    st.write("**Suggestions:**")
                    for suggestion in suggestions:
                        st.success(f"• {suggestion}")
            
            with col2:
                score = analysis.get('score', 0)
                st.plotly_chart(render_score_gauge(score, f"{section_name.title()} Score"), use_container_width=True)


def render_compliance_checklist(compliance_data: Dict[str, List[Dict[str, Any]]]) -> None:
    """
    Render compliance checklist with interactive checkboxes.
    
    Args:
        compliance_data: Dictionary of category -> list of compliance items
    """
    for category, items in compliance_data.items():
        st.subheader(f"📋 {category.title()}")
        
        for item in items:
            col1, col2, col3 = st.columns([1, 3, 1])
            
            with col1:
                # Checkbox for completion status
                completed = st.checkbox("", key=f"check_{item.get('id', '')}")
            
            with col2:
                # Item title and description
                st.write(f"**{item.get('title', '')}**")
                st.write(item.get('description', ''))
                
                # Importance indicator
                importance = item.get('importance', 'medium')
                if importance == 'high':
                    st.markdown("🔴 High Priority")
                elif importance == 'medium':
                    st.markdown("🟡 Medium Priority")
                else:
                    st.markdown("🟢 Low Priority")
            
            with col3:
                # Status indicator
                if completed:
                    st.success("✅ Done")
                else:
                    st.warning("⏳ Pending")


def render_quality_metrics(quality_data: Dict[str, Any]) -> None:
    """
    Render quality assessment metrics.
    
    Args:
        quality_data: Dictionary containing quality scores and metrics
    """
    # Overall score
    overall_score = quality_data.get('overall_score', 0)
    st.plotly_chart(render_score_gauge(overall_score, "Overall Quality"), use_container_width=True)
    
    # Category scores
    category_scores = quality_data.get('category_scores', {})
    if category_scores:
        st.subheader("Category Breakdown")
        col1, col2 = st.columns(2)
        
        with col1:
            for category, score in category_scores.items():
                st.metric(category.title(), f"{score}/10")
        
        with col2:
            st.plotly_chart(render_compliance_chart(category_scores), use_container_width=True)
    
    # Strengths and weaknesses
    strengths = quality_data.get('strengths', [])
    weaknesses = quality_data.get('weaknesses', [])
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("💪 Strengths")
        for strength in strengths:
            st.success(f"• {strength}")
    
    with col2:
        st.subheader("⚠️ Areas for Improvement")
        for weakness in weaknesses:
            st.warning(f"• {weakness}")


def render_progress_tracker(current_step: int, total_steps: int = 4) -> None:
    """
    Render a progress tracker for the analysis workflow.
    
    Args:
        current_step: Current step number
        total_steps: Total number of steps
    """
    steps = [
        "Upload Paper",
        "Select Venue", 
        "Analyze",
        "Results"
    ]
    
    progress_data = []
    for i, step in enumerate(steps):
        status = "completed" if i < current_step - 1 else "current" if i == current_step - 1 else "pending"
        progress_data.append({"Step": i + 1, "Name": step, "Status": status})
    
    df = pd.DataFrame(progress_data)
    
    # Create progress visualization
    fig = go.Figure()
    
    colors = ["green" if status == "completed" else "blue" if status == "current" else "lightgray" 
              for status in df["Status"]]
    
    fig.add_trace(go.Scatter(
        x=df["Step"],
        y=[1] * len(df),
        mode='markers+text',
        marker=dict(size=20, color=colors),
        text=df["Name"],
        textposition="top center",
        showlegend=False
    ))
    
    # Add connecting line
    fig.add_trace(go.Scatter(
        x=df["Step"],
        y=[1] * len(df),
        mode='lines',
        line=dict(color="lightgray", width=2),
        showlegend=False
    ))
    
    fig.update_layout(
        title="Analysis Progress",
        xaxis=dict(range=[0.5, total_steps + 0.5], showticklabels=True),
        yaxis=dict(visible=False, range=[0.5, 1.5]),
        height=150
    )
    
    st.plotly_chart(fig, use_container_width=True)


def render_file_upload_area(accepted_types: List[str], help_text: str = "") -> Any:
    """
    Render a styled file upload area.
    
    Args:
        accepted_types: List of accepted file types
        help_text: Help text to display
        
    Returns:
        Uploaded file object
    """
    st.markdown("""
    <style>
    .upload-area {
        border: 2px dashed #ccc;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        background-color: #f9f9f9;
    }
    </style>
    """, unsafe_allow_html=True)
    
    return st.file_uploader(
        "Drop your file here or click to browse",
        type=accepted_types,
        help=help_text
    )


def render_status_badge(status: str, message: str = "") -> None:
    """
    Render a status badge.
    
    Args:
        status: Status type (success, warning, error, info)
        message: Message to display
    """
    if status == "success":
        st.success(f"✅ {message}")
    elif status == "warning":
        st.warning(f"⚠️ {message}")
    elif status == "error":
        st.error(f"❌ {message}")
    else:
        st.info(f"ℹ️ {message}")


def render_expandable_paper_preview(paper_content: Dict[str, str]) -> None:
    """
    Render an expandable preview of paper sections.
    
    Args:
        paper_content: Dictionary of section -> content
    """
    st.subheader("📄 Paper Preview")
    
    for section_name, content in paper_content.items():
        if content:
            with st.expander(f"{section_name.title()}"):
                # Show word count and preview length
                word_count = len(content.split())
                st.caption(f"Word count: {word_count}")
                
                # Show content preview
                preview_length = min(500, len(content))
                st.text_area(
                    "",
                    content[:preview_length] + "..." if len(content) > preview_length else content,
                    height=200,
                    disabled=True,
                    label_visibility="collapsed"
                )
