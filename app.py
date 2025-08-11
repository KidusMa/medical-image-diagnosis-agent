"""
Streamlit web interface for Medical Imaging Diagnosis Agent.
"""

import streamlit as st
import asyncio
import os
import io
from datetime import datetime
from PIL import Image
import base64
from typing import Optional
import json

# Import our workflow
from workflow import MedicalImagingWorkflow
from agents.base_agent import AgentState

# Page configuration
st.set_page_config(
    page_title="Medical Imaging Diagnosis Agent",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .success-box {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    .error-box {
        background-color: #f8d7da;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #dc3545;
        margin: 1rem 0;
    }
    .report-section {
        background-color: white;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border: 1px solid #e0e0e0;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'workflow' not in st.session_state:
    st.session_state.workflow = None
if 'results' not in st.session_state:
    st.session_state.results = None
if 'processing' not in st.session_state:
    st.session_state.processing = False

def initialize_workflow():
    """Initialize the medical imaging workflow."""
    try:
        # Get API key from environment or user input
        api_key = os.getenv('GOOGLE_API_KEY')
        if not api_key:
            api_key = st.secrets.get('GOOGLE_API_KEY', '')
        
        if not api_key:
            st.error("Google API key not found. Please set GOOGLE_API_KEY environment variable or add it to Streamlit secrets.")
            return None
        
        config = {
            'analysis': {
                'google_api_key': api_key
            },
            'preprocessing': {
                'max_file_size': 10 * 1024 * 1024  # 10MB
            }
        }
        
        return MedicalImagingWorkflow(config)
    except Exception as e:
        st.error(f"Error initializing workflow: {e}")
        return None

def display_header():
    """Display the main header."""
    st.markdown('<h1 class="main-header">🏥 Medical Imaging Diagnosis Agent</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">AI-powered analysis of medical images using Gemini 2.0 Flash</p>', unsafe_allow_html=True)

def display_sidebar():
    """Display the sidebar with information and settings."""
    with st.sidebar:
        st.markdown("## 📋 About")
        st.markdown("""
        This AI-powered system analyzes medical images to provide:
        - **Image preprocessing** and enhancement
        - **AI analysis** using Gemini 2.0 Flash
        - **Expert diagnosis** and insights
        - **Comprehensive reports** with recommendations
        """)
        
        st.markdown("## 🔧 Settings")
        
        # Image type selection
        image_type = st.selectbox(
            "Select Image Type",
            ["auto", "xray", "ct_scan", "mri", "ultrasound", "general"],
            help="Choose the type of medical image for specialized analysis"
        )
        
        # Confidence threshold
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.1,
            help="Minimum confidence level for findings"
        )
        
        st.markdown("## ⚠️ Disclaimer")
        st.markdown("""
        **This tool is for educational and research purposes only.**
        
        It should not be used as a substitute for professional medical diagnosis. Always consult with qualified healthcare professionals for medical decisions.
        """)
        
        return image_type, confidence_threshold

def upload_image():
    """Handle image upload."""
    st.markdown('<h2 class="sub-header">📤 Upload Medical Image</h2>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose a medical image file",
        type=['png', 'jpg', 'jpeg', 'tiff', 'bmp'],
        help="Supported formats: PNG, JPG, JPEG, TIFF, BMP (max 10MB)"
    )
    
    if uploaded_file is not None:
        # Display image info
        file_details = {
            "Filename": uploaded_file.name,
            "File size": f"{uploaded_file.size / 1024:.2f} KB",
            "File type": uploaded_file.type
        }
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.write("**File Details:**")
            for key, value in file_details.items():
                st.write(f"{key}: {value}")
        
        with col2:
            # Display the uploaded image
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Medical Image", use_column_width=True)
        
        return uploaded_file
    
    return None

def process_image(uploaded_file, image_type, confidence_threshold):
    """Process the uploaded image through the workflow."""
    if uploaded_file is None:
        return None
    
    try:
        # Read image data
        image_data = uploaded_file.read()
        
        # Initialize workflow if not already done
        if st.session_state.workflow is None:
            st.session_state.workflow = initialize_workflow()
            if st.session_state.workflow is None:
                return None
        
        # Show processing status
        with st.spinner("Processing medical image..."):
            # Create progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Update progress
            status_text.text("Preprocessing image...")
            progress_bar.progress(25)
            
            # Process image
            result = asyncio.run(st.session_state.workflow.process_image(
                image_data=image_data,
                image_type=image_type if image_type != "auto" else None
            ))
            
            progress_bar.progress(100)
            status_text.text("Analysis complete!")
            
            return result
    
    except Exception as e:
        st.error(f"Error processing image: {e}")
        return None

def display_results(result):
    """Display the analysis results."""
    if result is None or not result.get('success', False):
        if result and result.get('error'):
            st.markdown('<div class="error-box">', unsafe_allow_html=True)
            st.error(f"Analysis failed: {result['error']}")
            st.markdown('</div>', unsafe_allow_html=True)
        return
    
    st.markdown('<h2 class="sub-header">📊 Analysis Results</h2>', unsafe_allow_html=True)
    
    # Display summary
    metadata = result.get('metadata', {})
    if metadata:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Status", "✅ Complete")
        
        with col2:
            confidence = metadata.get('analysis', {}).get('confidence_level', 'medium')
            st.metric("Confidence", confidence.title())
        
        with col3:
            image_type = metadata.get('analysis', {}).get('image_type', 'unknown')
            st.metric("Image Type", image_type.replace('_', ' ').title())
    
    # Create tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs(["📋 Summary", "🔍 Analysis", "🏥 Diagnosis", "📄 Full Report"])
    
    with tab1:
        display_summary(result)
    
    with tab2:
        display_analysis(result)
    
    with tab3:
        display_diagnosis(result)
    
    with tab4:
        display_full_report(result)

def display_summary(result):
    """Display summary of results."""
    diagnosis = result.get('diagnosis', {})
    report = result.get('report', {})
    
    if report and report.get('summary'):
        st.markdown('<div class="info-box">', unsafe_allow_html=True)
        st.markdown(f"**Summary:** {report['summary']}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Key metrics
    if diagnosis:
        urgency_assessment = diagnosis.get('urgency_assessment', {})
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            urgency_level = urgency_assessment.get('urgency_level', 'routine')
            urgency_color = {
                'high': '🔴',
                'medium': '🟡', 
                'routine': '🟢'
            }.get(urgency_level, '⚪')
            st.metric("Urgency", f"{urgency_color} {urgency_level.title()}")
        
        with col2:
            severity_score = urgency_assessment.get('severity_score', 0)
            st.metric("Severity Score", f"{severity_score}/10")
        
        with col3:
            confidence = diagnosis.get('confidence_level', 'medium')
            st.metric("Confidence", confidence.title())

def display_analysis(result):
    """Display detailed analysis results."""
    analysis = result.get('analysis_results', {})
    
    if not analysis:
        st.warning("No analysis results available.")
        return
    
    # Raw analysis
    if analysis.get('raw_analysis'):
        st.markdown("### Detailed Analysis")
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.markdown(analysis['raw_analysis'])
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Structured findings
    if analysis.get('structured_findings'):
        st.markdown("### Structured Findings")
        st.json(analysis['structured_findings'])

def display_diagnosis(result):
    """Display diagnosis results."""
    diagnosis = result.get('diagnosis', {})
    
    if not diagnosis:
        st.warning("No diagnosis results available.")
        return
    
    # Diagnostic summary
    if diagnosis.get('diagnostic_summary'):
        st.markdown("### Diagnostic Summary")
        st.markdown('<div class="success-box">', unsafe_allow_html=True)
        st.markdown(diagnosis['diagnostic_summary'])
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Key findings
    if diagnosis.get('key_findings'):
        st.markdown("### Key Findings")
        findings = diagnosis['key_findings']
        for i, finding in enumerate(findings, 1):
            finding_type = finding.get('type', 'Finding')
            description = finding.get('description', str(finding))
            confidence = finding.get('confidence', 'medium')
            
            st.markdown(f"**{i}. {finding_type.title()}:** {description}")
            st.markdown(f"*Confidence: {confidence.title()}*")
            st.markdown("---")
    
    # Recommendations
    if diagnosis.get('recommendations'):
        st.markdown("### Recommendations")
        recommendations = diagnosis['recommendations']
        for i, rec in enumerate(recommendations, 1):
            st.markdown(f"{i}. {rec}")
    
    # Differential diagnosis
    if diagnosis.get('differential_diagnosis'):
        st.markdown("### Differential Diagnosis")
        differential = diagnosis['differential_diagnosis']
        for i, dx in enumerate(differential, 1):
            st.markdown(f"{i}. {dx}")

def display_full_report(result):
    """Display the complete medical report."""
    report = result.get('report', {})
    
    if not report or not report.get('formatted_report'):
        st.warning("No complete report available.")
        return
    
    # Display formatted report
    st.markdown("### Complete Medical Report")
    st.markdown('<div class="report-section">', unsafe_allow_html=True)
    st.markdown(report['formatted_report'])
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Download button
    if report.get('formatted_report'):
        report_text = report['formatted_report']
        report_bytes = report_text.encode('utf-8')
        
        st.download_button(
            label="📥 Download Report (TXT)",
            data=report_bytes,
            file_name=f"medical_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain"
        )
    
    # Download JSON data
    if report.get('structured_data'):
        json_data = json.dumps(report['structured_data'], indent=2)
        st.download_button(
            label="📥 Download Report (JSON)",
            data=json_data,
            file_name=f"medical_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )

def main():
    """Main application function."""
    # Display header
    display_header()
    
    # Display sidebar
    image_type, confidence_threshold = display_sidebar()
    
    # Main content area
    st.markdown("---")
    
    # Upload section
    uploaded_file = upload_image()
    
    # Process button
    if uploaded_file is not None:
        if st.button("🔬 Analyze Image", type="primary", use_container_width=True):
            st.session_state.processing = True
            result = process_image(uploaded_file, image_type, confidence_threshold)
            st.session_state.results = result
            st.session_state.processing = False
            st.rerun()
    
    # Display results if available
    if st.session_state.results is not None:
        st.markdown("---")
        display_results(st.session_state.results)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p>Medical Imaging Diagnosis Agent | Powered by LangGraph & Gemini 2.0 Flash</p>
        <p>For educational and research purposes only. Not for clinical use.</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
