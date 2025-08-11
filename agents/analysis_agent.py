"""
Analysis agent using Gemini 2.0 Flash for medical image analysis.
"""

import base64
import json
from typing import Dict, Any, Optional
import google.generativeai as genai
from .base_agent import BaseAgent, AgentState


class AnalysisAgent(BaseAgent):
    """Agent responsible for medical image analysis using Gemini 2.0 Flash."""
    
    def __init__(self, config: Optional[dict] = None):
        super().__init__("AnalysisAgent", config)
        self.api_key = self.config.get('google_api_key')
        if not self.api_key:
            raise ValueError("Google API key is required for AnalysisAgent")
        
        # Configure Gemini
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash-exp')
        
        # Medical analysis prompts
        self.analysis_prompts = {
            'xray': self._get_xray_prompt(),
            'ct_scan': self._get_ct_scan_prompt(),
            'mri': self._get_mri_prompt(),
            'ultrasound': self._get_ultrasound_prompt(),
            'general': self._get_general_prompt()
        }
    
    async def process(self, state: AgentState) -> AgentState:
        """Analyze the medical image using Gemini 2.0 Flash."""
        try:
            self.log_processing(state)
            
            if not self.validate_input(state):
                state.error = "Invalid input for analysis"
                return state
            
            # Determine image type for appropriate prompt
            image_type = state.image_type or 'general'
            prompt = self.analysis_prompts.get(image_type, self.analysis_prompts['general'])
            
            # Prepare image for Gemini
            image_data = self._prepare_image_for_gemini(state.image_data)
            
            # Perform analysis
            analysis_result = await self._analyze_image(image_data, prompt)
            
            if analysis_result:
                state.analysis_results = analysis_result
                state.metadata = state.metadata or {}
                state.metadata['analysis'] = {
                    'model': 'gemini-2.0-flash-exp',
                    'image_type': image_type,
                    'status': 'completed'
                }
            
            return state
            
        except Exception as e:
            return self.handle_error(state, e)
    
    def validate_input(self, state: AgentState) -> bool:
        """Validate that we have processed image data."""
        return state.image_data is not None
    
    def _prepare_image_for_gemini(self, image_data: bytes) -> Dict[str, Any]:
        """Prepare image data for Gemini API."""
        # Convert to base64
        image_base64 = base64.b64encode(image_data).decode('utf-8')
        
        return {
            "mime_type": "image/png",
            "data": image_base64
        }
    
    async def _analyze_image(self, image_data: Dict[str, Any], prompt: str) -> Optional[Dict[str, Any]]:
        """Analyze image using Gemini 2.0 Flash."""
        try:
            # Create the image part for Gemini
            image_part = {
                "inline_data": image_data
            }
            
            # Generate response
            response = self.model.generate_content([prompt, image_part])
            
            # Parse the response
            analysis_text = response.text
            
            # Try to extract structured data if available
            try:
                # Look for JSON-like structures in the response
                import re
                json_match = re.search(r'\{.*\}', analysis_text, re.DOTALL)
                if json_match:
                    structured_data = json.loads(json_match.group())
                    return {
                        'raw_analysis': analysis_text,
                        'structured_findings': structured_data
                    }
            except:
                pass
            
            # Return as text analysis
            return {
                'raw_analysis': analysis_text,
                'structured_findings': None
            }
            
        except Exception as e:
            self.logger.error(f"Error analyzing image with Gemini: {e}")
            return None
    
    def _get_xray_prompt(self) -> str:
        """Get specialized prompt for X-ray analysis."""
        return """
        You are an expert radiologist analyzing a chest X-ray image. Please provide a comprehensive analysis including:

        1. **Image Quality Assessment**:
           - Image clarity and positioning
           - Adequacy of exposure
           - Any technical artifacts

        2. **Anatomical Structures**:
           - Heart size and position
           - Lung fields and pulmonary vasculature
           - Mediastinum
           - Diaphragm and costophrenic angles
           - Bony structures

        3. **Pathological Findings**:
           - Any abnormalities or lesions
           - Signs of infection, inflammation, or mass
           - Cardiomegaly, pulmonary edema, or pleural effusion
           - Fractures or bone abnormalities

        4. **Differential Diagnosis**:
           - Most likely diagnoses
           - Alternative possibilities
           - Severity assessment

        5. **Recommendations**:
           - Additional imaging if needed
           - Clinical correlation required
           - Follow-up recommendations

        Please provide your analysis in a structured format with clear sections for each finding. Be thorough but concise, and indicate the confidence level for each observation.
        """
    
    def _get_ct_scan_prompt(self) -> str:
        """Get specialized prompt for CT scan analysis."""
        return """
        You are an expert radiologist analyzing a CT scan image. Please provide a comprehensive analysis including:

        1. **Technical Assessment**:
           - Image quality and resolution
           - Appropriate window settings
           - Motion artifacts or other technical issues

        2. **Anatomical Evaluation**:
           - Identify the body region being scanned
           - Assess all visible organs and structures
           - Note normal anatomical variants

        3. **Pathological Analysis**:
           - Masses, lesions, or abnormalities
           - Signs of infection or inflammation
           - Vascular abnormalities
           - Trauma-related findings
           - Neoplastic processes

        4. **Quantitative Measurements**:
           - Size of any lesions or masses
           - Hounsfield unit measurements if relevant
           - Anatomical measurements

        5. **Differential Diagnosis**:
           - Primary diagnostic considerations
           - Alternative explanations
           - Malignancy assessment if applicable

        6. **Clinical Implications**:
           - Urgency of findings
           - Need for additional imaging
           - Biopsy or intervention recommendations

        Provide a structured report with clear sections and indicate confidence levels for your observations.
        """
    
    def _get_mri_prompt(self) -> str:
        """Get specialized prompt for MRI analysis."""
        return """
        You are an expert radiologist analyzing an MRI image. Please provide a comprehensive analysis including:

        1. **Technical Parameters**:
           - Sequence type (T1, T2, FLAIR, etc.)
           - Image quality and artifacts
           - Appropriate contrast administration

        2. **Anatomical Assessment**:
           - Identify the body region and specific structures
           - Normal anatomical relationships
           - Symmetry evaluation

        3. **Signal Characteristics**:
           - T1 and T2 signal intensities
           - Contrast enhancement patterns
           - Diffusion characteristics if applicable

        4. **Pathological Evaluation**:
           - Masses, lesions, or signal abnormalities
           - Edema, inflammation, or infection
           - Vascular abnormalities
           - Degenerative changes
           - Trauma-related findings

        5. **Differential Diagnosis**:
           - Most likely diagnoses based on signal characteristics
           - Alternative possibilities
           - Benign vs. malignant considerations

        6. **Clinical Recommendations**:
           - Additional sequences needed
           - Follow-up imaging recommendations
           - Biopsy or intervention guidance

        Provide a detailed, structured analysis with clear confidence levels for each finding.
        """
    
    def _get_ultrasound_prompt(self) -> str:
        """Get specialized prompt for ultrasound analysis."""
        return """
        You are an expert sonographer analyzing an ultrasound image. Please provide a comprehensive analysis including:

        1. **Technical Quality**:
           - Image resolution and clarity
           - Appropriate gain settings
           - Acoustic shadowing or enhancement

        2. **Anatomical Identification**:
           - Identify the scanned organ or region
           - Normal anatomical structures
           - Measurements of normal structures

        3. **Pathological Findings**:
           - Masses, cysts, or solid lesions
           - Fluid collections or effusions
           - Organ enlargement or atrophy
           - Vascular abnormalities
           - Stones or calcifications

        4. **Doppler Analysis** (if applicable):
           - Blood flow patterns
           - Vascular resistance
           - Stenosis or occlusion

        5. **Quantitative Assessment**:
           - Measurements of any abnormalities
           - Comparison with normal ranges
           - Volume calculations if relevant

        6. **Clinical Correlation**:
           - Differential diagnosis
           - Severity assessment
           - Follow-up recommendations

        Provide a structured report with clear measurements and confidence levels for your observations.
        """
    
    def _get_general_prompt(self) -> str:
        """Get general prompt for medical image analysis."""
        return """
        You are an expert medical imaging specialist analyzing a medical image. Please provide a comprehensive analysis including:

        1. **Image Assessment**:
           - Image type and modality
           - Quality and technical adequacy
           - Anatomical region depicted

        2. **Normal Anatomy**:
           - Identify visible structures
           - Note normal anatomical relationships
           - Assess symmetry and positioning

        3. **Abnormal Findings**:
           - Any lesions, masses, or abnormalities
           - Signs of disease or injury
           - Anatomical distortions

        4. **Clinical Interpretation**:
           - Differential diagnosis
           - Severity assessment
           - Clinical significance

        5. **Recommendations**:
           - Additional imaging if needed
           - Clinical correlation required
           - Follow-up recommendations

        Provide a clear, structured analysis with appropriate medical terminology and indicate your confidence level for each observation.
        """
