"""
Report generation agent for creating comprehensive medical imaging reports.
"""

import json
from datetime import datetime
from typing import Dict, Any, Optional, List
from .base_agent import BaseAgent, AgentState


class ReportAgent(BaseAgent):
    """Agent responsible for generating comprehensive medical imaging reports."""
    
    def __init__(self, config: Optional[dict] = None):
        super().__init__("ReportAgent", config)
        self.report_templates = {
            'xray': self._get_xray_template(),
            'ct_scan': self._get_ct_template(),
            'mri': self._get_mri_template(),
            'ultrasound': self._get_ultrasound_template(),
            'general': self._get_general_template()
        }
    
    async def process(self, state: AgentState) -> AgentState:
        """Generate comprehensive medical imaging report."""
        try:
            self.log_processing(state)
            
            if not self.validate_input(state):
                state.error = "Invalid input for report generation"
                return state
            
            # Generate report
            report_result = await self._generate_report(state)
            
            if report_result:
                state.report = report_result
                state.metadata = state.metadata or {}
                state.metadata['report'] = {
                    'status': 'completed',
                    'generated_at': datetime.now().isoformat(),
                    'report_format': 'comprehensive'
                }
            
            return state
            
        except Exception as e:
            return self.handle_error(state, e)
    
    def validate_input(self, state: AgentState) -> bool:
        """Validate that we have analysis and diagnosis results."""
        return (state.analysis_results is not None and 
                state.diagnosis is not None)
    
    async def _generate_report(self, state: AgentState) -> Optional[Dict[str, Any]]:
        """Generate comprehensive medical imaging report."""
        try:
            image_type = state.image_type or 'general'
            template = self.report_templates.get(image_type, self.report_templates['general'])
            
            # Extract data for report
            report_data = self._extract_report_data(state)
            
            # Generate formatted report
            formatted_report = self._format_report(template, report_data)
            
            # Generate structured report data
            structured_report = self._create_structured_report(report_data)
            
            return {
                'formatted_report': formatted_report,
                'structured_data': structured_report,
                'summary': self._generate_summary(report_data),
                'metadata': {
                    'image_type': image_type,
                    'generated_at': datetime.now().isoformat(),
                    'confidence_level': report_data.get('confidence_level', 'medium'),
                    'urgency_level': report_data.get('urgency_level', 'routine')
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error generating report: {e}")
            return None
    
    def _extract_report_data(self, state: AgentState) -> Dict[str, Any]:
        """Extract and organize data for report generation."""
        analysis = state.analysis_results
        diagnosis = state.diagnosis
        
        return {
            'image_type': state.image_type or 'general',
            'analysis_text': analysis.get('raw_analysis', ''),
            'structured_findings': analysis.get('structured_findings', {}),
            'diagnostic_summary': diagnosis.get('diagnostic_summary', ''),
            'key_findings': diagnosis.get('key_findings', []),
            'urgency_assessment': diagnosis.get('urgency_assessment', {}),
            'recommendations': diagnosis.get('recommendations', []),
            'confidence_level': diagnosis.get('confidence_level', 'medium'),
            'differential_diagnosis': diagnosis.get('differential_diagnosis', []),
            'clinical_impression': diagnosis.get('clinical_impression', ''),
            'urgency_level': diagnosis.get('urgency_assessment', {}).get('urgency_level', 'routine'),
            'severity_score': diagnosis.get('urgency_assessment', {}).get('severity_score', 0)
        }
    
    def _format_report(self, template: str, data: Dict[str, Any]) -> str:
        """Format the report using the template and data."""
        try:
            # Replace placeholders in template
            formatted_report = template
            
            # Replace basic fields
            replacements = {
                '{image_type}': data.get('image_type', 'Medical Image').title(),
                '{diagnostic_summary}': data.get('diagnostic_summary', ''),
                '{clinical_impression}': data.get('clinical_impression', ''),
                '{confidence_level}': data.get('confidence_level', 'medium').title(),
                '{urgency_level}': data.get('urgency_level', 'routine').title(),
                '{severity_score}': str(data.get('severity_score', 0)),
                '{generated_date}': datetime.now().strftime('%B %d, %Y'),
                '{generated_time}': datetime.now().strftime('%I:%M %p')
            }
            
            for placeholder, value in replacements.items():
                formatted_report = formatted_report.replace(placeholder, value)
            
            # Add findings section
            findings_text = self._format_findings(data.get('key_findings', []))
            formatted_report = formatted_report.replace('{findings}', findings_text)
            
            # Add recommendations section
            recommendations_text = self._format_recommendations(data.get('recommendations', []))
            formatted_report = formatted_report.replace('{recommendations}', recommendations_text)
            
            # Add differential diagnosis
            differential_text = self._format_differential_diagnosis(data.get('differential_diagnosis', []))
            formatted_report = formatted_report.replace('{differential_diagnosis}', differential_text)
            
            # Add detailed analysis
            analysis_text = data.get('analysis_text', '')
            if analysis_text:
                formatted_report = formatted_report.replace('{detailed_analysis}', analysis_text)
            else:
                formatted_report = formatted_report.replace('{detailed_analysis}', 'Detailed analysis not available.')
            
            return formatted_report
            
        except Exception as e:
            self.logger.error(f"Error formatting report: {e}")
            return f"Error generating report: {str(e)}"
    
    def _format_findings(self, findings: List[Dict[str, Any]]) -> str:
        """Format findings for the report."""
        if not findings:
            return "No significant findings detected."
        
        formatted_findings = []
        for i, finding in enumerate(findings, 1):
            finding_type = finding.get('type', 'Finding')
            description = finding.get('description', str(finding))
            confidence = finding.get('confidence', 'medium')
            
            formatted_findings.append(
                f"{i}. **{finding_type.title()}**: {description} "
                f"(Confidence: {confidence.title()})"
            )
        
        return '\n'.join(formatted_findings)
    
    def _format_recommendations(self, recommendations: List[str]) -> str:
        """Format recommendations for the report."""
        if not recommendations:
            return "No specific recommendations at this time."
        
        formatted_recommendations = []
        for i, recommendation in enumerate(recommendations, 1):
            formatted_recommendations.append(f"{i}. {recommendation}")
        
        return '\n'.join(formatted_recommendations)
    
    def _format_differential_diagnosis(self, differential: List[str]) -> str:
        """Format differential diagnosis for the report."""
        if not differential:
            return "No differential diagnosis provided."
        
        formatted_differential = []
        for i, diagnosis in enumerate(differential, 1):
            formatted_differential.append(f"{i}. {diagnosis}")
        
        return '\n'.join(formatted_differential)
    
    def _create_structured_report(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Create structured report data."""
        return {
            'report_type': 'medical_imaging',
            'image_type': data.get('image_type'),
            'timestamp': datetime.now().isoformat(),
            'findings': data.get('key_findings', []),
            'diagnosis': {
                'summary': data.get('diagnostic_summary'),
                'impression': data.get('clinical_impression'),
                'confidence': data.get('confidence_level'),
                'urgency': data.get('urgency_level'),
                'severity_score': data.get('severity_score')
            },
            'recommendations': data.get('recommendations', []),
            'differential_diagnosis': data.get('differential_diagnosis', []),
            'metadata': {
                'analysis_model': 'gemini-2.0-flash-exp',
                'report_generator': 'medical_imaging_agent'
            }
        }
    
    def _generate_summary(self, data: Dict[str, Any]) -> str:
        """Generate a concise summary of the report."""
        image_type = data.get('image_type', 'Medical Image')
        urgency_level = data.get('urgency_level', 'routine')
        confidence_level = data.get('confidence_level', 'medium')
        
        summary_parts = [
            f"{image_type.title()} analysis completed with {confidence_level} confidence.",
            f"Urgency level: {urgency_level.title()}."
        ]
        
        if data.get('key_findings'):
            summary_parts.append(f"Found {len(data['key_findings'])} significant finding(s).")
        
        return ' '.join(summary_parts)
    
    def _get_xray_template(self) -> str:
        """Get X-ray report template."""
        return """
# CHEST X-RAY REPORT

**Study Type**: {image_type}  
**Date**: {generated_date}  
**Time**: {generated_time}  
**Confidence Level**: {confidence_level}  
**Urgency Level**: {urgency_level}  

## CLINICAL IMPRESSION
{clinical_impression}

## DIAGNOSTIC SUMMARY
{diagnostic_summary}

## DETAILED ANALYSIS
{detailed_analysis}

## KEY FINDINGS
{findings}

## DIFFERENTIAL DIAGNOSIS
{differential_diagnosis}

## RECOMMENDATIONS
{recommendations}

## TECHNICAL NOTES
- Image quality assessment completed
- Anatomical structures evaluated
- Pathological findings documented
- Severity score: {severity_score}/10

---
*This report was generated by an AI-powered medical imaging analysis system. Clinical correlation with patient history and physical examination is essential for final diagnosis and treatment decisions.*
        """
    
    def _get_ct_template(self) -> str:
        """Get CT scan report template."""
        return """
# CT SCAN REPORT

**Study Type**: {image_type}  
**Date**: {generated_date}  
**Time**: {generated_time}  
**Confidence Level**: {confidence_level}  
**Urgency Level**: {urgency_level}  

## CLINICAL IMPRESSION
{clinical_impression}

## DIAGNOSTIC SUMMARY
{diagnostic_summary}

## DETAILED ANALYSIS
{detailed_analysis}

## KEY FINDINGS
{findings}

## DIFFERENTIAL DIAGNOSIS
{differential_diagnosis}

## RECOMMENDATIONS
{recommendations}

## TECHNICAL NOTES
- Hounsfield unit measurements recorded where applicable
- Multi-planar reconstruction analysis performed
- Contrast enhancement patterns evaluated
- Severity score: {severity_score}/10

---
*This report was generated by an AI-powered medical imaging analysis system. Clinical correlation with patient history and physical examination is essential for final diagnosis and treatment decisions.*
        """
    
    def _get_mri_template(self) -> str:
        """Get MRI report template."""
        return """
# MRI REPORT

**Study Type**: {image_type}  
**Date**: {generated_date}  
**Time**: {generated_time}  
**Confidence Level**: {confidence_level}  
**Urgency Level**: {urgency_level}  

## CLINICAL IMPRESSION
{clinical_impression}

## DIAGNOSTIC SUMMARY
{diagnostic_summary}

## DETAILED ANALYSIS
{detailed_analysis}

## KEY FINDINGS
{findings}

## DIFFERENTIAL DIAGNOSIS
{differential_diagnosis}

## RECOMMENDATIONS
{recommendations}

## TECHNICAL NOTES
- Signal intensity characteristics documented
- Contrast enhancement patterns analyzed
- Diffusion characteristics evaluated where applicable
- Severity score: {severity_score}/10

---
*This report was generated by an AI-powered medical imaging analysis system. Clinical correlation with patient history and physical examination is essential for final diagnosis and treatment decisions.*
        """
    
    def _get_ultrasound_template(self) -> str:
        """Get ultrasound report template."""
        return """
# ULTRASOUND REPORT

**Study Type**: {image_type}  
**Date**: {generated_date}  
**Time**: {generated_time}  
**Confidence Level**: {confidence_level}  
**Urgency Level**: {urgency_level}  

## CLINICAL IMPRESSION
{clinical_impression}

## DIAGNOSTIC SUMMARY
{diagnostic_summary}

## DETAILED ANALYSIS
{detailed_analysis}

## KEY FINDINGS
{findings}

## DIFFERENTIAL DIAGNOSIS
{differential_diagnosis}

## RECOMMENDATIONS
{recommendations}

## TECHNICAL NOTES
- Acoustic characteristics documented
- Doppler flow patterns analyzed where applicable
- Measurements recorded and compared to normal ranges
- Severity score: {severity_score}/10

---
*This report was generated by an AI-powered medical imaging analysis system. Clinical correlation with patient history and physical examination is essential for final diagnosis and treatment decisions.*
        """
    
    def _get_general_template(self) -> str:
        """Get general medical imaging report template."""
        return """
# MEDICAL IMAGING REPORT

**Study Type**: {image_type}  
**Date**: {generated_date}  
**Time**: {generated_time}  
**Confidence Level**: {confidence_level}  
**Urgency Level**: {urgency_level}  

## CLINICAL IMPRESSION
{clinical_impression}

## DIAGNOSTIC SUMMARY
{diagnostic_summary}

## DETAILED ANALYSIS
{detailed_analysis}

## KEY FINDINGS
{findings}

## DIFFERENTIAL DIAGNOSIS
{differential_diagnosis}

## RECOMMENDATIONS
{recommendations}

## TECHNICAL NOTES
- Image quality and technical adequacy assessed
- Anatomical structures evaluated
- Pathological findings documented
- Severity score: {severity_score}/10

---
*This report was generated by an AI-powered medical imaging analysis system. Clinical correlation with patient history and physical examination is essential for final diagnosis and treatment decisions.*
        """
