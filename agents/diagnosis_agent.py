"""
Diagnosis agent that provides expert diagnostic insights and recommendations.
"""

import json
from typing import Dict, Any, Optional, List
from .base_agent import BaseAgent, AgentState


class DiagnosisAgent(BaseAgent):
    """Agent responsible for providing expert diagnostic insights and recommendations."""
    
    def __init__(self, config: Optional[dict] = None):
        super().__init__("DiagnosisAgent", config)
        self.confidence_thresholds = {
            'high': 0.8,
            'medium': 0.6,
            'low': 0.4
        }
    
    async def process(self, state: AgentState) -> AgentState:
        """Generate diagnostic insights and recommendations."""
        try:
            self.log_processing(state)
            
            if not self.validate_input(state):
                state.error = "Invalid input for diagnosis"
                return state
            
            # Generate diagnosis
            diagnosis_result = await self._generate_diagnosis(state)
            
            if diagnosis_result:
                state.diagnosis = diagnosis_result
                state.metadata = state.metadata or {}
                state.metadata['diagnosis'] = {
                    'status': 'completed',
                    'confidence_level': diagnosis_result.get('confidence_level', 'medium')
                }
            
            return state
            
        except Exception as e:
            return self.handle_error(state, e)
    
    def validate_input(self, state: AgentState) -> bool:
        """Validate that we have analysis results to work with."""
        return state.analysis_results is not None
    
    async def _generate_diagnosis(self, state: AgentState) -> Optional[Dict[str, Any]]:
        """Generate comprehensive diagnosis from analysis results."""
        try:
            analysis = state.analysis_results
            image_type = state.image_type or 'general'
            
            # Extract key findings
            findings = self._extract_findings(analysis)
            
            # Generate diagnostic summary
            diagnostic_summary = self._create_diagnostic_summary(findings, image_type)
            
            # Assess urgency and severity
            urgency_assessment = self._assess_urgency(findings)
            
            # Generate recommendations
            recommendations = self._generate_recommendations(findings, image_type)
            
            # Calculate confidence level
            confidence_level = self._calculate_confidence(findings)
            
            return {
                'diagnostic_summary': diagnostic_summary,
                'key_findings': findings,
                'urgency_assessment': urgency_assessment,
                'recommendations': recommendations,
                'confidence_level': confidence_level,
                'differential_diagnosis': self._generate_differential_diagnosis(findings, image_type),
                'clinical_impression': self._generate_clinical_impression(findings, image_type)
            }
            
        except Exception as e:
            self.logger.error(f"Error generating diagnosis: {e}")
            return None
    
    def _extract_findings(self, analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract key findings from the analysis results."""
        findings = []
        
        # Extract from structured findings if available
        if analysis.get('structured_findings'):
            structured = analysis['structured_findings']
            if isinstance(structured, dict):
                for key, value in structured.items():
                    if key.lower() in ['findings', 'abnormalities', 'lesions', 'pathology']:
                        if isinstance(value, list):
                            findings.extend(value)
                        elif isinstance(value, dict):
                            findings.append(value)
                        else:
                            findings.append({'type': key, 'description': str(value)})
        
        # Extract from raw analysis text
        raw_analysis = analysis.get('raw_analysis', '')
        if raw_analysis:
            # Look for key medical terms and findings
            medical_terms = self._extract_medical_terms(raw_analysis)
            findings.extend(medical_terms)
        
        return findings
    
    def _extract_medical_terms(self, text: str) -> List[Dict[str, Any]]:
        """Extract medical terms and findings from text analysis."""
        findings = []
        
        # Common medical finding patterns
        finding_patterns = [
            'mass', 'lesion', 'nodule', 'tumor', 'cancer', 'metastasis',
            'pneumonia', 'edema', 'effusion', 'fracture', 'dislocation',
            'stenosis', 'occlusion', 'aneurysm', 'hemorrhage', 'infarction',
            'inflammation', 'infection', 'abscess', 'cyst', 'calcification'
        ]
        
        text_lower = text.lower()
        for pattern in finding_patterns:
            if pattern in text_lower:
                # Find the context around this term
                start = max(0, text_lower.find(pattern) - 50)
                end = min(len(text), text_lower.find(pattern) + len(pattern) + 50)
                context = text[start:end].strip()
                
                findings.append({
                    'type': 'medical_finding',
                    'term': pattern,
                    'context': context,
                    'confidence': 'medium'
                })
        
        return findings
    
    def _create_diagnostic_summary(self, findings: List[Dict[str, Any]], image_type: str) -> str:
        """Create a concise diagnostic summary."""
        if not findings:
            return f"No significant abnormalities detected in the {image_type} image. Normal study."
        
        # Group findings by type
        finding_types = {}
        for finding in findings:
            finding_type = finding.get('type', 'unknown')
            if finding_type not in finding_types:
                finding_types[finding_type] = []
            finding_types[finding_type].append(finding)
        
        # Create summary
        summary_parts = []
        for finding_type, type_findings in finding_types.items():
            if finding_type == 'medical_finding':
                terms = [f.get('term', '') for f in type_findings]
                summary_parts.append(f"Evidence of {', '.join(set(terms))}")
            else:
                summary_parts.append(f"{len(type_findings)} {finding_type} finding(s)")
        
        return f"Analysis of {image_type} reveals: {'; '.join(summary_parts)}."
    
    def _assess_urgency(self, findings: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Assess the urgency and severity of findings."""
        urgency_level = 'routine'
        severity_score = 0
        
        # High urgency conditions
        high_urgency_terms = [
            'hemorrhage', 'infarction', 'rupture', 'tension', 'obstruction',
            'perforation', 'severe', 'critical', 'emergency'
        ]
        
        # Medium urgency conditions
        medium_urgency_terms = [
            'mass', 'nodule', 'lesion', 'pneumonia', 'edema', 'effusion',
            'fracture', 'dislocation', 'moderate'
        ]
        
        for finding in findings:
            finding_text = str(finding).lower()
            
            # Check for high urgency terms
            if any(term in finding_text for term in high_urgency_terms):
                urgency_level = 'high'
                severity_score += 3
            elif any(term in finding_text for term in medium_urgency_terms):
                if urgency_level != 'high':
                    urgency_level = 'medium'
                severity_score += 2
            else:
                severity_score += 1
        
        return {
            'urgency_level': urgency_level,
            'severity_score': min(severity_score, 10),
            'recommended_action': self._get_urgency_action(urgency_level)
        }
    
    def _get_urgency_action(self, urgency_level: str) -> str:
        """Get recommended action based on urgency level."""
        actions = {
            'high': 'Immediate medical attention required. Consider emergency consultation.',
            'medium': 'Prompt follow-up with healthcare provider recommended.',
            'routine': 'Routine follow-up as clinically indicated.'
        }
        return actions.get(urgency_level, 'Clinical correlation recommended.')
    
    def _generate_recommendations(self, findings: List[Dict[str, Any]], image_type: str) -> List[str]:
        """Generate clinical recommendations based on findings."""
        recommendations = []
        
        if not findings:
            recommendations.append("No additional imaging required at this time.")
            recommendations.append("Continue routine clinical monitoring as indicated.")
            return recommendations
        
        # Type-specific recommendations
        if image_type == 'xray':
            recommendations.extend(self._get_xray_recommendations(findings))
        elif image_type == 'ct_scan':
            recommendations.extend(self._get_ct_recommendations(findings))
        elif image_type == 'mri':
            recommendations.extend(self._get_mri_recommendations(findings))
        elif image_type == 'ultrasound':
            recommendations.extend(self._get_ultrasound_recommendations(findings))
        else:
            recommendations.extend(self._get_general_recommendations(findings))
        
        # Add general recommendations
        recommendations.append("Clinical correlation with patient history and physical examination.")
        recommendations.append("Consider additional imaging if clinical suspicion persists.")
        
        return recommendations
    
    def _get_xray_recommendations(self, findings: List[Dict[str, Any]]) -> List[str]:
        """Get X-ray specific recommendations."""
        recommendations = []
        
        for finding in findings:
            finding_text = str(finding).lower()
            
            if 'pneumonia' in finding_text:
                recommendations.append("Consider follow-up chest X-ray in 6-8 weeks to assess resolution.")
            elif 'fracture' in finding_text:
                recommendations.append("Orthopedic consultation recommended for fracture management.")
            elif 'mass' in finding_text or 'nodule' in finding_text:
                recommendations.append("Consider CT scan for further characterization of mass/nodule.")
            elif 'effusion' in finding_text:
                recommendations.append("Consider ultrasound for quantification of pleural effusion.")
        
        return recommendations
    
    def _get_ct_recommendations(self, findings: List[Dict[str, Any]]) -> List[str]:
        """Get CT scan specific recommendations."""
        recommendations = []
        
        for finding in findings:
            finding_text = str(finding).lower()
            
            if 'mass' in finding_text or 'nodule' in finding_text:
                recommendations.append("Consider PET-CT for metabolic assessment if malignancy suspected.")
            elif 'hemorrhage' in finding_text:
                recommendations.append("Neurosurgical consultation recommended for hemorrhage management.")
            elif 'infection' in finding_text or 'abscess' in finding_text:
                recommendations.append("Infectious disease consultation may be warranted.")
        
        return recommendations
    
    def _get_mri_recommendations(self, findings: List[Dict[str, Any]]) -> List[str]:
        """Get MRI specific recommendations."""
        recommendations = []
        
        for finding in findings:
            finding_text = str(finding).lower()
            
            if 'mass' in finding_text or 'lesion' in finding_text:
                recommendations.append("Consider contrast-enhanced MRI for better lesion characterization.")
            elif 'degenerative' in finding_text:
                recommendations.append("Physical therapy consultation recommended for degenerative changes.")
        
        return recommendations
    
    def _get_ultrasound_recommendations(self, findings: List[Dict[str, Any]]) -> List[str]:
        """Get ultrasound specific recommendations."""
        recommendations = []
        
        for finding in findings:
            finding_text = str(finding).lower()
            
            if 'cyst' in finding_text:
                recommendations.append("Consider follow-up ultrasound in 6 months for cyst monitoring.")
            elif 'stone' in finding_text:
                recommendations.append("Urological consultation recommended for stone management.")
        
        return recommendations
    
    def _get_general_recommendations(self, findings: List[Dict[str, Any]]) -> List[str]:
        """Get general recommendations for medical images."""
        recommendations = []
        
        if any('mass' in str(f).lower() or 'lesion' in str(f).lower() for f in findings):
            recommendations.append("Consider biopsy for tissue diagnosis if clinically indicated.")
        
        if any('infection' in str(f).lower() for f in findings):
            recommendations.append("Consider infectious disease consultation.")
        
        return recommendations
    
    def _calculate_confidence(self, findings: List[Dict[str, Any]]) -> str:
        """Calculate confidence level based on findings quality."""
        if not findings:
            return 'high'  # High confidence in normal study
        
        # Count high confidence findings
        high_confidence_count = sum(1 for f in findings if f.get('confidence') == 'high')
        total_findings = len(findings)
        
        if high_confidence_count / total_findings >= 0.8:
            return 'high'
        elif high_confidence_count / total_findings >= 0.5:
            return 'medium'
        else:
            return 'low'
    
    def _generate_differential_diagnosis(self, findings: List[Dict[str, Any]], image_type: str) -> List[str]:
        """Generate differential diagnosis based on findings."""
        differential = []
        
        for finding in findings:
            finding_text = str(finding).lower()
            
            if 'mass' in finding_text or 'nodule' in finding_text:
                differential.extend(['Neoplasm', 'Inflammatory mass', 'Infection'])
            elif 'infection' in finding_text:
                differential.extend(['Bacterial infection', 'Viral infection', 'Fungal infection'])
            elif 'fracture' in finding_text:
                differential.extend(['Trauma', 'Pathological fracture', 'Stress fracture'])
        
        return list(set(differential))  # Remove duplicates
    
    def _generate_clinical_impression(self, findings: List[Dict[str, Any]], image_type: str) -> str:
        """Generate clinical impression summary."""
        if not findings:
            return f"Normal {image_type} study with no significant abnormalities detected."
        
        finding_count = len(findings)
        return f"{image_type.title()} study reveals {finding_count} finding(s) requiring clinical correlation and appropriate follow-up as indicated."
