"""
Main LangGraph workflow for Medical Imaging Diagnosis Agent.
"""

import asyncio
import logging
from typing import Dict, Any, Optional
from langgraph.graph import StateGraph, END
from agents.base_agent import AgentState
from agents.preprocessing_agent import PreprocessingAgent
from agents.analysis_agent import AnalysisAgent
from agents.diagnosis_agent import DiagnosisAgent
from agents.report_agent import ReportAgent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MedicalImagingWorkflow:
    """Main workflow for medical imaging diagnosis using LangGraph."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.workflow = self._build_workflow()
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow."""
        # Initialize agents
        preprocessing_agent = PreprocessingAgent(self.config.get('preprocessing', {}))
        analysis_agent = AnalysisAgent(self.config.get('analysis', {}))
        diagnosis_agent = DiagnosisAgent(self.config.get('diagnosis', {}))
        report_agent = ReportAgent(self.config.get('report', {}))
        
        # Create workflow graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("preprocess", self._create_agent_node(preprocessing_agent))
        workflow.add_node("analyze", self._create_agent_node(analysis_agent))
        workflow.add_node("diagnose", self._create_agent_node(diagnosis_agent))
        workflow.add_node("generate_report", self._create_agent_node(report_agent))
        
        # Define edges
        workflow.set_entry_point("preprocess")
        workflow.add_edge("preprocess", "analyze")
        workflow.add_edge("analyze", "diagnose")
        workflow.add_edge("diagnose", "generate_report")
        workflow.add_edge("generate_report", END)
        
        # Add conditional edges for error handling
        workflow.add_conditional_edges(
            "preprocess",
            self._should_continue,
            {
                "continue": "analyze",
                "error": END
            }
        )
        
        workflow.add_conditional_edges(
            "analyze",
            self._should_continue,
            {
                "continue": "diagnose",
                "error": END
            }
        )
        
        workflow.add_conditional_edges(
            "diagnose",
            self._should_continue,
            {
                "continue": "generate_report",
                "error": END
            }
        )
        
        workflow.add_conditional_edges(
            "generate_report",
            self._should_continue,
            {
                "continue": END,
                "error": END
            }
        )
        
        return workflow.compile()
    
    def _create_agent_node(self, agent):
        """Create a node function for an agent."""
        async def agent_node(state: AgentState) -> AgentState:
            try:
                logger.info(f"Starting {agent.name}")
                result = await agent.process(state)
                logger.info(f"Completed {agent.name}")
                return result
            except Exception as e:
                logger.error(f"Error in {agent.name}: {e}")
                state.error = f"Error in {agent.name}: {str(e)}"
                return state
        
        return agent_node
    
    def _should_continue(self, state: AgentState) -> str:
        """Determine if workflow should continue or end due to error."""
        if state.error:
            logger.error(f"Workflow error: {state.error}")
            return "error"
        return "continue"
    
    async def process_image(self, 
                          image_data: bytes, 
                          image_type: Optional[str] = None,
                          image_path: Optional[str] = None) -> Dict[str, Any]:
        """Process a medical image through the complete workflow."""
        try:
            # Initialize state
            initial_state = AgentState(
                image_data=image_data,
                image_path=image_path,
                image_type=image_type,
                metadata={
                    'workflow_start': True,
                    'image_size': len(image_data) if image_data else 0
                }
            )
            
            logger.info("Starting medical imaging workflow")
            
            # Execute workflow
            final_state = await self.workflow.ainvoke(initial_state)
            
            # Prepare result
            result = {
                'success': final_state.error is None,
                'error': final_state.error,
                'analysis_results': final_state.analysis_results,
                'diagnosis': final_state.diagnosis,
                'report': final_state.report,
                'metadata': final_state.metadata
            }
            
            if final_state.error:
                logger.error(f"Workflow failed: {final_state.error}")
            else:
                logger.info("Workflow completed successfully")
            
            return result
            
        except Exception as e:
            logger.error(f"Workflow execution error: {e}")
            return {
                'success': False,
                'error': f"Workflow execution error: {str(e)}",
                'analysis_results': None,
                'diagnosis': None,
                'report': None,
                'metadata': None
            }
    
    def get_workflow_status(self) -> Dict[str, Any]:
        """Get current workflow status and configuration."""
        return {
            'workflow_type': 'medical_imaging_diagnosis',
            'agents': [
                'PreprocessingAgent',
                'AnalysisAgent', 
                'DiagnosisAgent',
                'ReportAgent'
            ],
            'config': self.config,
            'status': 'ready'
        }


# Convenience function for easy usage
async def analyze_medical_image(image_data: bytes, 
                              image_type: Optional[str] = None,
                              config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Convenience function to analyze a medical image."""
    workflow = MedicalImagingWorkflow(config)
    return await workflow.process_image(image_data, image_type)


# Example usage
if __name__ == "__main__":
    # Example configuration
    config = {
        'analysis': {
            'google_api_key': 'your_api_key_here'
        },
        'preprocessing': {
            'max_file_size': 10 * 1024 * 1024  # 10MB
        }
    }
    
    # Create workflow
    workflow = MedicalImagingWorkflow(config)
    
    # Example usage (you would need actual image data)
    async def example_usage():
        # This is just an example - you would need actual image data
        sample_image_data = b"sample_image_data_here"
        
        result = await workflow.process_image(
            image_data=sample_image_data,
            image_type='xray'
        )
        
        print("Workflow result:", result)
    
    # Run example
    # asyncio.run(example_usage())
