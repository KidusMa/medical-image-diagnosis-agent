"""
Base agent class for the Medical Imaging Diagnosis Agent system.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from pydantic import BaseModel
import logging

logger = logging.getLogger(__name__)


class AgentState(BaseModel):
    """Base state class for agent communication."""
    image_data: Optional[bytes] = None
    image_path: Optional[str] = None
    image_type: Optional[str] = None
    analysis_results: Optional[Dict[str, Any]] = None
    diagnosis: Optional[Dict[str, Any]] = None
    report: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class BaseAgent(ABC):
    """Base class for all agents in the medical imaging diagnosis system."""
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        self.name = name
        self.config = config or {}
        self.logger = logging.getLogger(f"{__name__}.{name}")
    
    @abstractmethod
    async def process(self, state: AgentState) -> AgentState:
        """Process the current state and return updated state."""
        pass
    
    def validate_input(self, state: AgentState) -> bool:
        """Validate input state for this agent."""
        return True
    
    def log_processing(self, state: AgentState):
        """Log processing information."""
        self.logger.info(f"Processing with {self.name} agent")
        if state.image_type:
            self.logger.info(f"Image type: {state.image_type}")
    
    def handle_error(self, state: AgentState, error: Exception) -> AgentState:
        """Handle errors during processing."""
        error_msg = f"Error in {self.name}: {str(error)}"
        self.logger.error(error_msg)
        state.error = error_msg
        return state
