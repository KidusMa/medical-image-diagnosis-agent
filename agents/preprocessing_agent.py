"""
Image preprocessing agent for medical image validation and enhancement.
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
import os
from typing import Tuple, Optional
from .base_agent import BaseAgent, AgentState


class PreprocessingAgent(BaseAgent):
    """Agent responsible for image preprocessing and validation."""
    
    def __init__(self, config: Optional[dict] = None):
        super().__init__("PreprocessingAgent", config)
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.tiff', '.bmp', '.dicom'}
        self.max_file_size = self.config.get('max_file_size', 10 * 1024 * 1024)  # 10MB
    
    async def process(self, state: AgentState) -> AgentState:
        """Process and validate the input image."""
        try:
            self.log_processing(state)
            
            if not self.validate_input(state):
                state.error = "Invalid input for preprocessing"
                return state
            
            # Validate file size
            if state.image_data and len(state.image_data) > self.max_file_size:
                state.error = f"File size exceeds maximum allowed size of {self.max_file_size} bytes"
                return state
            
            # Process image
            processed_image = await self._process_image(state)
            if processed_image:
                state.image_data = processed_image
                state.metadata = state.metadata or {}
                state.metadata['preprocessing'] = {
                    'status': 'completed',
                    'enhancements_applied': True
                }
            
            return state
            
        except Exception as e:
            return self.handle_error(state, e)
    
    def validate_input(self, state: AgentState) -> bool:
        """Validate that we have image data to process."""
        return state.image_data is not None or state.image_path is not None
    
    async def _process_image(self, state: AgentState) -> Optional[bytes]:
        """Process the image with enhancements."""
        try:
            # Load image
            if state.image_data:
                image = Image.open(io.BytesIO(state.image_data))
            elif state.image_path:
                image = Image.open(state.image_path)
            else:
                return None
            
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Apply enhancements
            enhanced_image = self._apply_enhancements(image)
            
            # Convert back to bytes
            output_buffer = io.BytesIO()
            enhanced_image.save(output_buffer, format='PNG', quality=95)
            return output_buffer.getvalue()
            
        except Exception as e:
            self.logger.error(f"Error processing image: {e}")
            return None
    
    def _apply_enhancements(self, image: Image.Image) -> Image.Image:
        """Apply medical image enhancements."""
        # Enhance contrast
        contrast_enhancer = ImageEnhance.Contrast(image)
        image = contrast_enhancer.enhance(1.2)
        
        # Enhance sharpness
        sharpness_enhancer = ImageEnhance.Sharpness(image)
        image = sharpness_enhancer.enhance(1.1)
        
        # Enhance brightness slightly
        brightness_enhancer = ImageEnhance.Brightness(image)
        image = brightness_enhancer.enhance(1.05)
        
        return image
    
    def detect_image_type(self, image_data: bytes) -> str:
        """Detect the type of medical image based on characteristics."""
        try:
            image = Image.open(io.BytesIO(image_data))
            
            # Basic heuristics for medical image types
            # This is a simplified approach - in practice, you'd use more sophisticated methods
            
            # Check if it's grayscale (common in X-rays, CT scans)
            if image.mode in ['L', 'LA']:
                return 'xray'
            
            # Check image dimensions and characteristics
            width, height = image.size
            aspect_ratio = width / height
            
            # CT scans often have specific aspect ratios
            if 0.8 <= aspect_ratio <= 1.2:
                return 'ct_scan'
            
            # MRI scans often have specific characteristics
            if width > 512 and height > 512:
                return 'mri'
            
            # Default to general medical image
            return 'medical_image'
            
        except Exception as e:
            self.logger.warning(f"Could not detect image type: {e}")
            return 'unknown'
