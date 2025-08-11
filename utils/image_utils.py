"""
Utility functions for image processing and validation.
"""

import cv2
import numpy as np
from PIL import Image, ImageEnhance
import io
import os
from typing import Tuple, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


def validate_image_file(file_path: str) -> Dict[str, Any]:
    """Validate an image file and return metadata."""
    try:
        # Check if file exists
        if not os.path.exists(file_path):
            return {"valid": False, "error": "File does not exist"}
        
        # Get file size
        file_size = os.path.getsize(file_path)
        
        # Check file size (10MB limit)
        if file_size > 10 * 1024 * 1024:
            return {"valid": False, "error": "File too large (max 10MB)"}
        
        # Try to open image
        with Image.open(file_path) as img:
            # Get image metadata
            metadata = {
                "valid": True,
                "file_size": file_size,
                "format": img.format,
                "mode": img.mode,
                "width": img.width,
                "height": img.height,
                "aspect_ratio": img.width / img.height if img.height > 0 else 0
            }
            
            return metadata
    
    except Exception as e:
        return {"valid": False, "error": f"Validation error: {str(e)}"}


def validate_image_data(image_data: bytes) -> Dict[str, Any]:
    """Validate image data and return metadata."""
    try:
        # Check data size
        data_size = len(image_data)
        if data_size > 10 * 1024 * 1024:
            return {"valid": False, "error": "Image data too large (max 10MB)"}
        
        # Try to open image from bytes
        with Image.open(io.BytesIO(image_data)) as img:
            metadata = {
                "valid": True,
                "data_size": data_size,
                "format": img.format,
                "mode": img.mode,
                "width": img.width,
                "height": img.height,
                "aspect_ratio": img.width / img.height if img.height > 0 else 0
            }
            
            return metadata
    
    except Exception as e:
        return {"valid": False, "error": f"Validation error: {str(e)}"}


def enhance_medical_image(image: Image.Image, enhancement_level: float = 1.2) -> Image.Image:
    """Apply medical image enhancements."""
    try:
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Enhance contrast
        contrast_enhancer = ImageEnhance.Contrast(image)
        image = contrast_enhancer.enhance(enhancement_level)
        
        # Enhance sharpness
        sharpness_enhancer = ImageEnhance.Sharpness(image)
        image = sharpness_enhancer.enhance(1.1)
        
        # Enhance brightness slightly
        brightness_enhancer = ImageEnhance.Brightness(image)
        image = brightness_enhancer.enhance(1.05)
        
        return image
    
    except Exception as e:
        logger.error(f"Error enhancing image: {e}")
        return image


def detect_image_type(image: Image.Image) -> str:
    """Detect the type of medical image based on characteristics."""
    try:
        # Basic heuristics for medical image types
        width, height = image.size
        aspect_ratio = width / height
        
        # Check if it's grayscale (common in X-rays, CT scans)
        if image.mode in ['L', 'LA']:
            return 'xray'
        
        # CT scans often have specific aspect ratios
        if 0.8 <= aspect_ratio <= 1.2:
            return 'ct_scan'
        
        # MRI scans often have specific characteristics
        if width > 512 and height > 512:
            return 'mri'
        
        # Ultrasound often has different aspect ratios
        if aspect_ratio > 1.5 or aspect_ratio < 0.7:
            return 'ultrasound'
        
        # Default to general medical image
        return 'medical_image'
        
    except Exception as e:
        logger.warning(f"Could not detect image type: {e}")
        return 'unknown'


def resize_image_for_analysis(image: Image.Image, max_size: int = 1024) -> Image.Image:
    """Resize image for optimal analysis while maintaining aspect ratio."""
    try:
        width, height = image.size
        
        # Calculate new dimensions
        if width > height:
            new_width = max_size
            new_height = int(height * (max_size / width))
        else:
            new_height = max_size
            new_width = int(width * (max_size / height))
        
        # Resize image
        resized_image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        return resized_image
    
    except Exception as e:
        logger.error(f"Error resizing image: {e}")
        return image


def convert_to_grayscale(image: Image.Image) -> Image.Image:
    """Convert image to grayscale for medical analysis."""
    try:
        if image.mode != 'L':
            return image.convert('L')
        return image
    except Exception as e:
        logger.error(f"Error converting to grayscale: {e}")
        return image


def normalize_image(image: Image.Image) -> Image.Image:
    """Normalize image for better analysis."""
    try:
        # Convert to numpy array
        img_array = np.array(image)
        
        # Normalize to 0-1 range
        if img_array.dtype == np.uint8:
            img_array = img_array.astype(np.float32) / 255.0
        
        # Apply histogram equalization for better contrast
        if len(img_array.shape) == 2:  # Grayscale
            img_array = cv2.equalizeHist((img_array * 255).astype(np.uint8)).astype(np.float32) / 255.0
        elif len(img_array.shape) == 3:  # Color
            # Convert to LAB color space for better equalization
            lab = cv2.cvtColor((img_array * 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
            img_array = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32) / 255.0
        
        # Convert back to PIL Image
        normalized_image = Image.fromarray((img_array * 255).astype(np.uint8))
        
        return normalized_image
    
    except Exception as e:
        logger.error(f"Error normalizing image: {e}")
        return image


def extract_image_features(image: Image.Image) -> Dict[str, Any]:
    """Extract basic features from medical image."""
    try:
        features = {}
        
        # Basic image properties
        features['width'] = image.width
        features['height'] = image.height
        features['aspect_ratio'] = image.width / image.height if image.height > 0 else 0
        features['mode'] = image.mode
        features['format'] = image.format
        
        # Convert to numpy for analysis
        img_array = np.array(image)
        
        # Statistical features
        if len(img_array.shape) == 2:  # Grayscale
            features['mean_intensity'] = float(np.mean(img_array))
            features['std_intensity'] = float(np.std(img_array))
            features['min_intensity'] = float(np.min(img_array))
            features['max_intensity'] = float(np.max(img_array))
        elif len(img_array.shape) == 3:  # Color
            features['mean_intensity'] = float(np.mean(img_array))
            features['std_intensity'] = float(np.std(img_array))
            features['min_intensity'] = float(np.min(img_array))
            features['max_intensity'] = float(np.max(img_array))
        
        # Detect if image is likely medical
        features['is_medical'] = detect_medical_characteristics(img_array)
        
        return features
    
    except Exception as e:
        logger.error(f"Error extracting image features: {e}")
        return {}


def detect_medical_characteristics(img_array: np.ndarray) -> bool:
    """Detect if image has medical imaging characteristics."""
    try:
        # Check for typical medical image characteristics
        
        # 1. Check for high contrast (common in X-rays, CT scans)
        if len(img_array.shape) == 2:  # Grayscale
            contrast = np.std(img_array)
            if contrast > 50:  # High contrast threshold
                return True
        
        # 2. Check for specific intensity distributions
        if len(img_array.shape) == 2:
            # Medical images often have specific histogram characteristics
            hist, _ = np.histogram(img_array, bins=256, range=(0, 255))
            # Check for bimodal distribution (common in medical images)
            peaks = find_peaks(hist)
            if len(peaks) >= 2:
                return True
        
        # 3. Check for text or annotations (common in medical images)
        # This is a simplified check - in practice, you'd use OCR
        
        return False
    
    except Exception as e:
        logger.error(f"Error detecting medical characteristics: {e}")
        return False


def find_peaks(histogram: np.ndarray, min_distance: int = 20) -> list:
    """Find peaks in histogram."""
    try:
        peaks = []
        for i in range(1, len(histogram) - 1):
            if (histogram[i] > histogram[i-1] and 
                histogram[i] > histogram[i+1] and
                histogram[i] > np.mean(histogram) * 0.1):  # Minimum threshold
                peaks.append(i)
        
        # Filter peaks by minimum distance
        filtered_peaks = []
        for peak in peaks:
            if not any(abs(peak - p) < min_distance for p in filtered_peaks):
                filtered_peaks.append(peak)
        
        return filtered_peaks
    
    except Exception as e:
        logger.error(f"Error finding peaks: {e}")
        return []


def save_image_with_metadata(image: Image.Image, file_path: str, metadata: Dict[str, Any] = None):
    """Save image with embedded metadata."""
    try:
        # Save image
        image.save(file_path, format='PNG')
        
        # Save metadata separately
        if metadata:
            metadata_path = file_path.replace('.png', '_metadata.json')
            import json
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
        
        logger.info(f"Image saved to {file_path}")
    
    except Exception as e:
        logger.error(f"Error saving image: {e}")


def load_image_with_metadata(file_path: str) -> Tuple[Optional[Image.Image], Optional[Dict[str, Any]]]:
    """Load image and its metadata."""
    try:
        # Load image
        image = Image.open(file_path)
        
        # Load metadata if available
        metadata = None
        metadata_path = file_path.replace('.png', '_metadata.json')
        if os.path.exists(metadata_path):
            import json
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
        
        return image, metadata
    
    except Exception as e:
        logger.error(f"Error loading image: {e}")
        return None, None
