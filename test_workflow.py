"""
Test script for Medical Imaging Diagnosis Agent workflow.
"""

import asyncio
import os
import sys
from PIL import Image
import numpy as np
from io import BytesIO

# Add the project root to the path
sys.path.append('.')

from workflow import MedicalImagingWorkflow
from utils.image_utils import create_sample_medical_image


def create_sample_medical_image():
    """Create a sample medical image for testing."""
    # Create a simple grayscale image that looks like an X-ray
    width, height = 512, 512
    
    # Create base image with some structure
    image_array = np.random.normal(128, 30, (height, width)).astype(np.uint8)
    
    # Add some "anatomical" features
    # Add a circular "lung" area
    center_x, center_y = width // 2, height // 2
    for y in range(height):
        for x in range(width):
            distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            if distance < 150:
                # Darker area (lungs)
                image_array[y, x] = max(0, image_array[y, x] - 50)
            elif distance < 200:
                # Rib-like structures
                if (x + y) % 20 < 5:
                    image_array[y, x] = min(255, image_array[y, x] + 30)
    
    # Add some "pathology" - a small bright spot
    image_array[200:220, 300:320] = 200
    
    # Convert to PIL Image
    image = Image.fromarray(image_array, mode='L')
    
    # Convert to bytes
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    return buffer.getvalue()


async def test_workflow():
    """Test the medical imaging workflow."""
    print("🏥 Medical Imaging Diagnosis Agent - Test Script")
    print("=" * 50)
    
    # Check for API key
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("❌ Error: GOOGLE_API_KEY environment variable not set")
        print("Please set your Google AI API key:")
        print("export GOOGLE_API_KEY='your_api_key_here'")
        return
    
    print("✅ API key found")
    
    # Initialize workflow
    print("\n🔧 Initializing workflow...")
    config = {
        'analysis': {
            'google_api_key': api_key
        },
        'preprocessing': {
            'max_file_size': 10 * 1024 * 1024
        }
    }
    
    try:
        workflow = MedicalImagingWorkflow(config)
        print("✅ Workflow initialized successfully")
    except Exception as e:
        print(f"❌ Error initializing workflow: {e}")
        return
    
    # Get workflow status
    status = workflow.get_workflow_status()
    print(f"📊 Workflow status: {status['status']}")
    print(f"🤖 Agents: {', '.join(status['agents'])}")
    
    # Create sample image
    print("\n🖼️ Creating sample medical image...")
    try:
        sample_image_data = create_sample_medical_image()
        print(f"✅ Sample image created ({len(sample_image_data)} bytes)")
    except Exception as e:
        print(f"❌ Error creating sample image: {e}")
        return
    
    # Test image processing
    print("\n🔬 Processing sample image...")
    try:
        result = await workflow.process_image(
            image_data=sample_image_data,
            image_type='xray'
        )
        
        if result.get('success'):
            print("✅ Image processing completed successfully")
            
            # Display results summary
            print("\n📊 Results Summary:")
            print("-" * 30)
            
            # Analysis results
            analysis = result.get('analysis_results', {})
            if analysis:
                print(f"🔍 Analysis: {'Available' if analysis.get('raw_analysis') else 'Not available'}")
            
            # Diagnosis results
            diagnosis = result.get('diagnosis', {})
            if diagnosis:
                print(f"🏥 Diagnosis: {'Available' if diagnosis.get('diagnostic_summary') else 'Not available'}")
                if diagnosis.get('diagnostic_summary'):
                    print(f"   Summary: {diagnosis['diagnostic_summary'][:100]}...")
            
            # Report results
            report = result.get('report', {})
            if report:
                print(f"📄 Report: {'Available' if report.get('formatted_report') else 'Not available'}")
            
            # Metadata
            metadata = result.get('metadata', {})
            if metadata:
                print(f"📋 Metadata: Available")
                for key, value in metadata.items():
                    if isinstance(value, dict):
                        print(f"   {key}: {list(value.keys())}")
                    else:
                        print(f"   {key}: {value}")
            
            # Display detailed results if available
            if analysis and analysis.get('raw_analysis'):
                print(f"\n🔍 Detailed Analysis:")
                print("-" * 30)
                analysis_text = analysis['raw_analysis']
                # Truncate if too long
                if len(analysis_text) > 500:
                    analysis_text = analysis_text[:500] + "..."
                print(analysis_text)
            
            if diagnosis and diagnosis.get('diagnostic_summary'):
                print(f"\n🏥 Diagnostic Summary:")
                print("-" * 30)
                print(diagnosis['diagnostic_summary'])
            
            if diagnosis and diagnosis.get('recommendations'):
                print(f"\n💡 Recommendations:")
                print("-" * 30)
                for i, rec in enumerate(diagnosis['recommendations'], 1):
                    print(f"{i}. {rec}")
            
        else:
            print(f"❌ Image processing failed: {result.get('error', 'Unknown error')}")
    
    except Exception as e:
        print(f"❌ Error during image processing: {e}")
        import traceback
        traceback.print_exc()


async def test_individual_agents():
    """Test individual agents separately."""
    print("\n🧪 Testing Individual Agents")
    print("=" * 30)
    
    # This would test each agent individually
    # For now, just show the structure
    print("Individual agent testing not implemented in this demo")
    print("The workflow orchestrates all agents automatically")


def main():
    """Main test function."""
    print("Medical Imaging Diagnosis Agent - Test Suite")
    print("=" * 50)
    
    # Run tests
    asyncio.run(test_workflow())
    
    print("\n" + "=" * 50)
    print("🏁 Test completed")


if __name__ == "__main__":
    main()
