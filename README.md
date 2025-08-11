# Medical Imaging Diagnosis Agent

An AI-powered medical imaging diagnosis system built with LangGraph and Gemini 2.0 Flash that provides expert analysis of medical images and videos.

## Features

- **Multi-modal Analysis**: Supports various medical imaging formats (X-rays, CT scans, MRI, ultrasound, etc.)
- **Expert Diagnosis**: AI-powered analysis with detailed diagnostic insights
- **Interactive Interface**: Web-based UI for easy image upload and analysis
- **Comprehensive Reports**: Detailed findings with explanations and recommendations
- **Video Analysis**: Support for medical video analysis
- **Secure Processing**: Local processing with optional cloud integration
- **RESTful API**: Full API backend for integration with other systems

## 🏗️ Architecture

The system uses LangGraph to orchestrate a sophisticated multi-agent workflow:

1. **Preprocessing Agent**: Handles image validation, enhancement, and format conversion
2. **Analysis Agent**: Performs detailed medical image analysis using Gemini 2.0 Flash
3. **Diagnosis Agent**: Provides expert diagnostic insights and recommendations
4. **Report Generation Agent**: Creates comprehensive medical reports

## 📋 Prerequisites

- Python 3.8 or higher
- Google AI API key (for Gemini 2.0 Flash)
- 8GB+ RAM recommended for processing large images

## 🛠️ Installation

1. **Clone the repository:**
```bash
git clone <repository-url>
cd medical-image-diagnosis-agent
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Set up environment variables:**
```bash
# Copy the example environment file
cp env_example.txt .env

# Edit .env and add your Google AI API key
GOOGLE_API_KEY=your_google_ai_api_key_here
```

4. **Get a Google AI API key:**
   - Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
   - Create a new API key
   - Add it to your `.env` file

## 🚀 Quick Start

### Option 1: Streamlit Web Interface (Recommended)

```bash
# Run the Streamlit app
python run_streamlit.py

# Or directly with streamlit
streamlit run app.py
```

The web interface will open at `http://localhost:8501`

### Option 2: FastAPI Backend

```bash
# Run the API backend
python run_api.py

# Or directly with uvicorn
uvicorn api.main:app --reload
```

The API will be available at `http://localhost:8000`
API documentation at `http://localhost:8000/docs`

### Option 3: Test the Workflow

```bash
# Run the test script
python test_workflow.py
```

## 📖 Usage

### Web Interface

1. **Upload Image**: Drag and drop or select a medical image file
2. **Select Type**: Choose the type of medical imaging (X-ray, CT, MRI, etc.)
3. **Analyze**: Click "Analyze Image" to start processing
4. **Review Results**: View detailed analysis, diagnosis, and recommendations
5. **Download Report**: Save comprehensive medical reports in TXT or JSON format

### API Usage

```python
import requests

# Upload and analyze an image
with open('medical_image.png', 'rb') as f:
    files = {'file': f}
    response = requests.post(
        'http://localhost:8000/analyze',
        files=files,
        params={'image_type': 'xray'}
    )

# Get results
request_id = response.json()['request_id']
results = requests.get(f'http://localhost:8000/results/{request_id}').json()
```

### Programmatic Usage

```python
from workflow import MedicalImagingWorkflow
import asyncio

# Initialize workflow
config = {
    'analysis': {'google_api_key': 'your_api_key'}
}
workflow = MedicalImagingWorkflow(config)

# Process image
async def analyze_image():
    with open('medical_image.png', 'rb') as f:
        image_data = f.read()
    
    result = await workflow.process_image(
        image_data=image_data,
        image_type='xray'
    )
    
    print(result['diagnosis']['diagnostic_summary'])

asyncio.run(analyze_image())
```

## 🔧 Configuration

### Environment Variables

- `GOOGLE_API_KEY`: Your Google AI API key (required)
- `DEBUG`: Enable debug mode (default: False)
- `LOG_LEVEL`: Logging level (default: INFO)
- `MAX_FILE_SIZE`: Maximum file size in bytes (default: 10MB)

### Workflow Configuration

```python
config = {
    'analysis': {
        'google_api_key': 'your_api_key',
        'model': 'gemini-2.0-flash-exp'
    },
    'preprocessing': {
        'max_file_size': 10 * 1024 * 1024,
        'enhancement_level': 1.2
    },
    'diagnosis': {
        'confidence_threshold': 0.6
    }
}
```

## 📊 Supported Image Types

- **X-rays**: Chest X-rays, bone X-rays, dental X-rays
- **CT Scans**: Head CT, chest CT, abdominal CT
- **MRI**: Brain MRI, spine MRI, joint MRI
- **Ultrasound**: Abdominal, cardiac, obstetric ultrasound
- **General**: Any medical imaging format

## 🔒 Security & Privacy

- **Local Processing**: All image processing is done locally
- **No Data Storage**: No patient data is stored permanently
- **HIPAA Compliant**: Follows healthcare data handling best practices
- **Secure API**: Authentication and rate limiting available
- **Data Encryption**: All data is encrypted in transit

## 🧪 Testing

```bash
# Run the test suite
python test_workflow.py

# Test individual components
python -m pytest tests/
```

## 📁 Project Structure

```
medical-image-diagnosis-agent/
├── agents/                 # LangGraph agents
│   ├── base_agent.py      # Base agent class
│   ├── preprocessing_agent.py
│   ├── analysis_agent.py
│   ├── diagnosis_agent.py
│   └── report_agent.py
├── api/                   # FastAPI backend
│   └── main.py
├── utils/                 # Utility functions
│   └── image_utils.py
├── workflow.py           # Main LangGraph workflow
├── app.py               # Streamlit web interface
├── requirements.txt     # Python dependencies
├── run_streamlit.py     # Streamlit runner
├── run_api.py          # API runner
└── test_workflow.py    # Test script
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

**This tool is for educational and research purposes only.**

- It should not be used as a substitute for professional medical diagnosis
- Always consult with qualified healthcare professionals for medical decisions
- The AI analysis is not a replacement for human medical expertise
- Use at your own risk and responsibility

## 🆘 Troubleshooting

### Common Issues

1. **API Key Error**: Make sure your Google AI API key is set correctly
2. **Import Errors**: Install all dependencies with `pip install -r requirements.txt`
3. **Memory Issues**: Reduce image size or increase system RAM
4. **Network Issues**: Check your internet connection for API calls

### Getting Help

- Check the [Issues](https://github.com/your-repo/issues) page
- Review the API documentation at `/docs`
- Run the test script to verify your setup

## 🎯 Roadmap

- [ ] Video analysis support
- [ ] Batch processing
- [ ] Advanced image segmentation
- [ ] Integration with PACS systems
- [ ] Mobile app
- [ ] Multi-language support
