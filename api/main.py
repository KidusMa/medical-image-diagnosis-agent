"""
FastAPI backend for Medical Imaging Diagnosis Agent.
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
import asyncio
import os
import uuid
import json
from datetime import datetime
import logging

# Import our workflow
import sys
sys.path.append('..')
from workflow import MedicalImagingWorkflow
from agents.base_agent import AgentState

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Medical Imaging Diagnosis Agent API",
    description="AI-powered medical image analysis using LangGraph and Gemini 2.0 Flash",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global workflow instance
workflow = None

# Request/Response models
class AnalysisRequest(BaseModel):
    image_type: Optional[str] = "auto"
    confidence_threshold: Optional[float] = 0.6

class AnalysisResponse(BaseModel):
    request_id: str
    status: str
    success: bool
    error: Optional[str] = None
    analysis_results: Optional[Dict[str, Any]] = None
    diagnosis: Optional[Dict[str, Any]] = None
    report: Optional[Dict[str, Any]] = None
    metadata: Optional[Dict[str, Any]] = None
    created_at: str

class HealthResponse(BaseModel):
    status: str
    workflow_ready: bool
    timestamp: str

# In-memory storage for results (use database in production)
analysis_results = {}

def initialize_workflow():
    """Initialize the medical imaging workflow."""
    global workflow
    try:
        # Get API key from environment
        api_key = os.getenv('GOOGLE_API_KEY')
        if not api_key:
            logger.error("Google API key not found in environment variables")
            return False
        
        config = {
            'analysis': {
                'google_api_key': api_key
            },
            'preprocessing': {
                'max_file_size': 10 * 1024 * 1024  # 10MB
            }
        }
        
        workflow = MedicalImagingWorkflow(config)
        logger.info("Workflow initialized successfully")
        return True
    except Exception as e:
        logger.error(f"Error initializing workflow: {e}")
        return False

@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    logger.info("Starting Medical Imaging Diagnosis Agent API")
    initialize_workflow()

@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint."""
    return {
        "message": "Medical Imaging Diagnosis Agent API",
        "version": "1.0.0",
        "docs": "/docs"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        workflow_ready=workflow is not None,
        timestamp=datetime.now().isoformat()
    )

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_image(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    image_type: Optional[str] = "auto",
    confidence_threshold: Optional[float] = 0.6
):
    """Analyze a medical image."""
    try:
        # Validate file
        if not file:
            raise HTTPException(status_code=400, detail="No file uploaded")
        
        # Check file size (10MB limit)
        file_size = 0
        file_content = await file.read()
        file_size = len(file_content)
        
        if file_size > 10 * 1024 * 1024:  # 10MB
            raise HTTPException(status_code=400, detail="File too large. Maximum size is 10MB")
        
        # Check file type
        allowed_types = ['image/png', 'image/jpeg', 'image/jpg', 'image/tiff', 'image/bmp']
        if file.content_type not in allowed_types:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type. Allowed types: {', '.join(allowed_types)}"
            )
        
        # Generate request ID
        request_id = str(uuid.uuid4())
        
        # Initialize result entry
        analysis_results[request_id] = {
            "status": "processing",
            "created_at": datetime.now().isoformat(),
            "file_name": file.filename,
            "file_size": file_size,
            "image_type": image_type
        }
        
        # Process image in background
        background_tasks.add_task(
            process_image_background,
            request_id,
            file_content,
            image_type,
            confidence_threshold
        )
        
        return AnalysisResponse(
            request_id=request_id,
            status="processing",
            success=True,
            created_at=datetime.now().isoformat()
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in analyze endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

async def process_image_background(
    request_id: str,
    image_data: bytes,
    image_type: str,
    confidence_threshold: float
):
    """Process image in background task."""
    try:
        logger.info(f"Processing image for request {request_id}")
        
        # Update status
        analysis_results[request_id]["status"] = "processing"
        
        # Check if workflow is available
        if workflow is None:
            analysis_results[request_id].update({
                "status": "failed",
                "error": "Workflow not initialized"
            })
            return
        
        # Process image
        result = await workflow.process_image(
            image_data=image_data,
            image_type=image_type if image_type != "auto" else None
        )
        
        # Store results
        analysis_results[request_id].update({
            "status": "completed" if result.get('success') else "failed",
            "success": result.get('success', False),
            "error": result.get('error'),
            "analysis_results": result.get('analysis_results'),
            "diagnosis": result.get('diagnosis'),
            "report": result.get('report'),
            "metadata": result.get('metadata'),
            "completed_at": datetime.now().isoformat()
        })
        
        logger.info(f"Completed processing for request {request_id}")
        
    except Exception as e:
        logger.error(f"Error processing image for request {request_id}: {e}")
        analysis_results[request_id].update({
            "status": "failed",
            "error": f"Processing error: {str(e)}"
        })

@app.get("/status/{request_id}", response_model=AnalysisResponse)
async def get_analysis_status(request_id: str):
    """Get the status of an analysis request."""
    if request_id not in analysis_results:
        raise HTTPException(status_code=404, detail="Request not found")
    
    result = analysis_results[request_id]
    
    return AnalysisResponse(
        request_id=request_id,
        status=result["status"],
        success=result.get("success", False),
        error=result.get("error"),
        analysis_results=result.get("analysis_results"),
        diagnosis=result.get("diagnosis"),
        report=result.get("report"),
        metadata=result.get("metadata"),
        created_at=result["created_at"]
    )

@app.get("/results/{request_id}")
async def get_analysis_results(request_id: str):
    """Get complete analysis results."""
    if request_id not in analysis_results:
        raise HTTPException(status_code=404, detail="Request not found")
    
    result = analysis_results[request_id]
    
    if result["status"] != "completed":
        raise HTTPException(
            status_code=400, 
            detail=f"Analysis not completed. Current status: {result['status']}"
        )
    
    return result

@app.get("/download/report/{request_id}")
async def download_report(request_id: str, format: str = "txt"):
    """Download analysis report."""
    if request_id not in analysis_results:
        raise HTTPException(status_code=404, detail="Request not found")
    
    result = analysis_results[request_id]
    
    if result["status"] != "completed":
        raise HTTPException(
            status_code=400, 
            detail=f"Analysis not completed. Current status: {result['status']}"
        )
    
    report = result.get("report", {})
    
    if format.lower() == "json":
        # Return JSON report
        structured_data = report.get("structured_data", {})
        return JSONResponse(
            content=structured_data,
            headers={
                "Content-Disposition": f"attachment; filename=medical_report_{request_id}.json"
            }
        )
    else:
        # Return text report
        formatted_report = report.get("formatted_report", "No report available")
        return JSONResponse(
            content={"report": formatted_report},
            headers={
                "Content-Disposition": f"attachment; filename=medical_report_{request_id}.txt"
            }
        )

@app.get("/workflow/status")
async def get_workflow_status():
    """Get workflow status and configuration."""
    if workflow is None:
        raise HTTPException(status_code=503, detail="Workflow not initialized")
    
    return workflow.get_workflow_status()

@app.delete("/results/{request_id}")
async def delete_analysis_result(request_id: str):
    """Delete analysis result."""
    if request_id not in analysis_results:
        raise HTTPException(status_code=404, detail="Request not found")
    
    del analysis_results[request_id]
    return {"message": "Analysis result deleted successfully"}

@app.get("/results")
async def list_analysis_results(limit: int = 10, offset: int = 0):
    """List recent analysis results."""
    results = list(analysis_results.items())
    results.sort(key=lambda x: x[1]["created_at"], reverse=True)
    
    paginated_results = results[offset:offset + limit]
    
    return {
        "total": len(results),
        "limit": limit,
        "offset": offset,
        "results": [
            {
                "request_id": req_id,
                "status": result["status"],
                "file_name": result.get("file_name"),
                "created_at": result["created_at"],
                "completed_at": result.get("completed_at")
            }
            for req_id, result in paginated_results
        ]
    }

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error"}
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
