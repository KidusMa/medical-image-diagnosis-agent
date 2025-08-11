#!/usr/bin/env python3
"""
Simple script to run the Medical Imaging Diagnosis Agent FastAPI backend.
"""

import os
import sys
import subprocess

def check_dependencies():
    """Check if required dependencies are installed."""
    try:
        import fastapi
        import uvicorn
        import langgraph
        import google.generativeai
        print("✅ All required dependencies are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install dependencies with: pip install -r requirements.txt")
        return False

def check_api_key():
    """Check if Google API key is set."""
    api_key = os.getenv('GOOGLE_API_KEY')
    if not api_key:
        print("⚠️  Warning: GOOGLE_API_KEY environment variable not set")
        print("You can set it with: export GOOGLE_API_KEY='your_api_key_here'")
        print("Or add it to your .env file")
        return False
    else:
        print("✅ Google API key found")
        return True

def main():
    """Main function to run the FastAPI backend."""
    print("🏥 Medical Imaging Diagnosis Agent - API Backend")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Check API key
    check_api_key()
    
    print("\n🚀 Starting FastAPI backend...")
    print("API will be available at: http://localhost:8000")
    print("API documentation at: http://localhost:8000/docs")
    print("Press Ctrl+C to stop the server")
    print("-" * 50)
    
    try:
        # Run uvicorn
        subprocess.run([
            sys.executable, "-m", "uvicorn", "api.main:app",
            "--host", "0.0.0.0",
            "--port", "8000",
            "--reload"
        ])
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
    except Exception as e:
        print(f"❌ Error running server: {e}")

if __name__ == "__main__":
    main()
