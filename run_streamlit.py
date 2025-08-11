#!/usr/bin/env python3
"""
Simple script to run the Medical Imaging Diagnosis Agent Streamlit app.
"""

import os
import sys
import subprocess

def check_dependencies():
    """Check if required dependencies are installed."""
    try:
        import streamlit
        import langgraph
        import google.generativeai
        import PIL
        import cv2
        import numpy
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
    """Main function to run the Streamlit app."""
    print("🏥 Medical Imaging Diagnosis Agent")
    print("=" * 40)
    
    # Check dependencies
    if not check_dependencies():
        return
    
    # Check API key
    check_api_key()
    
    print("\n🚀 Starting Streamlit application...")
    print("The app will open in your default web browser")
    print("Press Ctrl+C to stop the application")
    print("-" * 40)
    
    try:
        # Run streamlit
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py",
            "--server.port", "8501",
            "--server.address", "localhost"
        ])
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"❌ Error running application: {e}")

if __name__ == "__main__":
    main()
