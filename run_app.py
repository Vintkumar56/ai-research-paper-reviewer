"""
Main entry point for the Research Paper Review System Streamlit app.

This script provides:
- Easy application startup
- Environment configuration
- Error handling
- Dependency checking

Run this script to start the Streamlit application:
    python run_app.py
"""

import os
import sys
import subprocess
from pathlib import Path

# On Windows, stdout may use cp1252 (e.g. when output is redirected), and the
# emoji in this script's print() calls would raise UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Add src to path
src_path = Path(__file__).parent / "src"
sys.path.insert(0, str(src_path.parent))  # Add project root to path

def check_dependencies():
    """Check if required dependencies are installed."""
    required_packages = [
        'streamlit',
        'requests',
        'pymupdf',
        'pdfplumber',
        'python-docx'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'pymupdf':
                __import__('fitz')
            elif package == 'python-docx':
                __import__('docx')
            else:
                __import__(package.replace('-', '_'))
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("❌ Missing required packages:")
        for package in missing_packages:
            print(f"  - {package}")
        
        print("\n📦 Install missing packages:")
        print(f"pip install {' '.join(missing_packages)}")
        
        return False
    
    print("✅ All dependencies are installed")
    return True

def check_ollama():
    """Check if Ollama is running and llama3 model is available."""
    try:
        import requests
        
        # Check if Ollama is running
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        response.raise_for_status()
        
        # Check if llama3 is available
        models = response.json().get('models', [])
        model_names = [model['name'].split(':')[0] for model in models]
        
        if 'llama3' not in model_names:
            print("⚠️  Warning: llama3 model not found in Ollama")
            print("💡 Install llama3 with: ollama pull llama3")
            print("📋 Available models:", ', '.join(model_names))
            return False
        else:
            print("✅ Ollama is running with llama3 model available")
            return True
    
    except requests.exceptions.RequestException:
        print("❌ Cannot connect to Ollama")
        print("💡 Make sure Ollama is running: ollama serve")
        print("📥 Install Ollama: https://ollama.ai/download")
        return False

def create_directories():
    """Create necessary directories for the application."""
    directories = [
        "data/guidelines",
        "data/vector_store",
        "data/uploads",
        "data/exports",
        "logs"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✅ Created necessary directories")

def main():
    """Main function to run the Streamlit application."""
    print("🚀 Starting Research Paper Review System")
    print("=" * 50)
    
    # Check dependencies
    print("📋 Checking dependencies...")
    if not check_dependencies():
        sys.exit(1)
    
    # Check Ollama
    print("🔧 Checking Ollama...")
    ollama_available = check_ollama()
    
    # Create directories
    print("📁 Creating directories...")
    create_directories()
    
    # Set environment variables
    os.environ['PYTHONPATH'] = str(src_path)
    
    print("\n🎯 Starting Streamlit application...")
    print("🌐 Open your browser and navigate to: http://localhost:8501")
    print("⏹️  Press Ctrl+C to stop the application")
    print("=" * 50)
    
    # Run Streamlit app
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", 
            "src/ui/streamlit_app.py",
            "--server.port", "8501",
            "--server.address", "localhost",
            "--browser.gatherUsageStats", "false"
        ], cwd=str(Path(__file__).parent))  # Set working directory to project root
    except KeyboardInterrupt:
        print("\n👋 Application stopped by user")
    except Exception as e:
        print(f"\n❌ Error running application: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()
