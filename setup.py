"""
Setup script for AI Vision Sound Lab
Downloads pre-trained models and sets up the environment
"""

import os
import sys
import urllib.request
import zipfile
from pathlib import Path
import subprocess
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def download_file(url: str, filename: str) -> bool:
    """Download a file from URL"""
    try:
        logger.info(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        logger.info(f"Downloaded {filename}")
        return True
    except Exception as e:
        logger.error(f"Failed to download {filename}: {e}")
        return False


def create_directories():
    """Create necessary directories"""
    directories = [
        "weights",
        "examples",
        "logs",
        "temp"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        logger.info(f"Created directory: {directory}")


def download_example_files():
    """Download example files for testing"""
    examples_dir = Path("examples")
    
    # Create a simple test image
    try:
        import cv2
        import numpy as np
        
        # Create a test image with some shapes
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.rectangle(test_image, (100, 100), (200, 200), (255, 0, 0), -1)
        cv2.circle(test_image, (400, 300), 50, (0, 255, 0), -1)
        cv2.putText(test_image, "Test Scene", (250, 400), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        cv2.imwrite(str(examples_dir / "test_image.jpg"), test_image)
        logger.info("Created test image")
        
    except ImportError:
        logger.warning("OpenCV not available, skipping test image creation")
    
    # Create example text file
    example_text = """
This is an example text for testing the AI Vision Sound Lab system.
The system combines computer vision, audio analysis, and natural language processing.
It can analyze videos to detect objects, classify sounds, and understand textual context.
This multimodal approach provides rich insights into multimedia content.
"""
    
    with open(examples_dir / "example_text.txt", "w") as f:
        f.write(example_text.strip())
    logger.info("Created example text file")


def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        "torch",
        "torchvision",
        "transformers",
        "ultralytics",
        "librosa",
        "opencv-python",
        "streamlit",
        "plotly",
        "matplotlib",
        "pandas",
        "pillow",
        "numpy"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            logger.info(f"✅ {package} is installed")
        except ImportError:
            missing_packages.append(package)
            logger.warning(f"❌ {package} is missing")
    
    if missing_packages:
        logger.error(f"Missing packages: {', '.join(missing_packages)}")
        logger.info("Install missing packages with:")
        logger.info(f"pip install {' '.join(missing_packages)}")
        return False
    
    return True


def download_models():
    """Download pre-trained model weights"""
    weights_dir = Path("weights")
    
    # YOLOv8 will be downloaded automatically by ultralytics
    logger.info("YOLOv8 models will be downloaded automatically when first used")
    
    # BERT models will be downloaded automatically by transformers
    logger.info("BERT models will be downloaded automatically when first used")
    
    # YAMNet model will be downloaded automatically by TensorFlow Hub
    logger.info("YAMNet model will be downloaded automatically when first used")
    
    # Create a model info file
    model_info = """
# Pre-trained Models Used in AI Vision Sound Lab

## Vision Models
- **YOLOv8n**: Ultralytics YOLOv8 nano model for object detection
  - Downloaded automatically by ultralytics package
  - Used for real-time object detection and tracking

## Audio Models  
- **YAMNet**: Google's YAMNet model for audio classification
  - Downloaded automatically from TensorFlow Hub
  - Trained on AudioSet dataset (521 classes)

## Text Models
- **BERT**: Bidirectional Encoder Representations from Transformers
  - Downloaded automatically by transformers package
  - Used for text encoding and understanding

## Fusion Model
- **Custom Transformer**: Multi-head cross-attention transformer
  - Implemented from scratch for multimodal fusion
  - Combines features from all three modalities

All models will be downloaded automatically on first use.
Ensure you have sufficient disk space and internet connection.
"""
    
    with open(weights_dir / "MODEL_INFO.md", "w") as f:
        f.write(model_info)
    
    logger.info("Created model information file")


def create_config_files():
    """Create configuration files"""
    
    # Main config
    config_content = """
# AI Vision Sound Lab Configuration

[models]
yolo_model = "yolov8n.pt"
bert_model = "bert-base-uncased"
device = "auto"  # auto, cpu, cuda

[processing]
max_video_duration = 30.0
max_audio_duration = 30.0
target_fps = 30
target_sample_rate = 16000
max_text_length = 512

[inference]
confidence_threshold = 0.5
nms_threshold = 0.4
batch_size = 1

[display]
max_display_frames = 5
max_display_objects = 10
max_display_sounds = 10
"""
    
    with open("config.ini", "w") as f:
        f.write(config_content.strip())
    
    logger.info("Created configuration file")


def create_run_scripts():
    """Create convenient run scripts"""
    
    # Streamlit run script
    streamlit_script = """#!/bin/bash
# Run the AI Vision Sound Lab Streamlit app

echo "Starting AI Vision Sound Lab..."
echo "Navigate to http://localhost:8501 in your browser"
echo ""

streamlit run frontend/app.py --server.port 8501 --server.address localhost
"""
    
    with open("run_streamlit.sh", "w") as f:
        f.write(streamlit_script)
    
    # Windows batch file
    batch_script = """@echo off
echo Starting AI Vision Sound Lab...
echo Navigate to http://localhost:8501 in your browser
echo.

streamlit run frontend/app.py --server.port 8501 --server.address localhost
pause
"""
    
    with open("run_streamlit.bat", "w") as f:
        f.write(batch_script)
    
    # Make shell script executable
    try:
        os.chmod("run_streamlit.sh", 0o755)
    except:
        pass
    
    logger.info("Created run scripts")


def main():
    """Main setup function"""
    logger.info("Setting up AI Vision Sound Lab...")
    
    # Check Python version
    if sys.version_info < (3, 8):
        logger.error("Python 3.8 or higher is required")
        sys.exit(1)
    
    # Create directories
    create_directories()
    
    # Check dependencies
    if not check_dependencies():
        logger.error("Please install missing dependencies and run setup again")
        sys.exit(1)
    
    # Download models info
    download_models()
    
    # Create example files
    download_example_files()
    
    # Create config files
    create_config_files()
    
    # Create run scripts
    create_run_scripts()
    
    logger.info("Setup completed successfully!")
    logger.info("")
    logger.info("🚀 To start the application:")
    logger.info("   Linux/Mac: ./run_streamlit.sh")
    logger.info("   Windows:   run_streamlit.bat")
    logger.info("   Manual:    streamlit run frontend/app.py")
    logger.info("")
    logger.info("🌐 The app will be available at: http://localhost:8501")
    logger.info("")
    logger.info("📁 Example files are available in the 'examples' directory")
    logger.info("📖 Check README.md for detailed usage instructions")


if __name__ == "__main__":
    main()
