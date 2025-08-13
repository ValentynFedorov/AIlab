# AI Vision Sound Lab - Complete Tutorial

Welcome to the AI Vision Sound Lab! This comprehensive tutorial will guide you through setting up, using, and understanding this advanced multimodal AI system.

## 🌟 What is AI Vision Sound Lab?

AI Vision Sound Lab is a cutting-edge multimodal AI system that simultaneously analyzes:
- **Videos** 🎬 - Object detection and tracking using YOLOv8 + DeepSORT
- **Audio** 🔊 - Sound classification using YAMNet from Google 
- **Text** 📝 - Context understanding using BERT
- **Fusion** 🧠 - Combines all modalities using transformer-based attention

## 🚀 Quick Start Guide

### 1. Installation

```bash
# Clone or download the project
cd ai-vision-sound-lab

# Install dependencies
pip install -r requirements.txt

# Run setup
python setup.py

# Start the application
streamlit run frontend/app.py
```

### 2. First Run

1. Open your browser to `http://localhost:8501`
2. Upload a video file or use separate audio/video files
3. Optionally add text context
4. Click "Analyze" and watch the magic happen!

## 🔍 Understanding the Results

### Vision Analysis Tab
- **Object Detection**: See detected objects with confidence scores
- **Object Tracking**: Each object gets a unique tracking ID
- **Bounding Boxes**: Visual overlay on detected objects
- **Object Distribution**: Chart showing detected object types

### Audio Analysis Tab
- **Spectrogram**: Visual representation of audio frequencies
- **Sound Classification**: Top detected sounds with confidence scores
- **Audio Features**: Extracted features for multimodal fusion

### Text Analysis Tab
- **Text Processing**: Word count, character count
- **Keyword Extraction**: Important keywords from your text
- **Sentiment Analysis**: Positive/negative/neutral sentiment detection

### Fusion Tab
- **Scene Description**: AI-generated description combining all modalities
- **Attention Weights**: Shows which modality the AI focused on most
- **Multimodal Features**: Combined features from all inputs

### Explanation Tab
- **Decision Factors**: Key factors influencing the AI's decision
- **Modality Insights**: What each modality contributed
- **Confidence Scores**: How confident the AI is in its analysis

## 📊 Use Cases and Examples

### 1. Video Content Analysis
**Use Case**: Analyze YouTube videos, security footage, or personal videos
**Example**: Upload a street scene video
- **Vision**: Detects cars, people, traffic lights
- **Audio**: Identifies car engines, street noise, conversations
- **Text**: "Busy urban intersection during rush hour"
- **Result**: "The video shows multiple cars and people with engine sounds and street noise in a busy urban setting"

### 2. Educational Content
**Use Case**: Analyze educational videos or lectures
**Example**: Upload a nature documentary
- **Vision**: Animals, plants, landscapes
- **Audio**: Animal sounds, narration, ambient noise
- **Text**: "Wildlife documentary about African savanna"
- **Result**: Rich analysis of educational content with attention to different modalities

### 3. Social Media Content
**Use Case**: Understand social media posts with video/audio
**Example**: TikTok or Instagram content
- **Vision**: People, objects, activities
- **Audio**: Music, speech, effects
- **Text**: Caption or description
- **Result**: Comprehensive content understanding for moderation or recommendation

### 4. Security and Surveillance
**Use Case**: Analyze security footage for events
**Example**: Parking lot surveillance
- **Vision**: Vehicles, people, suspicious activities
- **Audio**: Alarms, breaking glass, shouting
- **Text**: "Security incident report"
- **Result**: Automated incident detection and description

## 🔧 Advanced Features

### Custom Model Configuration
You can customize the models used in `config.ini`:

```ini
[models]
yolo_model = "yolov8s.pt"  # Use larger model for better accuracy
bert_model = "bert-large-uncased"  # Use larger BERT model
device = "cuda"  # Force GPU usage

[processing]
max_video_duration = 60.0  # Process longer videos
confidence_threshold = 0.3  # Lower threshold for more detections
```

### Batch Processing
Process multiple files programmatically:

```python
from backend.inference import get_pipeline

pipeline = get_pipeline()

# Process multiple videos
video_paths = ["video1.mp4", "video2.mp4", "video3.mp4"]
results = []

for video_path in video_paths:
    result = pipeline.process_video_file(video_path, "Batch processing")
    results.append(result)
    print(f"Processed {video_path}")
```

### Real-time Processing
Process webcam feed in real-time:

```python
import cv2
from backend.inference import get_pipeline

pipeline = get_pipeline()
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if ret:
        # Process frame
        result = pipeline.process_webcam_frame(frame, "Live webcam")
        
        # Display results
        annotated = result['vision']['annotated_frame']
        cv2.imshow('AI Analysis', annotated)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
```

## 🎯 Tips for Best Results

### Video Tips
- **Resolution**: 720p or higher for better object detection
- **Duration**: Keep videos under 30 seconds for faster processing
- **Content**: Clear, well-lit scenes work best
- **Format**: MP4, AVI, MOV are preferred

### Audio Tips
- **Quality**: Clear audio without too much background noise
- **Length**: 5-30 seconds for optimal classification
- **Content**: Distinct sounds work better than mixed audio
- **Format**: WAV, MP3, FLAC are supported

### Text Tips
- **Length**: 10-100 words for best analysis
- **Content**: Descriptive context about the scene
- **Language**: English works best
- **Style**: Simple, clear descriptions

## 🚨 Troubleshooting

### Common Issues

#### 1. "Module not found" errors
```bash
# Solution: Install missing packages
pip install -r requirements.txt
python setup.py
```

#### 2. "CUDA out of memory" errors
```bash
# Solution: Use CPU or reduce batch size
# Edit config.ini:
device = "cpu"
```

#### 3. Slow processing
```bash
# Solutions:
# 1. Use smaller models (yolov8n.pt instead of yolov8l.pt)
# 2. Reduce video resolution
# 3. Process shorter clips
# 4. Use GPU if available
```

#### 4. Poor audio classification
```bash
# Solutions:
# 1. Ensure audio is clear and not too noisy
# 2. Try different audio formats (WAV preferred)
# 3. Check audio length (5-30 seconds optimal)
```

### Getting Help

1. **Check Logs**: Look in the `logs/` directory for detailed error messages
2. **Run Demo**: Use `python demo.py` to test system functionality
3. **System Info**: Check the sidebar in the web app for system status
4. **Documentation**: Refer to `README.md` for additional information

## 🧪 Testing and Validation

### Run the Demo Script
```bash
python demo.py
```

This will test all components and show you if everything is working correctly.

### Create Test Data
```python
# Create test video
import cv2
import numpy as np

# Create simple test video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('test_video.mp4', fourcc, 20.0, (640, 480))

for i in range(100):
    frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    cv2.rectangle(frame, (100, 100), (200, 200), (255, 255, 255), -1)
    out.write(frame)

out.release()
```

## 🔬 Understanding the AI Models

### YOLOv8 (Vision)
- **Purpose**: Real-time object detection
- **Classes**: 80 COCO classes (person, car, dog, etc.)
- **Speed**: Very fast inference (~30 FPS)
- **Accuracy**: High accuracy for common objects

### YAMNet (Audio)
- **Purpose**: Audio event classification
- **Classes**: 521 AudioSet classes
- **Training**: Trained on millions of YouTube videos
- **Features**: Produces rich audio embeddings

### BERT (Text)
- **Purpose**: Language understanding
- **Capabilities**: Context, sentiment, keywords
- **Size**: 110M parameters (base model)
- **Features**: 768-dimensional embeddings

### Fusion Transformer
- **Purpose**: Combine all modalities
- **Architecture**: Multi-head cross-attention
- **Features**: Learns relationships between modalities
- **Output**: Unified scene understanding

## 🎨 Customization and Extension

### Adding New Models
You can easily add new models by creating new classes in `backend/models/`:

```python
# backend/models/custom_model.py
class CustomModel:
    def __init__(self):
        # Initialize your model
        pass
    
    def process(self, input_data):
        # Process input and return results
        return results
```

### Custom Preprocessing
Extend preprocessing in `backend/utils/preprocessing.py`:

```python
class CustomPreprocessor(MultimodalPreprocessor):
    def custom_processing(self, data):
        # Your custom processing logic
        return processed_data
```

### New Visualizations
Add custom visualizations to the frontend:

```python
# In frontend/app.py
def display_custom_results(results):
    st.subheader("Custom Analysis")
    # Your custom visualization code
    fig = create_custom_plot(results)
    st.plotly_chart(fig)
```

## 📈 Performance Optimization

### Hardware Recommendations
- **CPU**: Modern multi-core processor (Intel i5/AMD Ryzen 5 or better)
- **RAM**: 8GB minimum, 16GB recommended
- **GPU**: NVIDIA GPU with 4GB+ VRAM for faster processing
- **Storage**: SSD recommended for faster I/O

### Software Optimization
- **GPU Acceleration**: Install CUDA and PyTorch with GPU support
- **Model Selection**: Use appropriate model sizes for your hardware
- **Batch Processing**: Process multiple files together when possible
- **Caching**: Models are cached after first load

## 🌐 Deployment Options

### Local Development
```bash
streamlit run frontend/app.py --server.port 8501
```

### Docker Deployment
```dockerfile
FROM python:3.9
COPY . /app
WORKDIR /app
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "frontend/app.py", "--server.address", "0.0.0.0"]
```

### Cloud Deployment
- **Streamlit Cloud**: Deploy directly to Streamlit's cloud platform
- **Heroku**: Use the provided Procfile for Heroku deployment
- **AWS/GCP**: Deploy on cloud instances with GPU support

## 🎉 Congratulations!

You've completed the AI Vision Sound Lab tutorial! You now have a powerful multimodal AI system at your fingertips. Experiment with different types of content and see how the AI understands and combines visual, audio, and textual information.

**Happy analyzing!** 🚀🤖

---

*For more information, check out the `README.md` file and explore the source code in the `backend/` directory.*
