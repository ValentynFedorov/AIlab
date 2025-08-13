# AI Vision Sound Lab

A multimodal AI system that combines computer vision, audio analysis, and natural language processing to analyze videos, audio, and text inputs simultaneously.

## Features

- **Video Analysis**: Object detection and tracking using YOLOv8 and DeepSORT
- **Audio Analysis**: Sound classification using YAMNet with mel-spectrogram visualization
- **Text Analysis**: Context understanding using BERT embeddings
- **Multimodal Fusion**: Cross-attention transformer for combining all modalities
- **Explainability**: Grad-CAM visualizations and attention maps
- **Interactive Web Interface**: Streamlit-based demo with real-time processing

## Project Structure

```
ai-vision-sound-lab/
├── backend/
│   ├── models/
│   │   ├── vision_model.py      # YOLOv8 + DeepSORT
│   │   ├── audio_model.py       # YAMNet audio classifier
│   │   ├── text_model.py        # BERT text encoder
│   │   └── fusion_model.py      # Multimodal fusion
│   ├── utils/
│   │   ├── preprocessing.py     # Data preprocessing
│   │   ├── explainability.py    # Grad-CAM and attention maps
│   │   └── helpers.py           # Utility functions
│   ├── api/
│   │   └── main.py             # FastAPI backend
│   └── inference.py            # Main inference pipeline
├── frontend/
│   └── app.py                  # Streamlit frontend
├── weights/                    # Pre-trained model weights
├── examples/                   # Example videos and audio
├── requirements.txt
└── setup.py
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd ai-vision-sound-lab
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Download pre-trained weights:
```bash
python setup.py
```

## Usage

### Web Interface (Recommended)
```bash
streamlit run frontend/app.py
```

### API Server
```bash
uvicorn backend.api.main:app --reload
```

## Demo Examples

The system can analyze:
- Street scenes with cars and pedestrians
- Indoor activities with speech and music
- Nature scenes with wildlife sounds
- And much more!

## Technical Details

- **Vision**: YOLOv8 for object detection, DeepSORT for tracking
- **Audio**: YAMNet for sound classification, librosa for preprocessing
- **Text**: BERT for text embedding and context understanding
- **Fusion**: Multi-head cross-attention transformer
- **Framework**: PyTorch, Streamlit, FastAPI

## License

MIT License
