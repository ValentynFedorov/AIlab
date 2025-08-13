"""
AI Vision Sound Lab Backend
Multimodal AI system combining computer vision, audio analysis, and natural language processing
"""

__version__ = "1.0.0"
__author__ = "AI Vision Sound Lab Team"
__description__ = "A multimodal AI system for analyzing videos, audio, and text"

from .inference import get_pipeline, MultimodalInferencePipeline

__all__ = ["get_pipeline", "MultimodalInferencePipeline"]
