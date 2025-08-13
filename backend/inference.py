"""
Main inference pipeline for multimodal AI system
"""

# Suppress warnings before importing heavy libraries
from .utils.tf_warnings_suppressor import suppress_tf_warnings
suppress_tf_warnings()

import os
import logging
from typing import Dict, List, Optional, Any, Union
import numpy as np
from pathlib import Path

# Import model components
from .models.vision_model import VisionModel
try:
    from .models.audio_model import AudioModel
except ImportError:
    from .models.audio_model_simple import AudioModelSimple as AudioModel
    print("Using simplified audio model (TensorFlow not available)")
from .models.text_model import TextModel
from .models.fusion_model import MultimodalFusionModel
from .utils.preprocessing import MultimodalPreprocessor
from .utils.explainability import MultimodalExplainer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultimodalInferencePipeline:
    """Main inference pipeline for the AI Vision Sound Lab"""
    
    def __init__(self, 
                 yolo_model_path: str = "yolov8n.pt",
                 bert_model_name: str = "bert-base-uncased",
                 device: str = None):
        """
        Initialize the multimodal inference pipeline
        
        Args:
            yolo_model_path: Path to YOLOv8 model
            bert_model_name: BERT model name
            device: Device to run models on
        """
        self.device = device
        
        # Initialize preprocessor
        self.preprocessor = MultimodalPreprocessor()
        
        # Initialize models
        logger.info("Initializing models...")
        
        try:
            # Vision model
            self.vision_model = VisionModel(yolo_model_path=yolo_model_path)
            logger.info("Vision model initialized")
            
            # Audio model
            self.audio_model = AudioModel()
            logger.info("Audio model initialized")
            
            # Text model
            self.text_model = TextModel(model_name=bert_model_name, device=device)
            logger.info("Text model initialized")
            
            # Fusion model
            self.fusion_model = MultimodalFusionModel(device=device)
            logger.info("Fusion model initialized")
            
            # Explainer
            self.explainer = MultimodalExplainer()
            logger.info("Explainer initialized")
            
        except Exception as e:
            logger.error(f"Model initialization failed: {e}")
            raise
    
    def process_video_file(self, video_path: str, text_context: str = "") -> Dict:
        """
        Process a video file with optional text context
        
        Args:
            video_path: Path to video file
            text_context: Optional text context
            
        Returns:
            Complete analysis results
        """
        try:
            logger.info(f"Processing video: {video_path}")
            
            # Preprocess video (extract frames and audio)
            preprocessed_data = self.preprocessor.process_video_file(video_path)
            
            # Initialize results
            results = {
                'video_path': video_path,
                'text_context': text_context,
                'preprocessed_data': preprocessed_data
            }
            
            # Process vision (use first few key frames)
            if preprocessed_data['key_frames']:
                vision_results = self._process_vision_frames(preprocessed_data['key_frames'])
                results['vision'] = vision_results
            else:
                results['vision'] = {'tracked_objects': [], 'annotated_frames': []}
            
            # Process audio
            if np.any(preprocessed_data['audio']):
                audio_results = self.audio_model.process_video_audio(video_path)
                results['audio'] = audio_results
            else:
                results['audio'] = {'classification': {'predictions': []}}
            
            # Process text
            text_results = self.text_model.process_text_context(text_context)
            results['text'] = text_results
            
            # Multimodal fusion
            fusion_results = self._perform_fusion(results)
            results['fusion'] = fusion_results
            
            # Generate explanations
            explanation = self.explainer.create_explanation_summary(
                results['vision'], results['audio'], results['text'], results['fusion']
            )
            results['explanation'] = explanation
            
            logger.info("Video processing completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Video processing failed: {e}")
            return self._create_error_result(str(e))
    
    def process_separate_inputs(self, 
                              video_path: str = None,
                              audio_path: str = None,
                              text_context: str = "") -> Dict:
        """
        Process separate video, audio, and text inputs
        
        Args:
            video_path: Path to video file
            audio_path: Path to audio file
            text_context: Text context
            
        Returns:
            Complete analysis results
        """
        try:
            logger.info("Processing separate inputs")
            
            # Preprocess inputs
            preprocessed_data = self.preprocessor.process_separate_files(
                video_path=video_path,
                audio_path=audio_path,
                text=text_context
            )
            
            # Initialize results
            results = {
                'video_path': video_path,
                'audio_path': audio_path,
                'text_context': text_context,
                'preprocessed_data': preprocessed_data
            }
            
            # Process vision
            if video_path and preprocessed_data['key_frames']:
                vision_results = self._process_vision_frames(preprocessed_data['key_frames'])
                results['vision'] = vision_results
            else:
                results['vision'] = {'tracked_objects': [], 'annotated_frames': []}
            
            # Process audio
            if audio_path:
                audio_results = self.audio_model.process_audio_file(audio_path)
                results['audio'] = audio_results
            elif video_path:
                try:
                    audio_results = self.audio_model.process_video_audio(video_path)
                    results['audio'] = audio_results
                except:
                    results['audio'] = {'classification': {'predictions': []}}
            else:
                results['audio'] = {'classification': {'predictions': []}}
            
            # Process text
            text_results = self.text_model.process_text_context(text_context)
            results['text'] = text_results
            
            # Multimodal fusion
            fusion_results = self._perform_fusion(results)
            results['fusion'] = fusion_results
            
            # Generate explanations
            explanation = self.explainer.create_explanation_summary(
                results['vision'], results['audio'], results['text'], results['fusion']
            )
            results['explanation'] = explanation
            
            logger.info("Separate inputs processing completed successfully")
            return results
            
        except Exception as e:
            logger.error(f"Separate inputs processing failed: {e}")
            return self._create_error_result(str(e))
    
    def _process_vision_frames(self, frames: List[np.ndarray]) -> Dict:
        """Process video frames for object detection and tracking"""
        try:
            # Process each frame
            all_tracked_objects = []
            annotated_frames = []
            
            for i, frame in enumerate(frames[:5]):  # Process max 5 key frames
                tracked_objects, annotated_frame = self.vision_model.process_frame(frame)
                all_tracked_objects.extend(tracked_objects)
                annotated_frames.append(annotated_frame)
            
            # Get visual features from first frame
            if frames:
                visual_features = self.vision_model.get_visual_features(frames[0])
            else:
                visual_features = np.zeros(len(self.vision_model.class_names))
            
            return {
                'tracked_objects': all_tracked_objects,
                'annotated_frames': annotated_frames,
                'visual_features': visual_features,
                'num_frames_processed': len(annotated_frames)
            }
            
        except Exception as e:
            logger.error(f"Vision processing failed: {e}")
            return {
                'tracked_objects': [],
                'annotated_frames': [],
                'visual_features': np.zeros(80),  # YOLO classes
                'num_frames_processed': 0
            }
    
    def _perform_fusion(self, results: Dict) -> Dict:
        """Perform multimodal fusion"""
        try:
            # Extract features
            vision_features = results['vision'].get('visual_features', np.zeros(80))
            audio_features = results['audio'].get('features', np.zeros(1024))
            text_features = results['text'].get('features', np.zeros(768))
            
            # Ensure correct dimensions
            if len(vision_features) != 80:
                vision_features = np.zeros(80)
            if len(audio_features) != 1024:
                audio_features = np.zeros(1024)
            if len(text_features) != 768:
                text_features = np.zeros(768)
            
            # Perform fusion
            fusion_results = self.fusion_model.fuse_features(
                vision_features, audio_features, text_features
            )
            
            # Generate scene description
            scene_description = self.fusion_model.generate_scene_description(
                results['vision'], results['audio'], results.get('text_context', '')
            )
            fusion_results['scene_description'] = scene_description
            
            # Get attention visualization
            attention_viz = self.fusion_model.get_attention_visualization(fusion_results)
            fusion_results['attention_visualization'] = attention_viz
            
            return fusion_results
            
        except Exception as e:
            logger.error(f"Fusion failed: {e}")
            return {
                'fused_features': np.zeros(512),
                'scene_description': "Unable to generate scene description due to processing error.",
                'attention_visualization': {'modalities': ['Vision', 'Audio', 'Text'], 'weights': [0.33, 0.33, 0.34]},
                'modality_contributions': {'vision': np.zeros(512), 'audio': np.zeros(512), 'text': np.zeros(512)}
            }
    
    def _create_error_result(self, error_message: str) -> Dict:
        """Create error result structure"""
        return {
            'error': error_message,
            'vision': {'tracked_objects': [], 'annotated_frames': []},
            'audio': {'classification': {'predictions': []}},
            'text': {'text': '', 'features': np.zeros(768), 'keywords': []},
            'fusion': {
                'scene_description': f"Error occurred during processing: {error_message}",
                'attention_visualization': {'modalities': ['Vision', 'Audio', 'Text'], 'weights': [0.33, 0.33, 0.34]}
            },
            'explanation': {'error': error_message}
        }
    
    def get_system_info(self) -> Dict:
        """Get system information and model status"""
        return {
            'models_loaded': {
                'vision': self.vision_model is not None,
                'audio': self.audio_model is not None,
                'text': self.text_model is not None,
                'fusion': self.fusion_model is not None
            },
            'device': str(self.device) if self.device else 'auto',
            'vision_classes': len(self.vision_model.class_names) if self.vision_model else 0,
            'audio_classes': len(self.audio_model.class_names) if self.audio_model else 0,
            'text_model': self.text_model.model_name if self.text_model else 'none'
        }
    
    def process_webcam_frame(self, frame: np.ndarray, text_context: str = "") -> Dict:
        """
        Process a single webcam frame for real-time analysis
        
        Args:
            frame: Webcam frame
            text_context: Optional text context
            
        Returns:
            Analysis results for single frame
        """
        try:
            # Process vision
            tracked_objects, annotated_frame = self.vision_model.process_frame(frame)
            visual_features = self.vision_model.get_visual_features(frame)
            
            vision_results = {
                'tracked_objects': tracked_objects,
                'annotated_frame': annotated_frame,
                'visual_features': visual_features
            }
            
            # For real-time processing, skip audio and use simple text processing
            audio_results = {'classification': {'predictions': []}, 'features': np.zeros(1024)}
            text_results = self.text_model.process_text_context(text_context)
            
            # Simple fusion for real-time
            fusion_results = self._perform_fusion({
                'vision': vision_results,
                'audio': audio_results,
                'text': text_results,
                'text_context': text_context
            })
            
            return {
                'vision': vision_results,
                'audio': audio_results,
                'text': text_results,
                'fusion': fusion_results,
                'timestamp': np.datetime64('now').astype(str)
            }
            
        except Exception as e:
            logger.error(f"Webcam frame processing failed: {e}")
            return self._create_error_result(str(e))


# Global pipeline instance
_pipeline = None

def get_pipeline(yolo_model_path: str = "yolov8n.pt", 
                bert_model_name: str = "bert-base-uncased",
                device: str = None) -> MultimodalInferencePipeline:
    """
    Get or create global pipeline instance
    
    Args:
        yolo_model_path: Path to YOLOv8 model
        bert_model_name: BERT model name
        device: Device to run on
        
    Returns:
        Pipeline instance
    """
    global _pipeline
    
    if _pipeline is None:
        _pipeline = MultimodalInferencePipeline(
            yolo_model_path=yolo_model_path,
            bert_model_name=bert_model_name,
            device=device
        )
    
    return _pipeline
