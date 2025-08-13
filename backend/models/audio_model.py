"""
Audio Model: YAMNet for sound classification with mel-spectrogram visualization
"""

# Suppress TensorFlow warnings before importing TF modules
from ..utils.tf_warnings_suppressor import suppress_tf_warnings
suppress_tf_warnings()

import numpy as np
import librosa
import tensorflow as tf
import tensorflow_hub as hub
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import io
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class AudioModel:
    """Audio model using YAMNet for sound classification"""
    
    def __init__(self, model_url: str = 'https://tfhub.dev/google/yamnet/1'):
        """
        Initialize audio model
        
        Args:
            model_url: TensorFlow Hub URL for YAMNet model
        """
        self.model_url = model_url
        self.sample_rate = 16000  # YAMNet expects 16kHz audio
        
        # Load YAMNet model
        try:
            self.model = hub.load(model_url)
            logger.info(f"Loaded YAMNet model from: {model_url}")
        except Exception as e:
            logger.error(f"Failed to load YAMNet model: {e}")
            raise
            
        # Load class labels
        self.class_names = self._load_class_names()
        
    def _load_class_names(self) -> List[str]:
        """Load AudioSet class names"""
        try:
            # YAMNet uses AudioSet ontology
            class_map_path = tf.keras.utils.get_file(
                'yamnet_class_map.csv',
                'https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv'
            )
            
            class_names = []
            with open(class_map_path) as f:
                for line in f:
                    parts = line.strip().split(',')
                    if len(parts) >= 3:
                        class_names.append(parts[2].strip('"'))
            
            return class_names
        except Exception as e:
            logger.warning(f"Could not load class names: {e}")
            # Return generic class names if loading fails
            return [f"class_{i}" for i in range(521)]  # YAMNet has 521 classes
    
    def load_audio(self, audio_path: str) -> np.ndarray:
        """
        Load and preprocess audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Audio waveform resampled to 16kHz
        """
        try:
            # Load audio file
            audio, sr = librosa.load(audio_path, sr=None)
            
            # Resample to 16kHz if needed
            if sr != self.sample_rate:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
                
            return audio.astype(np.float32)
        except Exception as e:
            logger.error(f"Failed to load audio {audio_path}: {e}")
            raise
    
    def extract_audio_from_video(self, video_path: str) -> np.ndarray:
        """
        Extract audio track from video file
        
        Args:
            video_path: Path to video file
            
        Returns:
            Audio waveform
        """
        try:
            # Use librosa to extract audio from video
            audio, sr = librosa.load(video_path, sr=self.sample_rate)
            return audio.astype(np.float32)
        except Exception as e:
            logger.error(f"Failed to extract audio from video {video_path}: {e}")
            raise
    
    def create_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Create mel-spectrogram from audio
        
        Args:
            audio: Audio waveform
            
        Returns:
            Mel-spectrogram
        """
        # Compute mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=128,
            fmax=8000
        )
        
        # Convert to dB scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        return mel_spec_db
    
    def visualize_spectrogram(self, audio: np.ndarray) -> Image.Image:
        """
        Create spectrogram visualization
        
        Args:
            audio: Audio waveform
            
        Returns:
            PIL Image of spectrogram
        """
        mel_spec = self.create_mel_spectrogram(audio)
        
        # Create figure
        plt.figure(figsize=(12, 6))
        
        # Plot spectrogram
        librosa.display.specshow(
            mel_spec,
            sr=self.sample_rate,
            x_axis='time',
            y_axis='mel',
            fmax=8000,
            cmap='viridis'
        )
        
        plt.colorbar(format='%+2.0f dB')
        plt.title('Mel-frequency Spectrogram')
        plt.tight_layout()
        
        # Convert to PIL Image
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        image = Image.open(buf)
        plt.close()
        
        return image
    
    def classify_audio(self, audio: np.ndarray) -> Dict:
        """
        Classify audio using YAMNet
        
        Args:
            audio: Audio waveform
            
        Returns:
            Dictionary with predictions and scores
        """
        try:
            # Run YAMNet inference
            scores, embeddings, spectrogram = self.model(audio)
            
            # Get predictions
            scores_np = scores.numpy()
            mean_scores = np.mean(scores_np, axis=0)
            
            # Get top predictions
            top_indices = np.argsort(mean_scores)[-10:][::-1]  # Top 10
            
            predictions = []
            for i in top_indices:
                predictions.append({
                    'class_name': self.class_names[i],
                    'score': float(mean_scores[i]),
                    'class_id': int(i)
                })
            
            return {
                'predictions': predictions,
                'all_scores': mean_scores.tolist(),
                'embeddings': embeddings.numpy(),
                'spectrogram': spectrogram.numpy()
            }
            
        except Exception as e:
            logger.error(f"Audio classification failed: {e}")
            raise
    
    def process_audio_file(self, audio_path: str) -> Dict:
        """
        Complete audio processing pipeline
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Dictionary with all results
        """
        # Load audio
        audio = self.load_audio(audio_path)
        
        # Classify audio
        classification_results = self.classify_audio(audio)
        
        # Create spectrogram
        spectrogram_image = self.visualize_spectrogram(audio)
        
        # Get audio features for fusion
        audio_features = self.get_audio_features(audio)
        
        return {
            'audio_length': len(audio) / self.sample_rate,
            'sample_rate': self.sample_rate,
            'classification': classification_results,
            'spectrogram_image': spectrogram_image,
            'features': audio_features
        }
    
    def process_video_audio(self, video_path: str) -> Dict:
        """
        Extract and process audio from video
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with all results
        """
        # Extract audio from video
        audio = self.extract_audio_from_video(video_path)
        
        # Classify audio
        classification_results = self.classify_audio(audio)
        
        # Create spectrogram
        spectrogram_image = self.visualize_spectrogram(audio)
        
        # Get audio features for fusion
        audio_features = self.get_audio_features(audio)
        
        return {
            'audio_length': len(audio) / self.sample_rate,
            'sample_rate': self.sample_rate,
            'classification': classification_results,
            'spectrogram_image': spectrogram_image,
            'features': audio_features
        }
    
    def get_audio_features(self, audio: np.ndarray) -> np.ndarray:
        """
        Extract audio features for multimodal fusion
        
        Args:
            audio: Audio waveform
            
        Returns:
            Feature vector
        """
        try:
            # Get YAMNet embeddings
            scores, embeddings, spectrogram = self.model(audio)
            
            # Use mean of embeddings as features
            mean_embeddings = np.mean(embeddings.numpy(), axis=0)
            
            return mean_embeddings
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            # Return zeros if feature extraction fails
            return np.zeros(1024)  # YAMNet embedding size
    
    def create_audio_saliency_map(self, audio: np.ndarray, target_class: int = None) -> np.ndarray:
        """
        Create saliency map showing which parts of audio contributed to classification
        
        Args:
            audio: Audio waveform
            target_class: Target class for saliency (if None, uses top prediction)
            
        Returns:
            Saliency map
        """
        try:
            with tf.GradientTape() as tape:
                audio_tensor = tf.constant(audio)
                tape.watch(audio_tensor)
                
                scores, _, _ = self.model(audio_tensor)
                
                if target_class is None:
                    # Use top prediction
                    mean_scores = tf.reduce_mean(scores, axis=0)
                    target_class = tf.argmax(mean_scores)
                
                # Get gradients
                target_score = tf.reduce_mean(scores[:, target_class])
                
            gradients = tape.gradient(target_score, audio_tensor)
            saliency = tf.abs(gradients).numpy()
            
            return saliency
            
        except Exception as e:
            logger.error(f"Saliency map creation failed: {e}")
            return np.zeros_like(audio)
    
    def get_dominant_sounds(self, audio: np.ndarray, threshold: float = 0.1) -> List[Dict]:
        """
        Get list of dominant sounds detected in audio
        
        Args:
            audio: Audio waveform
            threshold: Minimum score threshold
            
        Returns:
            List of dominant sound classes
        """
        classification_results = self.classify_audio(audio)
        
        dominant_sounds = []
        for pred in classification_results['predictions']:
            if pred['score'] >= threshold:
                dominant_sounds.append(pred)
                
        return dominant_sounds
