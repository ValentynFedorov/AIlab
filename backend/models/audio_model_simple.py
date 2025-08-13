"""
Simplified Audio Model without TensorFlow dependency for testing
"""

import numpy as np
import librosa
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
import io
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class AudioModelSimple:
    """Simplified audio model without TensorFlow for testing"""
    
    def __init__(self):
        """
        Initialize audio model
        """
        self.sample_rate = 16000  # Target sample rate
        
        # Mock AudioSet class names (simplified)
        self.class_names = [
            'Speech', 'Music', 'Ambient noise', 'Traffic noise', 'Animal sounds',
            'Machinery', 'Water sounds', 'Wind', 'Footsteps', 'Door sounds',
            'Car engine', 'Birds', 'Dogs', 'Cats', 'Laughter',
            'Applause', 'Rain', 'Thunder', 'Alarm', 'Phone ringing'
        ]
        
        logger.info(f"Initialized simplified audio model")
    
    def load_audio(self, audio_path: str) -> np.ndarray:
        """Load and preprocess audio file"""
        try:
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            return audio.astype(np.float32)
        except Exception as e:
            logger.error(f"Failed to load audio {audio_path}: {e}")
            raise
    
    def extract_audio_from_video(self, video_path: str) -> np.ndarray:
        """Extract audio track from video file"""
        try:
            audio, sr = librosa.load(video_path, sr=self.sample_rate)
            return audio.astype(np.float32)
        except Exception as e:
            logger.error(f"Failed to extract audio from video {video_path}: {e}")
            # Return silence if extraction fails
            return np.zeros(int(self.sample_rate * 5), dtype=np.float32)
    
    def create_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Create mel-spectrogram from audio"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=128,
            fmax=8000
        )
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        return mel_spec_db
    
    def visualize_spectrogram(self, audio: np.ndarray) -> Image.Image:
        """Create spectrogram visualization"""
        mel_spec = self.create_mel_spectrogram(audio)
        
        plt.figure(figsize=(12, 6))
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
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        image = Image.open(buf)
        plt.close()
        
        return image
    
    def classify_audio(self, audio: np.ndarray) -> Dict:
        """Mock audio classification using simple heuristics"""
        try:
            # Extract basic audio features
            rms_energy = librosa.feature.rms(y=audio)[0]
            spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)[0]
            zero_crossing_rate = librosa.feature.zero_crossing_rate(audio)[0]
            mfccs = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=13)
            
            # Simple heuristic-based classification
            avg_energy = np.mean(rms_energy)
            avg_centroid = np.mean(spectral_centroids)
            avg_zcr = np.mean(zero_crossing_rate)
            
            # Mock predictions based on audio characteristics
            predictions = []
            
            if avg_energy > 0.1:
                if avg_centroid > 3000:
                    predictions.append({'class_name': 'Music', 'score': 0.8, 'class_id': 1})
                elif avg_zcr > 0.1:
                    predictions.append({'class_name': 'Speech', 'score': 0.7, 'class_id': 0})
                else:
                    predictions.append({'class_name': 'Ambient noise', 'score': 0.6, 'class_id': 2})
            else:
                predictions.append({'class_name': 'Ambient noise', 'score': 0.5, 'class_id': 2})
            
            # Add some random predictions to make it interesting
            if len(audio) > self.sample_rate * 3:  # If audio is longer than 3 seconds
                predictions.append({'class_name': 'Traffic noise', 'score': 0.4, 'class_id': 3})
            
            # Create mock embeddings
            embeddings = np.mean(mfccs, axis=1)  # Use MFCC means as mock embeddings
            embeddings = np.pad(embeddings, (0, 1024 - len(embeddings)), 'constant')
            
            return {
                'predictions': predictions,
                'all_scores': [0.1] * len(self.class_names),  # Mock scores
                'embeddings': embeddings,
                'spectrogram': self.create_mel_spectrogram(audio)
            }
            
        except Exception as e:
            logger.error(f"Audio classification failed: {e}")
            # Return mock results
            return {
                'predictions': [{'class_name': 'Ambient noise', 'score': 0.5, 'class_id': 2}],
                'all_scores': [0.1] * len(self.class_names),
                'embeddings': np.zeros(1024),
                'spectrogram': np.zeros((128, 100))
            }
    
    def process_audio_file(self, audio_path: str) -> Dict:
        """Complete audio processing pipeline"""
        audio = self.load_audio(audio_path)
        classification_results = self.classify_audio(audio)
        spectrogram_image = self.visualize_spectrogram(audio)
        audio_features = self.get_audio_features(audio)
        
        return {
            'audio_length': len(audio) / self.sample_rate,
            'sample_rate': self.sample_rate,
            'classification': classification_results,
            'spectrogram_image': spectrogram_image,
            'features': audio_features
        }
    
    def process_video_audio(self, video_path: str) -> Dict:
        """Extract and process audio from video"""
        audio = self.extract_audio_from_video(video_path)
        classification_results = self.classify_audio(audio)
        spectrogram_image = self.visualize_spectrogram(audio)
        audio_features = self.get_audio_features(audio)
        
        return {
            'audio_length': len(audio) / self.sample_rate,
            'sample_rate': self.sample_rate,
            'classification': classification_results,
            'spectrogram_image': spectrogram_image,
            'features': audio_features
        }
    
    def get_audio_features(self, audio: np.ndarray) -> np.ndarray:
        """Extract audio features for multimodal fusion"""
        try:
            # Extract MFCC features
            mfccs = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=13)
            
            # Use statistics of MFCCs as features
            features = []
            features.extend(np.mean(mfccs, axis=1))  # Mean of each MFCC
            features.extend(np.std(mfccs, axis=1))   # Std of each MFCC
            
            # Add other audio features
            rms = librosa.feature.rms(y=audio)
            features.append(np.mean(rms))
            features.append(np.std(rms))
            
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate)
            features.append(np.mean(spectral_centroid))
            features.append(np.std(spectral_centroid))
            
            # Pad to 1024 dimensions to match YAMNet
            features = np.array(features)
            if len(features) < 1024:
                features = np.pad(features, (0, 1024 - len(features)), 'constant')
            else:
                features = features[:1024]
                
            return features.astype(np.float32)
            
        except Exception as e:
            logger.error(f"Feature extraction failed: {e}")
            return np.zeros(1024, dtype=np.float32)
    
    def get_dominant_sounds(self, audio: np.ndarray, threshold: float = 0.1) -> List[Dict]:
        """Get list of dominant sounds detected in audio"""
        classification_results = self.classify_audio(audio)
        
        dominant_sounds = []
        for pred in classification_results['predictions']:
            if pred['score'] >= threshold:
                dominant_sounds.append(pred)
                
        return dominant_sounds
