"""
Preprocessing utilities for multimodal data
"""

import cv2
import numpy as np
import librosa
from typing import Tuple, Optional, List, Dict, Union
import tempfile
import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class VideoPreprocessor:
    """Video preprocessing utilities"""
    
    def __init__(self, target_fps: int = 30, max_duration: float = 30.0):
        """
        Initialize video preprocessor
        
        Args:
            target_fps: Target FPS for video processing
            max_duration: Maximum video duration to process (seconds)
        """
        self.target_fps = target_fps
        self.max_duration = max_duration
    
    def extract_frames(self, video_path: str, max_frames: Optional[int] = None) -> List[np.ndarray]:
        """
        Extract frames from video
        
        Args:
            video_path: Path to video file
            max_frames: Maximum number of frames to extract
            
        Returns:
            List of frame arrays
        """
        try:
            cap = cv2.VideoCapture(video_path)
            
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = total_frames / fps if fps > 0 else 0
            
            logger.info(f"Video: {total_frames} frames, {fps:.2f} FPS, {duration:.2f}s")
            
            # Calculate frame sampling
            if max_frames is None:
                max_frames = min(total_frames, int(self.max_duration * self.target_fps))
            
            frame_step = max(1, total_frames // max_frames)
            
            frames = []
            frame_count = 0
            
            while cap.isOpened() and len(frames) < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                if frame_count % frame_step == 0:
                    # Resize frame if too large
                    if frame.shape[0] > 720:
                        scale_factor = 720 / frame.shape[0]
                        new_width = int(frame.shape[1] * scale_factor)
                        frame = cv2.resize(frame, (new_width, 720))
                    
                    frames.append(frame)
                    
                frame_count += 1
            
            cap.release()
            logger.info(f"Extracted {len(frames)} frames")
            return frames
            
        except Exception as e:
            logger.error(f"Frame extraction failed: {e}")
            return []
    
    def get_key_frames(self, frames: List[np.ndarray], num_key_frames: int = 5) -> List[np.ndarray]:
        """
        Extract key frames using scene change detection
        
        Args:
            frames: List of video frames
            num_key_frames: Number of key frames to extract
            
        Returns:
            List of key frames
        """
        if len(frames) <= num_key_frames:
            return frames
            
        try:
            # Calculate frame differences
            frame_diffs = []
            prev_gray = None
            
            for frame in frames:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                
                if prev_gray is not None:
                    diff = np.mean(cv2.absdiff(prev_gray, gray))
                    frame_diffs.append(diff)
                else:
                    frame_diffs.append(0)
                    
                prev_gray = gray
            
            # Find frames with highest differences (scene changes)
            key_frame_indices = np.argsort(frame_diffs)[-num_key_frames:]
            key_frame_indices = sorted(key_frame_indices)
            
            return [frames[i] for i in key_frame_indices]
            
        except Exception as e:
            logger.error(f"Key frame extraction failed: {e}")
            # Return evenly spaced frames as fallback
            step = len(frames) // num_key_frames
            return [frames[i * step] for i in range(num_key_frames)]
    
    def create_video_summary(self, frames: List[np.ndarray], output_path: str) -> bool:
        """
        Create a video summary from key frames
        
        Args:
            frames: List of frames
            output_path: Output video path
            
        Returns:
            Success flag
        """
        try:
            if not frames:
                return False
                
            height, width, _ = frames[0].shape
            
            # Create video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, 2.0, (width, height))
            
            # Write frames (each frame shown for 0.5 seconds)
            for frame in frames:
                out.write(frame)
            
            out.release()
            return True
            
        except Exception as e:
            logger.error(f"Video summary creation failed: {e}")
            return False


class AudioPreprocessor:
    """Audio preprocessing utilities"""
    
    def __init__(self, target_sr: int = 16000, max_duration: float = 30.0):
        """
        Initialize audio preprocessor
        
        Args:
            target_sr: Target sample rate
            max_duration: Maximum audio duration to process (seconds)
        """
        self.target_sr = target_sr
        self.max_duration = max_duration
    
    def load_and_preprocess_audio(self, audio_path: str) -> np.ndarray:
        """
        Load and preprocess audio file
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed audio array
        """
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=None)
            
            # Trim to maximum duration
            max_samples = int(self.max_duration * sr)
            if len(audio) > max_samples:
                audio = audio[:max_samples]
            
            # Resample if needed
            if sr != self.target_sr:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.target_sr)
            
            # Normalize audio
            audio = self.normalize_audio(audio)
            
            return audio.astype(np.float32)
            
        except Exception as e:
            logger.error(f"Audio preprocessing failed: {e}")
            return np.zeros(int(self.target_sr * self.max_duration), dtype=np.float32)
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """
        Normalize audio to [-1, 1] range
        
        Args:
            audio: Input audio array
            
        Returns:
            Normalized audio
        """
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            return audio / max_val
        return audio
    
    def apply_noise_reduction(self, audio: np.ndarray) -> np.ndarray:
        """
        Simple noise reduction using spectral subtraction
        
        Args:
            audio: Input audio array
            
        Returns:
            Denoised audio
        """
        try:
            # Estimate noise from first 0.5 seconds
            noise_duration = min(0.5 * self.target_sr, len(audio) // 4)
            noise_sample = audio[:int(noise_duration)]
            
            # Compute spectrograms
            audio_stft = librosa.stft(audio)
            noise_stft = librosa.stft(noise_sample)
            
            # Estimate noise power spectrum
            noise_power = np.mean(np.abs(noise_stft) ** 2, axis=1, keepdims=True)
            
            # Spectral subtraction
            audio_power = np.abs(audio_stft) ** 2
            enhanced_power = audio_power - 2 * noise_power
            enhanced_power = np.maximum(enhanced_power, 0.1 * audio_power)
            
            # Reconstruct phase
            phase = np.angle(audio_stft)
            enhanced_stft = np.sqrt(enhanced_power) * np.exp(1j * phase)
            
            # Convert back to time domain
            enhanced_audio = librosa.istft(enhanced_stft)
            
            return enhanced_audio
            
        except Exception as e:
            logger.warning(f"Noise reduction failed: {e}")
            return audio
    
    def extract_audio_segments(self, audio: np.ndarray, segment_duration: float = 3.0) -> List[np.ndarray]:
        """
        Extract audio segments for analysis
        
        Args:
            audio: Input audio array
            segment_duration: Duration of each segment (seconds)
            
        Returns:
            List of audio segments
        """
        segment_samples = int(segment_duration * self.target_sr)
        segments = []
        
        for i in range(0, len(audio), segment_samples):
            segment = audio[i:i + segment_samples]
            if len(segment) >= segment_samples // 2:  # Keep segments that are at least half the target length
                # Pad if necessary
                if len(segment) < segment_samples:
                    segment = np.pad(segment, (0, segment_samples - len(segment)))
                segments.append(segment)
        
        return segments


class TextPreprocessor:
    """Text preprocessing utilities"""
    
    def __init__(self, max_length: int = 512):
        """
        Initialize text preprocessor
        
        Args:
            max_length: Maximum text length
        """
        self.max_length = max_length
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
            
        # Basic cleaning
        text = text.strip()
        
        # Remove excessive whitespace
        text = ' '.join(text.split())
        
        # Truncate if too long
        if len(text) > self.max_length:
            text = text[:self.max_length]
        
        return text
    
    def extract_keywords_simple(self, text: str) -> List[str]:
        """
        Simple keyword extraction
        
        Args:
            text: Input text
            
        Returns:
            List of keywords
        """
        if not text:
            return []
            
        # Simple approach: remove stop words and short words
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 
                     'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
                     'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
                     'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those'}
        
        words = text.lower().split()
        keywords = [word for word in words if word not in stop_words and len(word) > 2]
        
        return keywords[:10]  # Return top 10 keywords


class MultimodalPreprocessor:
    """Combined preprocessor for all modalities"""
    
    def __init__(self,
                 target_fps: int = 30,
                 target_sr: int = 16000,
                 max_video_duration: float = 30.0,
                 max_audio_duration: float = 30.0,
                 max_text_length: int = 512):
        """
        Initialize multimodal preprocessor
        
        Args:
            target_fps: Target FPS for video processing
            target_sr: Target sample rate for audio
            max_video_duration: Maximum video duration
            max_audio_duration: Maximum audio duration
            max_text_length: Maximum text length
        """
        self.video_preprocessor = VideoPreprocessor(target_fps, max_video_duration)
        self.audio_preprocessor = AudioPreprocessor(target_sr, max_audio_duration)
        self.text_preprocessor = TextPreprocessor(max_text_length)
    
    def process_video_file(self, video_path: str) -> Dict:
        """
        Process video file: extract frames and audio
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with processed data
        """
        try:
            # Extract frames
            frames = self.video_preprocessor.extract_frames(video_path)
            key_frames = self.video_preprocessor.get_key_frames(frames)
            
            # Extract audio from video
            try:
                audio, sr = librosa.load(video_path, sr=self.audio_preprocessor.target_sr)
                audio = self.audio_preprocessor.normalize_audio(audio)
            except Exception as e:
                logger.warning(f"Could not extract audio from video: {e}")
                audio = np.zeros(int(self.audio_preprocessor.target_sr * 5))
            
            return {
                'frames': frames,
                'key_frames': key_frames,
                'audio': audio,
                'video_path': video_path,
                'num_frames': len(frames),
                'audio_duration': len(audio) / self.audio_preprocessor.target_sr
            }
            
        except Exception as e:
            logger.error(f"Video processing failed: {e}")
            return {
                'frames': [],
                'key_frames': [],
                'audio': np.zeros(int(self.audio_preprocessor.target_sr * 5)),
                'video_path': video_path,
                'num_frames': 0,
                'audio_duration': 5.0
            }
    
    def process_separate_files(self, video_path: str = None, 
                             audio_path: str = None, 
                             text: str = None) -> Dict:
        """
        Process separate video, audio, and text inputs
        
        Args:
            video_path: Path to video file (optional)
            audio_path: Path to audio file (optional)
            text: Text input (optional)
            
        Returns:
            Dictionary with processed data
        """
        result = {
            'frames': [],
            'key_frames': [],
            'audio': np.zeros(int(self.audio_preprocessor.target_sr * 5)),
            'text': "",
            'video_path': video_path,
            'audio_path': audio_path,
            'num_frames': 0,
            'audio_duration': 5.0
        }
        
        # Process video
        if video_path and os.path.exists(video_path):
            frames = self.video_preprocessor.extract_frames(video_path)
            key_frames = self.video_preprocessor.get_key_frames(frames)
            result['frames'] = frames
            result['key_frames'] = key_frames
            result['num_frames'] = len(frames)
        
        # Process audio
        if audio_path and os.path.exists(audio_path):
            audio = self.audio_preprocessor.load_and_preprocess_audio(audio_path)
            result['audio'] = audio
            result['audio_duration'] = len(audio) / self.audio_preprocessor.target_sr
        
        # Process text
        if text:
            cleaned_text = self.text_preprocessor.clean_text(text)
            result['text'] = cleaned_text
            
        return result
    
    def create_temp_files(self, data: Dict) -> Dict[str, str]:
        """
        Create temporary files for processed data
        
        Args:
            data: Processed data dictionary
            
        Returns:
            Dictionary with temporary file paths
        """
        temp_files = {}
        
        try:
            # Save key frames as images
            if data['key_frames']:
                temp_dir = tempfile.mkdtemp()
                frame_paths = []
                
                for i, frame in enumerate(data['key_frames']):
                    frame_path = os.path.join(temp_dir, f"frame_{i:03d}.jpg")
                    cv2.imwrite(frame_path, frame)
                    frame_paths.append(frame_path)
                
                temp_files['frame_dir'] = temp_dir
                temp_files['frame_paths'] = frame_paths
            
            # Save audio
            if np.any(data['audio']):
                audio_path = tempfile.mktemp(suffix='.wav')
                librosa.output.write_wav(audio_path, data['audio'], 
                                       self.audio_preprocessor.target_sr)
                temp_files['audio_path'] = audio_path
            
            # Save text
            if data['text']:
                text_path = tempfile.mktemp(suffix='.txt')
                with open(text_path, 'w', encoding='utf-8') as f:
                    f.write(data['text'])
                temp_files['text_path'] = text_path
                
        except Exception as e:
            logger.error(f"Temporary file creation failed: {e}")
            
        return temp_files
    
    def cleanup_temp_files(self, temp_files: Dict[str, str]):
        """
        Clean up temporary files
        
        Args:
            temp_files: Dictionary with temporary file paths
        """
        try:
            # Remove frame files
            if 'frame_paths' in temp_files:
                for path in temp_files['frame_paths']:
                    if os.path.exists(path):
                        os.remove(path)
                        
            if 'frame_dir' in temp_files:
                if os.path.exists(temp_files['frame_dir']):
                    os.rmdir(temp_files['frame_dir'])
            
            # Remove audio file
            if 'audio_path' in temp_files:
                if os.path.exists(temp_files['audio_path']):
                    os.remove(temp_files['audio_path'])
            
            # Remove text file
            if 'text_path' in temp_files:
                if os.path.exists(temp_files['text_path']):
                    os.remove(temp_files['text_path'])
                    
        except Exception as e:
            logger.warning(f"Cleanup failed: {e}")
