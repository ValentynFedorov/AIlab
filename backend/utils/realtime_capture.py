"""
Real-time webcam and audio capture for live multimodal analysis
"""

import cv2
import numpy as np
import threading
import time
import queue
from typing import Optional, Callable, Dict, Any
import logging

try:
    import pyaudio
    import wave
    PYAUDIO_AVAILABLE = True
except ImportError:
    pyaudio = None
    PYAUDIO_AVAILABLE = False

logger = logging.getLogger(__name__)


class RealtimeCapture:
    """Real-time webcam and audio capture system"""
    
    def __init__(self,
                 video_device: int = 0,
                 audio_sample_rate: int = 16000,
                 audio_channels: int = 1,
                 audio_chunk_size: int = 1024,
                 video_fps: int = 30,
                 video_width: int = 640,
                 video_height: int = 480):
        """
        Initialize real-time capture system
        
        Args:
            video_device: Camera device index (usually 0)
            audio_sample_rate: Audio sample rate in Hz
            audio_channels: Number of audio channels
            audio_chunk_size: Audio buffer chunk size
            video_fps: Target video frame rate
            video_width: Video frame width
            video_height: Video frame height
        """
        self.video_device = video_device
        self.audio_sample_rate = audio_sample_rate
        self.audio_channels = audio_channels
        self.audio_chunk_size = audio_chunk_size
        self.video_fps = video_fps
        self.video_width = video_width
        self.video_height = video_height
        
        # Capture objects
        self.video_capture = None
        self.audio_stream = None
        self.pyaudio_instance = None
        
        # Threading
        self.video_thread = None
        self.audio_thread = None
        self.running = False
        
        # Data queues
        self.video_queue = queue.Queue(maxsize=10)
        self.audio_queue = queue.Queue(maxsize=50)
        
        # Callbacks
        self.frame_callback = None
        self.audio_callback = None
        
        # Audio buffer for accumulating samples
        self.audio_buffer = []
        self.buffer_duration = 3.0  # seconds of audio to buffer
        self.buffer_max_samples = int(self.buffer_duration * self.audio_sample_rate)
        
    def initialize_video(self) -> bool:
        """Initialize video capture"""
        try:
            self.video_capture = cv2.VideoCapture(self.video_device)
            if not self.video_capture.isOpened():
                logger.error(f"Could not open video device {self.video_device}")
                return False
                
            # Set video properties
            self.video_capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.video_width)
            self.video_capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.video_height)
            self.video_capture.set(cv2.CAP_PROP_FPS, self.video_fps)
            
            logger.info(f"Video capture initialized: {self.video_width}x{self.video_height} @ {self.video_fps} FPS")
            return True
            
        except Exception as e:
            logger.error(f"Video initialization failed: {e}")
            return False
    
    def initialize_audio(self) -> bool:
        """Initialize audio capture"""
        if not PYAUDIO_AVAILABLE:
            logger.warning("PyAudio not available. Audio capture disabled.")
            return False
            
        try:
            self.pyaudio_instance = pyaudio.PyAudio()
            
            # Find default input device
            default_device = self.pyaudio_instance.get_default_input_device_info()
            logger.info(f"Using audio input device: {default_device['name']}")
            
            # Open audio stream
            self.audio_stream = self.pyaudio_instance.open(
                format=pyaudio.paInt16,
                channels=self.audio_channels,
                rate=self.audio_sample_rate,
                input=True,
                frames_per_buffer=self.audio_chunk_size,
                stream_callback=self._audio_stream_callback
            )
            
            logger.info(f"Audio capture initialized: {self.audio_sample_rate} Hz, {self.audio_channels} channels")
            return True
            
        except Exception as e:
            logger.error(f"Audio initialization failed: {e}")
            return False
    
    def _audio_stream_callback(self, in_data, frame_count, time_info, status):
        """PyAudio stream callback"""
        if status:
            logger.warning(f"Audio stream status: {status}")
            
        try:
            # Convert bytes to numpy array
            audio_data = np.frombuffer(in_data, dtype=np.int16)
            
            # Convert to float32 and normalize
            audio_data = audio_data.astype(np.float32) / 32768.0
            
            # Add to buffer
            self.audio_buffer.extend(audio_data)
            
            # Keep buffer size manageable
            if len(self.audio_buffer) > self.buffer_max_samples:
                self.audio_buffer = self.audio_buffer[-self.buffer_max_samples:]
            
            # Put in queue for processing
            if not self.audio_queue.full():
                self.audio_queue.put(audio_data.copy())
            
        except Exception as e:
            logger.error(f"Audio callback error: {e}")
            
        return (None, pyaudio.paContinue)
    
    def _video_capture_thread(self):
        """Video capture thread function"""
        frame_interval = 1.0 / self.video_fps
        last_frame_time = 0
        
        while self.running:
            try:
                current_time = time.time()
                
                # Maintain frame rate
                if current_time - last_frame_time < frame_interval:
                    time.sleep(0.001)  # Small sleep to prevent busy waiting
                    continue
                
                ret, frame = self.video_capture.read()
                if not ret:
                    logger.warning("Failed to read video frame")
                    continue
                
                # Add timestamp
                timestamp = time.time()
                
                # Put frame in queue
                if not self.video_queue.full():
                    self.video_queue.put((frame, timestamp))
                else:
                    # Remove oldest frame if queue is full
                    try:
                        self.video_queue.get_nowait()
                        self.video_queue.put((frame, timestamp))
                    except queue.Empty:
                        pass
                
                # Call frame callback if set
                if self.frame_callback:
                    self.frame_callback(frame, timestamp)
                
                last_frame_time = current_time
                
            except Exception as e:
                logger.error(f"Video capture thread error: {e}")
                time.sleep(0.1)
    
    def start_capture(self, 
                     frame_callback: Optional[Callable] = None,
                     audio_callback: Optional[Callable] = None) -> bool:
        """
        Start real-time capture
        
        Args:
            frame_callback: Optional callback for each video frame
            audio_callback: Optional callback for audio data
            
        Returns:
            True if capture started successfully
        """
        if self.running:
            logger.warning("Capture already running")
            return True
            
        self.frame_callback = frame_callback
        self.audio_callback = audio_callback
        
        # Initialize video
        if not self.initialize_video():
            return False
        
        # Initialize audio (optional)
        audio_initialized = self.initialize_audio()
        if not audio_initialized:
            logger.warning("Audio initialization failed, continuing with video only")
        
        # Start capture
        self.running = True
        
        # Start video thread
        self.video_thread = threading.Thread(target=self._video_capture_thread, daemon=True)
        self.video_thread.start()
        
        # Start audio stream if available
        if self.audio_stream:
            self.audio_stream.start_stream()
        
        logger.info("Real-time capture started")
        return True
    
    def stop_capture(self):
        """Stop real-time capture"""
        if not self.running:
            return
            
        self.running = False
        
        # Stop video thread
        if self.video_thread:
            self.video_thread.join(timeout=1.0)
        
        # Stop audio stream
        if self.audio_stream:
            self.audio_stream.stop_stream()
            self.audio_stream.close()
        
        if self.pyaudio_instance:
            self.pyaudio_instance.terminate()
        
        # Release video capture
        if self.video_capture:
            self.video_capture.release()
        
        logger.info("Real-time capture stopped")
    
    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Get the latest video frame"""
        try:
            frame, timestamp = self.video_queue.get_nowait()
            return frame
        except queue.Empty:
            return None
    
    def get_audio_buffer(self, duration: float = 3.0) -> np.ndarray:
        """
        Get recent audio data
        
        Args:
            duration: Duration in seconds
            
        Returns:
            Audio data as numpy array
        """
        num_samples = int(duration * self.audio_sample_rate)
        
        if len(self.audio_buffer) >= num_samples:
            return np.array(self.audio_buffer[-num_samples:], dtype=np.float32)
        else:
            # Pad with zeros if not enough data
            audio_data = np.array(self.audio_buffer, dtype=np.float32)
            padding = np.zeros(num_samples - len(audio_data), dtype=np.float32)
            return np.concatenate([padding, audio_data])
    
    def is_running(self) -> bool:
        """Check if capture is running"""
        return self.running
    
    def get_stats(self) -> Dict[str, Any]:
        """Get capture statistics"""
        return {
            'running': self.running,
            'video_queue_size': self.video_queue.qsize(),
            'audio_queue_size': self.audio_queue.qsize(),
            'audio_buffer_size': len(self.audio_buffer),
            'audio_buffer_duration': len(self.audio_buffer) / self.audio_sample_rate if self.audio_buffer else 0
        }


def install_pyaudio_instructions():
    """Return instructions for installing PyAudio"""
    return """
    To enable real-time audio capture, install PyAudio:
    
    Windows:
        pip install pyaudio
    
    Or if that fails, try:
        pip install pipwin
        pipwin install pyaudio
    
    Linux:
        sudo apt-get install portaudio19-dev
        pip install pyaudio
    
    macOS:
        brew install portaudio
        pip install pyaudio
    """
