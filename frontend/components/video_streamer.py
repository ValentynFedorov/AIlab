"""
Real-time video streaming component for high FPS display
"""

import cv2
import numpy as np
import streamlit as st
import threading
import time
import queue
from typing import Optional
import base64
from io import BytesIO
from PIL import Image


class HighFPSVideoStreamer:
    """High FPS video streaming component for Streamlit"""
    
    def __init__(self, target_fps: int = 30):
        """
        Initialize the video streamer
        
        Args:
            target_fps: Target frames per second for display
        """
        self.target_fps = target_fps
        self.frame_interval = 1.0 / target_fps
        self.running = False
        self.current_frame = None
        self.frame_queue = queue.Queue(maxsize=5)
        self.update_thread = None
        self.last_frame_time = 0
        
    def start_streaming(self, realtime_capture, container_placeholder):
        """
        Start the high FPS video streaming
        
        Args:
            realtime_capture: The RealtimeCapture instance
            container_placeholder: Streamlit container for video display
        """
        self.realtime_capture = realtime_capture
        self.container_placeholder = container_placeholder
        self.running = True
        
        # Start the frame update thread
        self.update_thread = threading.Thread(target=self._frame_update_loop, daemon=True)
        self.update_thread.start()
        
    def stop_streaming(self):
        """Stop the video streaming"""
        self.running = False
        if self.update_thread:
            self.update_thread.join(timeout=1.0)
    
    def _frame_update_loop(self):
        """Main loop for updating frames at high FPS"""
        while self.running:
            try:
                current_time = time.time()
                
                # Check if it's time for the next frame
                if current_time - self.last_frame_time >= self.frame_interval:
                    # Get latest frame from capture
                    if self.realtime_capture:
                        frame = self.realtime_capture.get_latest_frame()
                        if frame is not None:
                            # Convert BGR to RGB
                            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            
                            # Store the frame
                            self.current_frame = frame_rgb
                            
                            # Add to queue for display (non-blocking)
                            try:
                                self.frame_queue.put_nowait((frame_rgb, current_time))
                            except queue.Full:
                                # If queue is full, remove old frame and add new one
                                try:
                                    self.frame_queue.get_nowait()
                                    self.frame_queue.put_nowait((frame_rgb, current_time))
                                except queue.Empty:
                                    pass
                    
                    self.last_frame_time = current_time
                
                # Small sleep to prevent excessive CPU usage
                time.sleep(0.001)  # 1ms sleep
                
            except Exception as e:
                print(f"Frame update loop error: {e}")
                time.sleep(0.01)
    
    def get_current_frame(self) -> Optional[np.ndarray]:
        """Get the current frame"""
        return self.current_frame
    
    def display_stream(self):
        """Display the video stream in the container"""
        try:
            # Get the latest frame from queue
            frame_data = None
            try:
                while not self.frame_queue.empty():
                    frame_data = self.frame_queue.get_nowait()
            except queue.Empty:
                pass
            
            if frame_data:
                frame_rgb, timestamp = frame_data
                
                # Display frame with timestamp
                with self.container_placeholder.container():
                    fps_text = f"🎥 Live Stream @ {self.target_fps} FPS - {time.strftime('%H:%M:%S', time.localtime(timestamp))}"
                    st.image(frame_rgb, caption=fps_text, use_container_width=True)
                    
                    # Show streaming stats
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Target FPS", self.target_fps)
                    with col2:
                        st.metric("Queue Size", self.frame_queue.qsize())
                    with col3:
                        status = "🟢 Streaming" if self.running else "🔴 Stopped"
                        st.metric("Status", status)
                        
        except Exception as e:
            st.error(f"Display error: {e}")


def create_video_stream_component(realtime_capture, fps: int = 30) -> HighFPSVideoStreamer:
    """
    Create and return a video streaming component
    
    Args:
        realtime_capture: RealtimeCapture instance
        fps: Target frames per second
        
    Returns:
        HighFPSVideoStreamer instance
    """
    return HighFPSVideoStreamer(target_fps=fps)
