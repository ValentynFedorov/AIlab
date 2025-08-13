"""
Streamlit Frontend for AI Vision Sound Lab
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
import sys
import time
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd

# Add backend to path
sys.path.append(str(Path(__file__).parent.parent))

try:
    from backend.inference import get_pipeline
except ImportError:
    st.error("Backend modules not found. Please ensure the backend is properly installed.")
    st.stop()

# Configure page
st.set_page_config(
    page_title="AI Vision Sound Lab",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1e3a8a;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .section-header {
        font-size: 1.5rem;
        color: #1e40af;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 2px solid #3b82f6;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .success-box {
        background: #d1fae5;
        border: 1px solid #10b981;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .error-box {
        background: #fee2e2;
        border: 1px solid #ef4444;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_pipeline():
    """Load the multimodal pipeline (cached)"""
    try:
        pipeline = get_pipeline()
        return pipeline, None
    except Exception as e:
        return None, str(e)


def display_vision_results(vision_results):
    """Display vision analysis results"""
    st.markdown('<div class="section-header">🔍 Vision Analysis</div>', unsafe_allow_html=True)
    
    # Display annotated frames
    if vision_results.get('annotated_frames'):
        st.subheader("Detected Objects")
        
        # Display frames in columns
        num_frames = len(vision_results['annotated_frames'])
        if num_frames > 0:
            cols = st.columns(min(num_frames, 3))
            for i, frame in enumerate(vision_results['annotated_frames'][:3]):
                with cols[i % 3]:
                    # Convert BGR to RGB for display
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    st.image(frame_rgb, caption=f"Frame {i+1}", use_container_width=True)
    
    # Display detected objects summary
    if vision_results.get('tracked_objects'):
        st.subheader("Object Detection Summary")
        
        objects_data = []
        for obj in vision_results['tracked_objects']:
            objects_data.append({
                'Object': obj['class_name'],
                'Track ID': obj.get('track_id', 'N/A'),
                'Confidence': f"{obj['confidence']:.2f}" if obj['confidence'] else 'N/A'
            })
        
        if objects_data:
            df = pd.DataFrame(objects_data)
            st.dataframe(df, use_container_width=True)
            
            # Object distribution chart
            object_counts = df['Object'].value_counts()
            fig = px.bar(
                x=object_counts.index,
                y=object_counts.values,
                title="Detected Objects Distribution",
                labels={'x': 'Object Type', 'y': 'Count'}
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No objects detected in the video frames.")


def display_audio_results(audio_results):
    """Display audio analysis results"""
    st.markdown('<div class="section-header">🔊 Audio Analysis</div>', unsafe_allow_html=True)
    
    # Display spectrogram
    if audio_results.get('spectrogram_image'):
        st.subheader("Audio Spectrogram")
        st.image(audio_results['spectrogram_image'], caption="Mel-frequency Spectrogram", use_container_width=True)
    
    # Display classification results
    if audio_results.get('classification', {}).get('predictions'):
        st.subheader("Sound Classification")
        
        predictions = audio_results['classification']['predictions'][:10]  # Top 10
        
        # Create DataFrame for predictions
        pred_data = []
        for pred in predictions:
            pred_data.append({
                'Sound Class': pred['class_name'],
                'Confidence': pred['score'],
                'Confidence %': f"{pred['score']*100:.1f}%"
            })
        
        df = pd.DataFrame(pred_data)
        st.dataframe(df, use_container_width=True)
        
        # Sound classification chart
        fig = px.bar(
            df.head(5),  # Top 5
            x='Confidence',
            y='Sound Class',
            orientation='h',
            title="Top Sound Classifications",
            color='Confidence',
            color_continuous_scale='viridis'
        )
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No audio classification results available.")


def display_text_results(text_results):
    """Display text analysis results"""
    st.markdown('<div class="section-header">📝 Text Analysis</div>', unsafe_allow_html=True)
    
    if text_results.get('text'):
        st.subheader("Input Text")
        st.write(f"**Text:** {text_results['text']}")
        st.write(f"**Word Count:** {text_results.get('word_count', 0)}")
        st.write(f"**Character Count:** {text_results.get('char_count', 0)}")
        
        # Keywords
        if text_results.get('keywords'):
            st.subheader("Extracted Keywords")
            keywords = text_results['keywords']
            st.write(", ".join(keywords))
        
        # Sentiment Analysis
        sentiment_info = text_results.get('sentiment', {})
        if sentiment_info:
            st.subheader("Sentiment Analysis")
            sentiment = sentiment_info.get('sentiment', 'neutral')
            confidence = sentiment_info.get('confidence', 0)
            
            # Color code sentiment
            if sentiment == 'positive':
                color = '#10b981'
            elif sentiment == 'negative':
                color = '#ef4444'
            else:
                color = '#6b7280'
            
            st.markdown(f"""
            <div style="background: {color}; color: white; padding: 1rem; border-radius: 5px; text-align: center;">
                <h3>Sentiment: {sentiment.title()}</h3>
                <p>Confidence: {confidence:.2f}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No text context provided.")


def display_fusion_results(fusion_results):
    """Display multimodal fusion results"""
    st.markdown('<div class="section-header">🧠 Multimodal Fusion</div>', unsafe_allow_html=True)
    
    # Scene Description
    if fusion_results.get('scene_description'):
        st.subheader("Generated Scene Description")
        st.markdown(f"""
        <div class="success-box">
            <h4>🎬 Scene Analysis</h4>
            <p>{fusion_results['scene_description']}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Attention Visualization
    if fusion_results.get('attention_visualization'):
        st.subheader("Modality Attention Weights")
        
        attention_viz = fusion_results['attention_visualization']
        modalities = attention_viz.get('modalities', ['Vision', 'Audio', 'Text'])
        weights = attention_viz.get('weights', [0.33, 0.33, 0.34])
        
        # Create pie chart for attention
        fig = px.pie(
            values=weights,
            names=modalities,
            title="Model Attention Distribution",
            color_discrete_sequence=['#ff6b6b', '#4ecdc4', '#45b7d1']
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig, use_container_width=True)
        
        # Bar chart for detailed view
        fig_bar = px.bar(
            x=modalities,
            y=weights,
            title="Modality Importance Scores",
            color=weights,
            color_continuous_scale='viridis'
        )
        fig_bar.update_layout(
            xaxis_title="Modality",
            yaxis_title="Attention Weight",
            showlegend=False
        )
        st.plotly_chart(fig_bar, use_container_width=True)


def display_explanation(explanation):
    """Display AI explanations"""
    st.markdown('<div class="section-header">💡 AI Explanation</div>', unsafe_allow_html=True)
    
    if 'error' in explanation:
        st.error(f"Explanation generation failed: {explanation['error']}")
        return
    
    # Overall confidence
    overall_confidence = explanation.get('overall_confidence', 0)
    st.metric("Overall Confidence", f"{overall_confidence:.2%}")
    
    # Decision factors
    decision_factors = explanation.get('decision_factors', [])
    if decision_factors:
        st.subheader("Key Decision Factors")
        for i, factor in enumerate(decision_factors, 1):
            st.write(f"{i}. {factor}")
    
    # Modality-specific explanations
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Vision Insights")
        vision_exp = explanation.get('vision', {})
        detected_objects = vision_exp.get('detected_objects', [])
        if detected_objects:
            for obj in detected_objects[:3]:
                st.write(f"• {obj}")
        else:
            st.write("No significant visual elements")
    
    with col2:
        st.subheader("Audio Insights")
        audio_exp = explanation.get('audio', {})
        dominant_sounds = audio_exp.get('dominant_sounds', [])
        if dominant_sounds:
            for sound in dominant_sounds[:3]:
                st.write(f"• {sound}")
        else:
            st.write("No significant audio elements")
    
    with col3:
        st.subheader("Text Insights")
        text_exp = explanation.get('text', {})
        keywords = text_exp.get('keywords', [])
        if keywords:
            for keyword in keywords[:3]:
                st.write(f"• {keyword}")
        else:
            st.write("No text context provided")


def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown('<div class="main-header">🤖 AI Vision Sound Lab</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align: center; margin-bottom: 2rem; color: #6b7280;">
        A multimodal AI system combining computer vision, audio analysis, and natural language processing
    </div>
    """, unsafe_allow_html=True)
    
    # Load pipeline
    with st.spinner("Loading AI models..."):
        pipeline, error = load_pipeline()
    
    if pipeline is None:
        st.error(f"Failed to load AI pipeline: {error}")
        st.stop()
    
    # Sidebar
    st.sidebar.title("🎛️ Control Panel")
    
    # Processing mode selection
    mode = st.sidebar.radio(
        "Select Processing Mode:",
        ["📹 Video Analysis", "🎵 Separate Files", "📸 Real-time Webcam"],
        index=0
    )
    
    # Main content area
    if mode == "📹 Video Analysis":
        st.header("Video Analysis Mode")
        st.write("Upload a video file for complete multimodal analysis.")
        
        # File upload
        uploaded_video = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv'],
            help="Supported formats: MP4, AVI, MOV, MKV, FLV, WMV"
        )
        
        # Text context input
        text_context = st.text_area(
            "Optional Text Context",
            placeholder="Provide additional context about the video (e.g., 'This is a street scene with traffic')",
            height=100
        )
        
        if uploaded_video is not None:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_video.read())
                video_path = tmp_file.name
            
            try:
                # Process video
                with st.spinner("Processing video... This may take a few moments."):
                    results = pipeline.process_video_file(video_path, text_context)
                
                if 'error' in results:
                    st.error(f"Processing failed: {results['error']}")
                else:
                    st.success("Video processing completed!")
                    
                    # Display results in tabs
                    tab1, tab2, tab3, tab4, tab5 = st.tabs([
                        "🔍 Vision", "🔊 Audio", "📝 Text", "🧠 Fusion", "💡 Explanation"
                    ])
                    
                    with tab1:
                        display_vision_results(results['vision'])
                    
                    with tab2:
                        display_audio_results(results['audio'])
                    
                    with tab3:
                        display_text_results(results['text'])
                    
                    with tab4:
                        display_fusion_results(results['fusion'])
                    
                    with tab5:
                        display_explanation(results['explanation'])
            
            finally:
                # Clean up temporary file
                if os.path.exists(video_path):
                    os.unlink(video_path)
    
    elif mode == "🎵 Separate Files":
        st.header("Separate Files Analysis Mode")
        st.write("Upload separate video, audio, and/or text inputs for analysis.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Video upload
            uploaded_video = st.file_uploader(
                "Video File (Optional)",
                type=['mp4', 'avi', 'mov', 'mkv'],
                help="Upload a video file for visual analysis"
            )
            
            # Audio upload
            uploaded_audio = st.file_uploader(
                "Audio File (Optional)",
                type=['wav', 'mp3', 'flac', 'ogg', 'm4a'],
                help="Upload an audio file for sound analysis"
            )
        
        with col2:
            # Text input
            text_context = st.text_area(
                "Text Context (Optional)",
                placeholder="Enter text context for analysis...",
                height=200
            )
        
        if st.button("🚀 Analyze Inputs", type="primary"):
            video_path = None
            audio_path = None
            
            # Handle file uploads
            try:
                if uploaded_video:
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                        tmp_file.write(uploaded_video.read())
                        video_path = tmp_file.name
                
                if uploaded_audio:
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                        tmp_file.write(uploaded_audio.read())
                        audio_path = tmp_file.name
                
                # Process inputs
                with st.spinner("Processing inputs..."):
                    results = pipeline.process_separate_inputs(
                        video_path=video_path,
                        audio_path=audio_path,
                        text_context=text_context
                    )
                
                if 'error' in results:
                    st.error(f"Processing failed: {results['error']}")
                else:
                    st.success("Processing completed!")
                    
                    # Display results
                    tab1, tab2, tab3, tab4, tab5 = st.tabs([
                        "🔍 Vision", "🔊 Audio", "📝 Text", "🧠 Fusion", "💡 Explanation"
                    ])
                    
                    with tab1:
                        display_vision_results(results['vision'])
                    
                    with tab2:
                        display_audio_results(results['audio'])
                    
                    with tab3:
                        display_text_results(results['text'])
                    
                    with tab4:
                        display_fusion_results(results['fusion'])
                    
                    with tab5:
                        display_explanation(results['explanation'])
            
            finally:
                # Clean up temporary files
                for path in [video_path, audio_path]:
                    if path and os.path.exists(path):
                        os.unlink(path)
    
    else:  # Real-time Webcam
        st.header("Real-time Webcam Analysis")
        st.write("Enable your webcam for real-time multimodal analysis.")
        
        # Import real-time capture
        try:
            from backend.utils.realtime_capture import RealtimeCapture, PYAUDIO_AVAILABLE
            realtime_available = True
        except ImportError:
            realtime_available = False
            st.error("Real-time capture not available. Check backend installation.")
        
        if realtime_available:
            # Text context for webcam
            webcam_text = st.text_input(
                "Context for webcam feed",
                placeholder="Describe what you're showing to the camera..."
            )
            
            # Camera settings
            col1, col2 = st.columns(2)
            with col1:
                camera_device = st.selectbox("Camera Device", [0, 1, 2], index=0, help="Camera device index (usually 0 for default camera)")
                video_width = st.selectbox("Video Width", [320, 640, 1280], index=1)
            
            with col2:
                video_height = st.selectbox("Video Height", [240, 480, 720], index=1) 
                video_fps = st.selectbox("Frame Rate (FPS)", [15, 30, 60], index=1)
            
            # Audio settings
            st.subheader("Audio Settings")
            if PYAUDIO_AVAILABLE:
                enable_audio = st.checkbox("Enable Real-time Audio Capture", value=True)
                if enable_audio:
                    audio_duration = st.slider("Audio Buffer Duration (seconds)", 1.0, 10.0, 3.0, 0.5)
            else:
                enable_audio = False
                st.warning("⚠️ PyAudio not available. Audio capture disabled.")
                st.info("To enable audio: pip install pyaudio")
            
            # Control buttons
            col1, col2, col3 = st.columns([1, 1, 2])
            with col1:
                start_capture = st.button("🎬 Start Capture", type="primary")
            with col2:
                stop_capture = st.button("⏹️ Stop", type="secondary")
            with col3:
                process_now = st.button("🧠 Analyze Current Frame", disabled=True)
            
            # Initialize session state for real-time capture
            if 'realtime_capture' not in st.session_state:
                st.session_state.realtime_capture = None
                st.session_state.capture_running = False
            
            # Handle start capture
            if start_capture:
                try:
                    # Stop existing capture if any
                    if st.session_state.realtime_capture:
                        st.session_state.realtime_capture.stop_capture()
                    
                    # Create new capture instance
                    st.session_state.realtime_capture = RealtimeCapture(
                        video_device=camera_device,
                        video_width=video_width,
                        video_height=video_height,
                        video_fps=video_fps,
                        audio_sample_rate=16000 if enable_audio else None
                    )
                    
                    # Start capture
                    success = st.session_state.realtime_capture.start_capture()
                    if success:
                        st.session_state.capture_running = True
                        st.success("✅ Real-time capture started!")
                    else:
                        st.error("❌ Failed to start capture. Check camera permissions.")
                        
                except Exception as e:
                    st.error(f"❌ Capture initialization failed: {str(e)}")
            
            # Handle stop capture
            if stop_capture and st.session_state.realtime_capture:
                st.session_state.realtime_capture.stop_capture()
                st.session_state.capture_running = False
                st.session_state.realtime_capture = None
                st.success("⏹️ Capture stopped")
            
            # Real-time display
            if st.session_state.capture_running and st.session_state.realtime_capture:
                st.subheader("📹 High-FPS Live Feed")
                
                # Video streaming controls
                col1, col2, col3, col4 = st.columns([2, 1, 1, 1])
                with col1:
                    stream_enabled = st.checkbox("🎥 Enable Live Stream", value=True, key="enable_live_stream")
                with col2:
                    target_fps = st.selectbox("Target FPS", [15, 30, 50, 60], index=2, key="target_fps_select")
                with col3:
                    manual_refresh = st.button("🔄 Refresh", key="manual_refresh_video")
                with col4:
                    ai_analysis = st.button("🤖 AI Analysis", type="primary", key="ai_analysis_button")
                
                # Initialize video streaming session state
                if 'video_streaming' not in st.session_state:
                    st.session_state.video_streaming = False
                    st.session_state.last_stream_update = 0
                    st.session_state.frame_counter = 0
                
                # Calculate frame interval for target FPS
                frame_interval = 1.0 / target_fps
                current_time = time.time()
                
                # Continuous streaming logic
                if stream_enabled:
                    # Check if it's time for the next frame update
                    if (current_time - st.session_state.last_stream_update) >= frame_interval:
                        st.session_state.last_stream_update = current_time
                        st.session_state.frame_counter += 1
                        # Trigger rerun for next frame
                        time.sleep(0.005)  # Small delay to prevent overwhelming the system
                        st.rerun()
                
                # Always try to get and display the latest frame
                latest_frame = st.session_state.realtime_capture.get_latest_frame()
                
                if latest_frame is not None:
                    # Convert BGR to RGB
                    frame_rgb = cv2.cvtColor(latest_frame, cv2.COLOR_BGR2RGB)
                    
                    # Display the high-FPS video feed
                    st.subheader(f"🎥 Live Stream @ {target_fps} FPS")
                    
                    # Create video container
                    video_placeholder = st.empty()
                    with video_placeholder.container():
                        # Calculate actual FPS based on frame counter and time
                        if st.session_state.frame_counter > 0 and current_time > 0:
                            runtime = current_time - st.session_state.get('stream_start_time', current_time)
                            actual_fps = st.session_state.frame_counter / max(runtime, 1)
                        else:
                            actual_fps = 0
                            if 'stream_start_time' not in st.session_state:
                                st.session_state.stream_start_time = current_time
                        
                        # Display frame with real-time info
                        caption = f"📹 Frame #{st.session_state.frame_counter} | Target: {target_fps} FPS | Actual: {actual_fps:.1f} FPS | {time.strftime('%H:%M:%S.%f')[:-3]}"
                        st.image(frame_rgb, caption=caption, use_container_width=True)
                    
                    # Show streaming status
                    status_col1, status_col2, status_col3 = st.columns(3)
                    with status_col1:
                        if stream_enabled:
                            st.success(f"🟢 Streaming at {target_fps} FPS")
                        else:
                            st.info("⏸️ Stream paused")
                    
                    with status_col2:
                        st.metric("🖼️ Frames Displayed", st.session_state.frame_counter)
                    
                    with status_col3:
                        try:
                            stats = st.session_state.realtime_capture.get_stats()
                            queue_size = stats.get('video_queue_size', 0)
                            st.metric("📹 Video Buffer", f"{queue_size} frames")
                        except:
                            st.metric("📹 Video Buffer", "N/A")
                    
                    # AI Analysis section
                    if manual_refresh or ai_analysis:
                        with st.spinner("Running AI analysis on current frame..."):
                            try:
                                result = pipeline.process_webcam_frame(latest_frame, webcam_text)
                                
                                # Display AI-processed frame
                                if 'vision' in result and 'annotated_frame' in result['vision']:
                                    st.subheader("🤖 AI Analysis Result")
                                    annotated_frame = result['vision']['annotated_frame']
                                    annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                                    st.image(annotated_frame_rgb, caption="AI-Annotated Frame with Object Detection", use_container_width=True)
                                
                                # Display detection results
                                if 'vision' in result and 'tracked_objects' in result['vision']:
                                    objects = result['vision']['tracked_objects']
                                    if objects:
                                        st.subheader("🔍 Detected Objects")
                                        for obj in objects:
                                            confidence_pct = f"{obj['confidence']*100:.1f}%"
                                            confidence_bar = "█" * int(obj['confidence'] * 20)
                                            st.write(f"• **{obj['class_name']}** - {confidence_pct} {confidence_bar}")
                                    else:
                                        st.info("No objects detected in this frame")
                                
                                # Display AI scene description
                                if 'fusion' in result and 'scene_description' in result['fusion']:
                                    st.subheader("🧠 AI Scene Description")
                                    st.write(result['fusion']['scene_description'])
                                    
                            except Exception as e:
                                st.error(f"AI processing error: {str(e)}")
                                st.write("Showing raw camera feed instead.")
                        
                else:
                    st.warning("⚠️ No frame available from camera. Check camera connection.")
                    if stream_enabled:
                        time.sleep(0.1)
                        st.rerun()
                
                # Display capture statistics
                try:
                    stats = st.session_state.realtime_capture.get_stats()
                    st.subheader("📊 Capture Statistics")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("📹 Video Frames", stats.get('video_queue_size', 0))
                    with col2:
                        st.metric("🔊 Audio Chunks", stats.get('audio_queue_size', 0))
                    with col3:
                        st.metric("⏱️ Audio Buffer", f"{stats.get('audio_buffer_duration', 0):.1f}s")
                    with col4:
                        status = "🟢 Active" if stats.get('running', False) else "🔴 Stopped"
                        st.metric("Status", status)
                        
                except Exception as e:
                    st.error(f"Could not get capture stats: {str(e)}")
                
                # Manual analysis button
                if st.button("🧠 Analyze Current Scene", key="analyze_scene"):
                    latest_frame = st.session_state.realtime_capture.get_latest_frame()
                    
                    if latest_frame is not None:
                        with st.spinner("Analyzing current scene..."):
                            # Get audio data if available
                            if enable_audio:
                                audio_data = st.session_state.realtime_capture.get_audio_buffer(audio_duration)
                            else:
                                audio_data = None
                            
                            # Process with full pipeline
                            result = pipeline.process_webcam_frame(latest_frame, webcam_text)
                            
                            # Display detailed results in tabs
                            tab1, tab2, tab3 = st.tabs(["🔍 Vision", "🔊 Audio", "🧠 Fusion"])
                            
                            with tab1:
                                if 'vision' in result:
                                    display_vision_results(result['vision'])
                            
                            with tab2:
                                if enable_audio and audio_data is not None:
                                    # Process audio through our audio model
                                    try:
                                        audio_result = pipeline.audio_model.classify_audio(audio_data)
                                        audio_formatted = {
                                            'classification': audio_result,
                                            'spectrogram_image': pipeline.audio_model.visualize_spectrogram(audio_data)
                                        }
                                        display_audio_results(audio_formatted)
                                    except Exception as e:
                                        st.error(f"Audio processing error: {str(e)}")
                                else:
                                    st.info("Audio analysis not available")
                            
                            with tab3:
                                if 'fusion' in result:
                                    display_fusion_results(result['fusion'])
                    else:
                        st.warning("No frame available for analysis")
                
                # Instructions
                st.info("""
                **Real-time Analysis Instructions:**
                - Click "🔄 Refresh" to update the live feed and see real-time detections
                - Click "🧠 Analyze Current Scene" for detailed multimodal analysis
                - The AI will detect objects, analyze sounds (if audio enabled), and generate scene descriptions
                - Use the text context field to provide additional context about what you're showing
                """)
            
            elif st.session_state.capture_running:
                st.warning("⚠️ Capture is running but no data available. Check camera permissions.")
            
            else:
                st.info("""
                **Getting Started with Real-time Analysis:**
                1. Adjust camera and audio settings above
                2. Add optional text context
                3. Click "🎬 Start Capture" to begin
                4. Click "🔄 Refresh" to see live AI analysis
                
                **Requirements:**
                - Working webcam
                - Microphone (optional, for audio analysis)
                - Camera permissions for your browser/system
                """)
        
        else:
            st.error("Real-time capture module not available. Please check the backend installation.")
    
    # System Info Sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔧 System Status")
    
    try:
        system_info = pipeline.get_system_info()
        
        for model_name, status in system_info['models_loaded'].items():
            status_icon = "✅" if status else "❌"
            st.sidebar.write(f"{status_icon} {model_name.title()} Model")
        
        st.sidebar.write(f"🖥️ Device: {system_info['device']}")
        
    except Exception as e:
        st.sidebar.error(f"Could not get system info: {e}")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #6b7280; padding: 2rem;">
        <p>🤖 AI Vision Sound Lab - Multimodal AI Analysis Platform</p>
        <p>Combining Computer Vision, Audio Processing, and Natural Language Understanding</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
