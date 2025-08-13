"""
Vision Model: YOLOv8 + DeepSORT for object detection and tracking
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
try:
    from deep_sort_realtime import DeepSort
    DEEPSORT_AVAILABLE = True
except ImportError:
    DeepSort = None
    DEEPSORT_AVAILABLE = False
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class VisionModel:
    """Vision model combining YOLOv8 for detection and DeepSORT for tracking"""
    
    def __init__(self, 
                 yolo_model_path: str = "yolov8n.pt",
                 confidence_threshold: float = 0.5,
                 nms_threshold: float = 0.4):
        """
        Initialize vision model
        
        Args:
            yolo_model_path: Path to YOLOv8 model weights
            confidence_threshold: Detection confidence threshold
            nms_threshold: Non-maximum suppression threshold
        """
        self.confidence_threshold = confidence_threshold
        self.nms_threshold = nms_threshold
        
        # Initialize YOLOv8
        try:
            self.yolo_model = YOLO(yolo_model_path)
            logger.info(f"Loaded YOLOv8 model: {yolo_model_path}")
        except Exception as e:
            logger.error(f"Failed to load YOLOv8 model: {e}")
            raise
            
        # Initialize DeepSORT (if available)
        self.tracker = None
        self.track_id_counter = 0  # Simple tracking fallback
        self.previous_detections = []
        
        if DEEPSORT_AVAILABLE:
            try:
                self.tracker = DeepSort(
                    max_age=50,
                    n_init=3,
                    nms_max_overlap=1.0,
                    max_cosine_distance=0.2,
                    nn_budget=None,
                    override_track_class=None,
                    embedder="mobilenet",
                    half=True,
                    bgr=True,
                    embedder_gpu=True,
                    embedder_model_name=None,
                    embedder_wts=None,
                    polygon=False,
                    today=None
                )
                logger.info("DeepSORT tracker initialized")
            except Exception as e:
                logger.warning(f"DeepSORT initialization failed: {e}. Using simple tracking.")
                self.tracker = None
        else:
            logger.warning("DeepSORT not available. Using simple tracking.")
        
        # COCO class names
        self.class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
            'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
            'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
            'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
            'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
            'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat',
            'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
            'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
            'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
            'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
            'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
            'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock',
            'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        
    def detect_objects(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects in a single frame
        
        Args:
            frame: Input image frame
            
        Returns:
            List of detection dictionaries with bbox, confidence, class
        """
        # Run YOLOv8 inference
        results = self.yolo_model(frame, conf=self.confidence_threshold)
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    # Extract box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    confidence = box.conf[0].cpu().numpy()
                    class_id = int(box.cls[0].cpu().numpy())
                    
                    detections.append({
                        'bbox': [x1, y1, x2, y2],
                        'confidence': float(confidence),
                        'class_id': class_id,
                        'class_name': self.class_names[class_id]
                    })
                    
        return detections
    
    def track_objects(self, frame: np.ndarray, detections: List[Dict]) -> List[Dict]:
        """
        Track objects using DeepSORT or simple tracking fallback
        
        Args:
            frame: Input image frame
            detections: List of detections from detect_objects
            
        Returns:
            List of tracks with bbox, track_id, class info
        """
        if self.tracker is not None:
            # Use DeepSORT tracking
            return self._track_with_deepsort(frame, detections)
        else:
            # Use simple tracking fallback
            return self._track_simple(detections)
    
    def _track_with_deepsort(self, frame: np.ndarray, detections: List[Dict]) -> List[Dict]:
        """Track objects using DeepSORT"""
        # Convert detections to DeepSORT format
        detection_list = []
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            detection_list.append({
                'bbox': [x1, y1, x2 - x1, y2 - y1],  # Convert to [x, y, w, h]
                'confidence': det['confidence'],
                'class_name': det['class_name']
            })
        
        # Update tracker
        tracks = self.tracker.update_tracks(detection_list, frame=frame)
        
        # Format tracks
        tracked_objects = []
        for track in tracks:
            if not track.is_confirmed():
                continue
                
            bbox = track.to_ltwh()
            x, y, w, h = bbox
            
            tracked_objects.append({
                'track_id': track.track_id,
                'bbox': [x, y, x + w, y + h],  # Convert back to [x1, y1, x2, y2]
                'class_name': track.det_class if hasattr(track, 'det_class') else 'unknown',
                'confidence': track.det_conf if hasattr(track, 'det_conf') else 0.0
            })
            
        return tracked_objects
    
    def _track_simple(self, detections: List[Dict]) -> List[Dict]:
        """Simple tracking fallback - just assign unique IDs to detections"""
        tracked_objects = []
        
        for i, det in enumerate(detections):
            # Simple tracking: just assign incremental IDs
            self.track_id_counter += 1
            
            tracked_objects.append({
                'track_id': self.track_id_counter,
                'bbox': det['bbox'],
                'class_name': det['class_name'],
                'confidence': det['confidence']
            })
        
        return tracked_objects
    
    def process_frame(self, frame: np.ndarray) -> Tuple[List[Dict], np.ndarray]:
        """
        Process a single frame: detect and track objects
        
        Args:
            frame: Input image frame
            
        Returns:
            Tuple of (tracked_objects, annotated_frame)
        """
        # Detect objects
        detections = self.detect_objects(frame)
        
        # Track objects
        tracked_objects = self.track_objects(frame, detections)
        
        # Annotate frame
        annotated_frame = self.annotate_frame(frame.copy(), tracked_objects)
        
        return tracked_objects, annotated_frame
    
    def annotate_frame(self, frame: np.ndarray, tracked_objects: List[Dict]) -> np.ndarray:
        """
        Draw bounding boxes and labels on frame
        
        Args:
            frame: Input image frame
            tracked_objects: List of tracked objects
            
        Returns:
            Annotated frame
        """
        for obj in tracked_objects:
            x1, y1, x2, y2 = map(int, obj['bbox'])
            track_id = obj['track_id']
            class_name = obj['class_name']
            confidence = obj['confidence']
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"{class_name} #{track_id} ({confidence:.2f})"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            
            # Draw label background
            cv2.rectangle(frame, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), (0, 255, 0), -1)
            
            # Draw label text
            cv2.putText(frame, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
        return frame
    
    def process_video(self, video_path: str) -> List[Tuple[List[Dict], np.ndarray]]:
        """
        Process entire video file
        
        Args:
            video_path: Path to input video
            
        Returns:
            List of (tracked_objects, annotated_frame) for each frame
        """
        cap = cv2.VideoCapture(video_path)
        results = []
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            tracked_objects, annotated_frame = self.process_frame(frame)
            results.append((tracked_objects, annotated_frame))
            
        cap.release()
        return results
    
    def get_visual_features(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract visual features for multimodal fusion
        
        Args:
            frame: Input image frame
            
        Returns:
            Feature vector
        """
        # Use YOLOv8 backbone features
        with torch.no_grad():
            results = self.yolo_model(frame, verbose=False)
            
        # For simplicity, we'll use detection statistics as features
        detections = self.detect_objects(frame)
        
        # Create feature vector based on detected objects
        feature_vector = np.zeros(len(self.class_names))
        for det in detections:
            feature_vector[det['class_id']] += det['confidence']
            
        # Normalize
        if np.sum(feature_vector) > 0:
            feature_vector = feature_vector / np.sum(feature_vector)
            
        return feature_vector
