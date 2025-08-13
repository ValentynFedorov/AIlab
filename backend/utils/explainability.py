"""
Explainability utilities for Grad-CAM and attention visualization
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import io
import logging

logger = logging.getLogger(__name__)


class GradCAM:
    """Grad-CAM implementation for visual explanations"""
    
    def __init__(self, model, target_layer_name: str):
        """
        Initialize Grad-CAM
        
        Args:
            model: PyTorch model
            target_layer_name: Name of the target layer
        """
        self.model = model
        self.target_layer_name = target_layer_name
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks"""
        def forward_hook(module, input, output):
            self.activations = output
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        # Find target layer and register hooks
        for name, module in self.model.named_modules():
            if name == self.target_layer_name:
                module.register_forward_hook(forward_hook)
                module.register_backward_hook(backward_hook)
                break
    
    def generate_cam(self, input_tensor: torch.Tensor, target_class: int = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap
        
        Args:
            input_tensor: Input tensor [1, C, H, W]
            target_class: Target class index
            
        Returns:
            CAM heatmap
        """
        try:
            # Forward pass
            output = self.model(input_tensor)
            
            if target_class is None:
                target_class = output.argmax(dim=1).item()
            
            # Zero gradients
            self.model.zero_grad()
            
            # Backward pass
            target_score = output[0, target_class]
            target_score.backward()
            
            # Generate CAM
            gradients = self.gradients[0]  # [C, H, W]
            activations = self.activations[0]  # [C, H, W]
            
            # Global average pooling of gradients
            weights = torch.mean(gradients, dim=[1, 2])  # [C]
            
            # Weighted sum of activations
            cam = torch.zeros(activations.shape[1:], dtype=torch.float32)
            for i, w in enumerate(weights):
                cam += w * activations[i]
            
            # ReLU
            cam = F.relu(cam)
            
            # Normalize
            cam = cam - cam.min()
            if cam.max() > 0:
                cam = cam / cam.max()
            
            return cam.detach().cpu().numpy()
            
        except Exception as e:
            logger.error(f"Grad-CAM generation failed: {e}")
            return np.zeros((224, 224))


class VisualExplainer:
    """Visual explanation utilities"""
    
    def __init__(self):
        self.colormap = cm.get_cmap('jet')
    
    def create_heatmap_overlay(self, image: np.ndarray, heatmap: np.ndarray, 
                              alpha: float = 0.4) -> np.ndarray:
        """
        Create heatmap overlay on image
        
        Args:
            image: Original image [H, W, C]
            heatmap: Heatmap [H, W]
            alpha: Overlay transparency
            
        Returns:
            Overlayed image
        """
        try:
            # Resize heatmap to match image size
            h, w = image.shape[:2]
            heatmap_resized = cv2.resize(heatmap, (w, h))
            
            # Apply colormap
            heatmap_colored = self.colormap(heatmap_resized)
            heatmap_colored = (heatmap_colored[:, :, :3] * 255).astype(np.uint8)
            
            # Ensure image is in correct format
            if image.dtype != np.uint8:
                image = (image * 255).astype(np.uint8)
            
            # Blend images
            overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
            
            return overlay
            
        except Exception as e:
            logger.error(f"Heatmap overlay creation failed: {e}")
            return image
    
    def visualize_attention_weights(self, attention_weights: np.ndarray,
                                  tokens: List[str] = None) -> Image.Image:
        """
        Visualize attention weights as heatmap
        
        Args:
            attention_weights: Attention matrix [seq_len, seq_len]
            tokens: Token list for labels
            
        Returns:
            PIL Image of attention heatmap
        """
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Plot attention heatmap
            im = ax.imshow(attention_weights, cmap='Blues', aspect='auto')
            
            # Add colorbar
            plt.colorbar(im, ax=ax)
            
            # Set labels if tokens provided
            if tokens:
                ax.set_xticks(range(len(tokens)))
                ax.set_yticks(range(len(tokens)))
                ax.set_xticklabels(tokens, rotation=45, ha='right')
                ax.set_yticklabels(tokens)
            
            ax.set_title('Attention Weights')
            ax.set_xlabel('Key Tokens')
            ax.set_ylabel('Query Tokens')
            
            plt.tight_layout()
            
            # Convert to PIL Image
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)
            image = Image.open(buf)
            plt.close()
            
            return image
            
        except Exception as e:
            logger.error(f"Attention visualization failed: {e}")
            # Return empty image
            return Image.new('RGB', (400, 300), color='white')
    
    def create_saliency_map(self, audio_signal: np.ndarray, 
                           saliency_scores: np.ndarray,
                           sr: int = 16000) -> Image.Image:
        """
        Create audio saliency map visualization
        
        Args:
            audio_signal: Audio waveform
            saliency_scores: Saliency scores for each sample
            sr: Sample rate
            
        Returns:
            PIL Image of saliency map
        """
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))
            
            # Time axis
            time = np.linspace(0, len(audio_signal) / sr, len(audio_signal))
            
            # Plot original audio
            ax1.plot(time, audio_signal, 'b-', alpha=0.7, linewidth=1)
            ax1.set_title('Audio Waveform')
            ax1.set_xlabel('Time (s)')
            ax1.set_ylabel('Amplitude')
            ax1.grid(True, alpha=0.3)
            
            # Plot saliency map
            saliency_normalized = np.abs(saliency_scores)
            saliency_normalized = saliency_normalized / np.max(saliency_normalized) if np.max(saliency_normalized) > 0 else saliency_normalized
            
            # Create heatmap effect
            ax2.fill_between(time, 0, saliency_normalized, alpha=0.7, color='red')
            ax2.plot(time, saliency_normalized, 'darkred', linewidth=2)
            ax2.set_title('Audio Saliency Map')
            ax2.set_xlabel('Time (s)')
            ax2.set_ylabel('Saliency Score')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Convert to PIL Image
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)
            image = Image.open(buf)
            plt.close()
            
            return image
            
        except Exception as e:
            logger.error(f"Saliency map creation failed: {e}")
            return Image.new('RGB', (600, 400), color='white')


class MultimodalExplainer:
    """Explainer for multimodal fusion results"""
    
    def __init__(self):
        self.visual_explainer = VisualExplainer()
    
    def explain_fusion_decision(self, fusion_results: Dict, 
                               modality_names: List[str] = None) -> Dict:
        """
        Explain multimodal fusion decision
        
        Args:
            fusion_results: Results from fusion model
            modality_names: Names of modalities
            
        Returns:
            Dictionary with explanation results
        """
        if modality_names is None:
            modality_names = ['Vision', 'Audio', 'Text']
        
        try:
            # Get modality contributions
            contributions = fusion_results.get('modality_contributions', {})
            
            # Calculate relative importance
            importance_scores = {}
            total_magnitude = 0
            
            for modality, features in contributions.items():
                if isinstance(features, np.ndarray):
                    magnitude = np.linalg.norm(features)
                    importance_scores[modality] = magnitude
                    total_magnitude += magnitude
            
            # Normalize importance scores
            if total_magnitude > 0:
                for modality in importance_scores:
                    importance_scores[modality] /= total_magnitude
            
            # Get attention weights if available
            attention_weights = fusion_results.get('attention_weights', [])
            
            # Create explanation
            explanation = {
                'modality_importance': importance_scores,
                'attention_weights': attention_weights,
                'top_modality': max(importance_scores.items(), key=lambda x: x[1])[0] if importance_scores else 'unknown',
                'confidence_distribution': self._calculate_confidence_distribution(fusion_results)
            }
            
            return explanation
            
        except Exception as e:
            logger.error(f"Fusion explanation failed: {e}")
            return {
                'modality_importance': {mod: 1/len(modality_names) for mod in modality_names},
                'attention_weights': [],
                'top_modality': 'unknown',
                'confidence_distribution': {}
            }
    
    def _calculate_confidence_distribution(self, fusion_results: Dict) -> Dict:
        """Calculate confidence distribution for classification"""
        try:
            classification_output = fusion_results.get('classification_output', np.array([]))
            
            if len(classification_output) == 0:
                return {}
            
            # Apply softmax to get probabilities
            probs = np.exp(classification_output) / np.sum(np.exp(classification_output))
            
            # Get top classes
            top_indices = np.argsort(probs)[-5:][::-1]  # Top 5
            
            distribution = {}
            for i, idx in enumerate(top_indices):
                distribution[f"class_{idx}"] = float(probs[idx])
            
            return distribution
            
        except Exception as e:
            logger.warning(f"Confidence distribution calculation failed: {e}")
            return {}
    
    def visualize_modality_importance(self, importance_scores: Dict) -> Image.Image:
        """
        Visualize modality importance as bar chart
        
        Args:
            importance_scores: Dictionary with modality importance scores
            
        Returns:
            PIL Image of bar chart
        """
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            modalities = list(importance_scores.keys())
            scores = list(importance_scores.values())
            
            # Create bar chart
            bars = ax.bar(modalities, scores, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
            
            # Customize chart
            ax.set_title('Modality Importance in Fusion Decision', fontsize=14, fontweight='bold')
            ax.set_ylabel('Importance Score', fontsize=12)
            ax.set_xlabel('Modality', fontsize=12)
            ax.set_ylim(0, max(scores) * 1.1 if scores else 1)
            
            # Add value labels on bars
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
            
            # Add grid
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            
            # Convert to PIL Image
            buf = io.BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
            buf.seek(0)
            image = Image.open(buf)
            plt.close()
            
            return image
            
        except Exception as e:
            logger.error(f"Modality importance visualization failed: {e}")
            return Image.new('RGB', (500, 300), color='white')
    
    def create_explanation_summary(self, vision_results: Dict,
                                 audio_results: Dict,
                                 text_results: Dict,
                                 fusion_results: Dict) -> Dict:
        """
        Create comprehensive explanation summary
        
        Args:
            vision_results: Results from vision model
            audio_results: Results from audio model
            text_results: Results from text model
            fusion_results: Results from fusion model
            
        Returns:
            Dictionary with explanation summary
        """
        try:
            # Vision explanations
            vision_explanation = {
                'detected_objects': [],
                'confidence_scores': []
            }
            
            if 'tracked_objects' in vision_results:
                for obj in vision_results['tracked_objects'][:5]:  # Top 5
                    vision_explanation['detected_objects'].append(obj['class_name'])
                    vision_explanation['confidence_scores'].append(obj['confidence'])
            
            # Audio explanations
            audio_explanation = {
                'dominant_sounds': [],
                'confidence_scores': []
            }
            
            if 'classification' in audio_results:
                for pred in audio_results['classification']['predictions'][:5]:
                    audio_explanation['dominant_sounds'].append(pred['class_name'])
                    audio_explanation['confidence_scores'].append(pred['score'])
            
            # Text explanations
            text_explanation = {
                'keywords': text_results.get('keywords', []),
                'sentiment': text_results.get('sentiment', {}),
                'word_count': text_results.get('word_count', 0)
            }
            
            # Fusion explanations
            fusion_explanation = self.explain_fusion_decision(fusion_results)
            
            # Create summary
            summary = {
                'vision': vision_explanation,
                'audio': audio_explanation,
                'text': text_explanation,
                'fusion': fusion_explanation,
                'overall_confidence': self._calculate_overall_confidence(fusion_results),
                'decision_factors': self._identify_decision_factors(
                    vision_explanation, audio_explanation, text_explanation, fusion_explanation
                )
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Explanation summary creation failed: {e}")
            return {'error': 'Failed to create explanation summary'}
    
    def _calculate_overall_confidence(self, fusion_results: Dict) -> float:
        """Calculate overall confidence score"""
        try:
            classification_output = fusion_results.get('classification_output', np.array([]))
            
            if len(classification_output) == 0:
                return 0.0
            
            # Use max probability after softmax as confidence
            probs = np.exp(classification_output) / np.sum(np.exp(classification_output))
            return float(np.max(probs))
            
        except Exception:
            return 0.0
    
    def _identify_decision_factors(self, vision_exp: Dict, audio_exp: Dict, 
                                  text_exp: Dict, fusion_exp: Dict) -> List[str]:
        """Identify key factors in the decision"""
        factors = []
        
        try:
            # Top modality
            top_modality = fusion_exp.get('top_modality', 'unknown')
            if top_modality != 'unknown':
                factors.append(f"Primary influence: {top_modality}")
            
            # Strong detections
            if vision_exp['detected_objects']:
                top_object = vision_exp['detected_objects'][0]
                confidence = vision_exp['confidence_scores'][0] if vision_exp['confidence_scores'] else 0
                if confidence > 0.7:
                    factors.append(f"High-confidence object detected: {top_object}")
            
            # Strong audio signals
            if audio_exp['dominant_sounds']:
                top_sound = audio_exp['dominant_sounds'][0]
                confidence = audio_exp['confidence_scores'][0] if audio_exp['confidence_scores'] else 0
                if confidence > 0.3:
                    factors.append(f"Dominant audio: {top_sound}")
            
            # Text sentiment
            sentiment_info = text_exp.get('sentiment', {})
            if sentiment_info.get('confidence', 0) > 0.6:
                sentiment = sentiment_info.get('sentiment', 'neutral')
                factors.append(f"Text sentiment: {sentiment}")
                
        except Exception as e:
            logger.warning(f"Decision factor identification failed: {e}")
        
        return factors[:5]  # Return top 5 factors
