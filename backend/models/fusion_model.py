"""
Fusion Model: Multimodal fusion using cross-attention transformer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class MultiHeadCrossAttention(nn.Module):
    """Multi-head cross-attention mechanism for multimodal fusion"""
    
    def __init__(self, d_model: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"
        
        self.q_linear = nn.Linear(d_model, d_model)
        self.k_linear = nn.Linear(d_model, d_model)
        self.v_linear = nn.Linear(d_model, d_model)
        self.out_linear = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([self.head_dim]))
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for cross-attention
        
        Args:
            query: Query tensor [batch_size, seq_len_q, d_model]
            key: Key tensor [batch_size, seq_len_k, d_model]
            value: Value tensor [batch_size, seq_len_v, d_model]
            mask: Attention mask
            
        Returns:
            Output tensor and attention weights
        """
        batch_size = query.shape[0]
        seq_len_q = query.shape[1]
        seq_len_k = key.shape[1]
        
        # Linear transformations
        Q = self.q_linear(query)
        K = self.k_linear(key)
        V = self.v_linear(value)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len_q, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len_k, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale.to(Q.device)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        attention_output = torch.matmul(attention_weights, V)
        
        # Reshape and apply output linear layer
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len_q, self.d_model
        )
        
        output = self.out_linear(attention_output)
        
        return output, attention_weights.mean(dim=1)  # Average attention across heads


class ModalityEncoder(nn.Module):
    """Encoder for a single modality"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class FusionTransformer(nn.Module):
    """Transformer-based multimodal fusion model"""
    
    def __init__(self,
                 vision_dim: int = 80,  # Number of YOLO classes
                 audio_dim: int = 1024,  # YAMNet embedding size
                 text_dim: int = 768,   # BERT hidden size
                 hidden_dim: int = 512,
                 num_heads: int = 8,
                 num_layers: int = 2,
                 dropout: float = 0.1,
                 num_classes: int = 10):
        super().__init__()
        
        self.vision_dim = vision_dim
        self.audio_dim = audio_dim
        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        
        # Modality encoders
        self.vision_encoder = ModalityEncoder(vision_dim, hidden_dim, hidden_dim)
        self.audio_encoder = ModalityEncoder(audio_dim, hidden_dim, hidden_dim)
        self.text_encoder = ModalityEncoder(text_dim, hidden_dim, hidden_dim)
        
        # Cross-attention layers
        self.cross_attention_layers = nn.ModuleList([
            MultiHeadCrossAttention(hidden_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        # Feed-forward networks
        self.feed_forwards = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 4, hidden_dim)
            ) for _ in range(num_layers)
        ])
        
        # Final fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Classification head
        self.classifier = nn.Linear(hidden_dim, num_classes)
        
        # Scene description generator (simplified)
        self.description_generator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, 512)  # Output features for description
        )
        
    def forward(self, vision_features: torch.Tensor,
                audio_features: torch.Tensor,
                text_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass for multimodal fusion
        
        Args:
            vision_features: Vision features [batch_size, vision_dim]
            audio_features: Audio features [batch_size, audio_dim]
            text_features: Text features [batch_size, text_dim]
            
        Returns:
            Dictionary with fusion results
        """
        batch_size = vision_features.shape[0]
        
        # Encode modalities
        vision_encoded = self.vision_encoder(vision_features).unsqueeze(1)  # [B, 1, H]
        audio_encoded = self.audio_encoder(audio_features).unsqueeze(1)     # [B, 1, H]
        text_encoded = self.text_encoder(text_features).unsqueeze(1)        # [B, 1, H]
        
        # Concatenate modalities
        multimodal_input = torch.cat([vision_encoded, audio_encoded, text_encoded], dim=1)  # [B, 3, H]
        
        # Apply cross-attention layers
        attention_weights_list = []
        x = multimodal_input
        
        for i, (cross_attention, layer_norm, feed_forward) in enumerate(
            zip(self.cross_attention_layers, self.layer_norms, self.feed_forwards)
        ):
            # Self-attention within multimodal features
            attended_x, attention_weights = cross_attention(x, x, x)
            attention_weights_list.append(attention_weights)
            
            # Residual connection and layer norm
            x = layer_norm(x + attended_x)
            
            # Feed-forward
            ff_output = feed_forward(x)
            x = layer_norm(x + ff_output)
        
        # Global pooling
        pooled_features = torch.mean(x, dim=1)  # [B, H]
        
        # Separate modality features for analysis
        vision_final = x[:, 0, :]  # [B, H]
        audio_final = x[:, 1, :]   # [B, H]
        text_final = x[:, 2, :]    # [B, H]
        
        # Fusion
        fused_features = self.fusion_layer(
            torch.cat([vision_final, audio_final, text_final], dim=-1)
        )
        
        # Classification
        classification_output = self.classifier(fused_features)
        
        # Scene description features
        description_features = self.description_generator(fused_features)
        
        return {
            'fused_features': fused_features,
            'classification_output': classification_output,
            'description_features': description_features,
            'attention_weights': attention_weights_list,
            'modality_features': {
                'vision': vision_final,
                'audio': audio_final,
                'text': text_final
            }
        }


class MultimodalFusionModel:
    """Main multimodal fusion model class"""
    
    def __init__(self,
                 vision_dim: int = 80,
                 audio_dim: int = 1024,
                 text_dim: int = 768,
                 hidden_dim: int = 512,
                 device: str = None):
        """
        Initialize fusion model
        
        Args:
            vision_dim: Dimension of vision features
            audio_dim: Dimension of audio features  
            text_dim: Dimension of text features
            hidden_dim: Hidden dimension for fusion
            device: Device to run model on
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        # Initialize model
        self.model = FusionTransformer(
            vision_dim=vision_dim,
            audio_dim=audio_dim,
            text_dim=text_dim,
            hidden_dim=hidden_dim
        )
        
        self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Initialized fusion model on {self.device}")
        
        # Scene description templates
        self.scene_templates = [
            "The video shows {objects} with {sounds} in the background.",
            "A scene containing {objects} where {sounds} can be heard.",
            "The video captures {objects} accompanied by {sounds}.",
            "In this scene, we observe {objects} while hearing {sounds}."
        ]
        
    def fuse_features(self, vision_features: np.ndarray,
                     audio_features: np.ndarray,
                     text_features: np.ndarray) -> Dict:
        """
        Fuse multimodal features
        
        Args:
            vision_features: Vision feature vector
            audio_features: Audio feature vector
            text_features: Text feature vector
            
        Returns:
            Dictionary with fusion results
        """
        try:
            # Convert to tensors
            vision_tensor = torch.FloatTensor(vision_features).unsqueeze(0).to(self.device)
            audio_tensor = torch.FloatTensor(audio_features).unsqueeze(0).to(self.device)
            text_tensor = torch.FloatTensor(text_features).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                # Forward pass
                outputs = self.model(vision_tensor, audio_tensor, text_tensor)
                
                # Convert to numpy
                results = {
                    'fused_features': outputs['fused_features'][0].cpu().numpy(),
                    'classification_output': outputs['classification_output'][0].cpu().numpy(),
                    'description_features': outputs['description_features'][0].cpu().numpy(),
                    'attention_weights': [att[0].cpu().numpy() for att in outputs['attention_weights']],
                    'modality_contributions': {
                        'vision': outputs['modality_features']['vision'][0].cpu().numpy(),
                        'audio': outputs['modality_features']['audio'][0].cpu().numpy(),
                        'text': outputs['modality_features']['text'][0].cpu().numpy()
                    }
                }
                
            return results
            
        except Exception as e:
            logger.error(f"Feature fusion failed: {e}")
            # Return dummy results on failure
            return {
                'fused_features': np.zeros(512),
                'classification_output': np.zeros(10),
                'description_features': np.zeros(512),
                'attention_weights': [],
                'modality_contributions': {
                    'vision': np.zeros(512),
                    'audio': np.zeros(512),
                    'text': np.zeros(512)
                }
            }
    
    def generate_scene_description(self, 
                                 vision_results: Dict,
                                 audio_results: Dict,
                                 text_context: str = "") -> str:
        """
        Generate contextual scene description
        
        Args:
            vision_results: Results from vision model
            audio_results: Results from audio model
            text_context: Optional text context
            
        Returns:
            Generated scene description
        """
        try:
            # Extract detected objects
            objects = []
            if 'tracked_objects' in vision_results:
                for obj in vision_results['tracked_objects']:
                    objects.append(obj['class_name'])
            
            # Extract dominant sounds
            sounds = []
            if 'classification' in audio_results:
                for pred in audio_results['classification']['predictions'][:3]:
                    if pred['score'] > 0.1:
                        sounds.append(pred['class_name'])
            
            # Format object list
            if objects:
                unique_objects = list(set(objects))
                if len(unique_objects) == 1:
                    object_str = f"a {unique_objects[0]}"
                elif len(unique_objects) == 2:
                    object_str = f"a {unique_objects[0]} and a {unique_objects[1]}"
                else:
                    object_str = f"multiple objects including {', '.join(unique_objects[:3])}"
            else:
                object_str = "various objects"
                
            # Format sound list
            if sounds:
                if len(sounds) == 1:
                    sound_str = sounds[0]
                elif len(sounds) == 2:
                    sound_str = f"{sounds[0]} and {sounds[1]}"
                else:
                    sound_str = f"multiple sounds including {', '.join(sounds[:2])}"
            else:
                sound_str = "ambient sounds"
            
            # Choose template and fill
            import random
            template = random.choice(self.scene_templates)
            description = template.format(objects=object_str, sounds=sound_str)
            
            # Add text context if provided
            if text_context and text_context.strip():
                description += f" The provided context mentions: {text_context}"
                
            return description
            
        except Exception as e:
            logger.error(f"Scene description generation failed: {e}")
            return "A multimodal scene with visual and audio elements."
    
    def get_attention_visualization(self, fusion_results: Dict) -> Dict:
        """
        Get attention visualization data
        
        Args:
            fusion_results: Results from feature fusion
            
        Returns:
            Visualization data
        """
        attention_weights = fusion_results.get('attention_weights', [])
        
        if not attention_weights:
            return {'modalities': ['vision', 'audio', 'text'], 'weights': [0.33, 0.33, 0.34]}
            
        # Average attention across layers
        avg_attention = np.mean(attention_weights, axis=0)
        
        # Sum attention for each modality
        modality_attention = np.sum(avg_attention, axis=1)  # Sum across target positions
        
        # Normalize
        total_attention = np.sum(modality_attention)
        if total_attention > 0:
            modality_weights = modality_attention / total_attention
        else:
            modality_weights = np.array([0.33, 0.33, 0.34])
            
        return {
            'modalities': ['Vision', 'Audio', 'Text'],
            'weights': modality_weights.tolist(),
            'attention_matrix': avg_attention.tolist()
        }
