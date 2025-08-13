"""
Text Model: BERT for text encoding and context understanding
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class TextModel:
    """Text model using BERT for encoding and understanding"""
    
    def __init__(self, 
                 model_name: str = 'bert-base-uncased',
                 max_length: int = 512,
                 device: str = None):
        """
        Initialize text model
        
        Args:
            model_name: Hugging Face model name
            max_length: Maximum sequence length
            device: Device to run model on
        """
        self.model_name = model_name
        self.max_length = max_length
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
            
        # Load tokenizer and model
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()
            
            logger.info(f"Loaded text model: {model_name} on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load text model: {e}")
            raise
            
        # Feature dimension
        self.feature_dim = self.model.config.hidden_size
        
    def encode_text(self, text: str) -> Dict:
        """
        Encode text using BERT
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with embeddings and attention
        """
        if not text or text.strip() == "":
            # Return zero embeddings for empty text
            return {
                'embeddings': np.zeros(self.feature_dim),
                'pooled_embeddings': np.zeros(self.feature_dim),
                'attention_weights': None,
                'tokens': [],
                'text': ""
            }
            
        try:
            # Tokenize text
            inputs = self.tokenizer(
                text,
                return_tensors='pt',
                max_length=self.max_length,
                padding=True,
                truncation=True
            )
            
            # Move to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                # Get model outputs
                outputs = self.model(**inputs, output_attentions=True)
                
                # Extract embeddings
                last_hidden_state = outputs.last_hidden_state[0]  # [seq_len, hidden_size]
                pooled_output = outputs.pooler_output[0]  # [hidden_size]
                
                # Get attention weights
                attention_weights = outputs.attentions  # List of attention matrices
                
                # Convert to numpy
                embeddings = last_hidden_state.cpu().numpy()
                pooled_embeddings = pooled_output.cpu().numpy()
                
                # Get tokens for interpretation
                tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
                
                return {
                    'embeddings': embeddings,
                    'pooled_embeddings': pooled_embeddings,
                    'attention_weights': [att[0].cpu().numpy() for att in attention_weights],
                    'tokens': tokens,
                    'text': text
                }
                
        except Exception as e:
            logger.error(f"Text encoding failed: {e}")
            # Return zero embeddings on failure
            return {
                'embeddings': np.zeros((self.max_length, self.feature_dim)),
                'pooled_embeddings': np.zeros(self.feature_dim),
                'attention_weights': None,
                'tokens': [],
                'text': text
            }
    
    def get_text_features(self, text: str) -> np.ndarray:
        """
        Extract text features for multimodal fusion
        
        Args:
            text: Input text
            
        Returns:
            Feature vector
        """
        encoding_result = self.encode_text(text)
        return encoding_result['pooled_embeddings']
    
    def extract_keywords(self, text: str, top_k: int = 5) -> List[str]:
        """
        Extract important keywords from text using attention weights
        
        Args:
            text: Input text
            top_k: Number of top keywords to extract
            
        Returns:
            List of keywords
        """
        if not text or text.strip() == "":
            return []
            
        try:
            encoding_result = self.encode_text(text)
            tokens = encoding_result['tokens']
            attention_weights = encoding_result['attention_weights']
            
            if attention_weights is None:
                return []
            
            # Average attention across layers and heads
            avg_attention = np.mean([np.mean(att, axis=0) for att in attention_weights], axis=0)
            
            # Get attention for each token (excluding special tokens)
            token_attention = np.mean(avg_attention, axis=0)  # Average across all positions
            
            # Find important tokens
            important_indices = np.argsort(token_attention)[-top_k-2:][::-1]  # +2 for CLS/SEP
            
            keywords = []
            for idx in important_indices:
                if idx < len(tokens):
                    token = tokens[idx]
                    # Skip special tokens and subwords
                    if not token.startswith('[') and not token.startswith('##'):
                        keywords.append(token)
                        
            return keywords[:top_k]
            
        except Exception as e:
            logger.error(f"Keyword extraction failed: {e}")
            return []
    
    def analyze_sentiment(self, text: str) -> Dict:
        """
        Simple sentiment analysis using BERT embeddings
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with sentiment analysis
        """
        if not text or text.strip() == "":
            return {'sentiment': 'neutral', 'confidence': 0.0}
            
        try:
            # Get embeddings
            encoding_result = self.encode_text(text)
            embeddings = encoding_result['pooled_embeddings']
            
            # Simple heuristic based on embedding patterns
            # This is a simplified approach - in practice, you'd use a fine-tuned model
            positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'beautiful', 'happy']
            negative_words = ['bad', 'terrible', 'awful', 'horrible', 'sad', 'angry', 'ugly']
            
            text_lower = text.lower()
            positive_score = sum([1 for word in positive_words if word in text_lower])
            negative_score = sum([1 for word in negative_words if word in text_lower])
            
            if positive_score > negative_score:
                sentiment = 'positive'
                confidence = positive_score / (positive_score + negative_score + 1)
            elif negative_score > positive_score:
                sentiment = 'negative'
                confidence = negative_score / (positive_score + negative_score + 1)
            else:
                sentiment = 'neutral'
                confidence = 0.5
                
            return {
                'sentiment': sentiment,
                'confidence': confidence,
                'positive_score': positive_score,
                'negative_score': negative_score
            }
            
        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            return {'sentiment': 'neutral', 'confidence': 0.0}
    
    def get_attention_visualization_data(self, text: str) -> Dict:
        """
        Get data for attention visualization
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with visualization data
        """
        encoding_result = self.encode_text(text)
        
        if encoding_result['attention_weights'] is None:
            return {'tokens': [], 'attention': []}
            
        # Get last layer attention
        last_layer_attention = encoding_result['attention_weights'][-1]  # [heads, seq_len, seq_len]
        
        # Average across heads
        avg_attention = np.mean(last_layer_attention, axis=0)  # [seq_len, seq_len]
        
        return {
            'tokens': encoding_result['tokens'],
            'attention': avg_attention.tolist(),
            'text': text
        }
    
    def compare_texts(self, text1: str, text2: str) -> float:
        """
        Compare similarity between two texts using cosine similarity
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Cosine similarity score
        """
        try:
            # Get embeddings for both texts
            emb1 = self.get_text_features(text1)
            emb2 = self.get_text_features(text2)
            
            # Calculate cosine similarity
            dot_product = np.dot(emb1, emb2)
            norm1 = np.linalg.norm(emb1)
            norm2 = np.linalg.norm(emb2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
                
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            logger.error(f"Text comparison failed: {e}")
            return 0.0
    
    def process_text_context(self, text: str) -> Dict:
        """
        Complete text processing pipeline
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with all text analysis results
        """
        if not text or text.strip() == "":
            return {
                'text': "",
                'features': np.zeros(self.feature_dim),
                'keywords': [],
                'sentiment': {'sentiment': 'neutral', 'confidence': 0.0},
                'attention_data': {'tokens': [], 'attention': []},
                'word_count': 0,
                'char_count': 0
            }
            
        # Get all analysis results
        features = self.get_text_features(text)
        keywords = self.extract_keywords(text)
        sentiment = self.analyze_sentiment(text)
        attention_data = self.get_attention_visualization_data(text)
        
        return {
            'text': text,
            'features': features,
            'keywords': keywords,
            'sentiment': sentiment,
            'attention_data': attention_data,
            'word_count': len(text.split()),
            'char_count': len(text)
        }
