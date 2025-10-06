"""
Emotion classification model wrapper using Hugging Face Transformers
"""
import asyncio
import logging
from typing import Dict, List, Optional, Tuple
import torch
import numpy as np
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    pipeline
)
from app.core.config import settings
from app.schemas.schemas import EMOTION_LABELS, EMOTION_EMOJIS


logger = logging.getLogger(__name__)


class EmotionClassifier:
    """Emotion classification model using DistilRoBERTa"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_path = settings.EMOTION_MODEL
        self.labels = EMOTION_LABELS
        self.label_to_id = {label: idx for idx, label in enumerate(self.labels)}
        self.id_to_label = {idx: label for label, idx in self.label_to_id.items()}
        
    async def load_model(self) -> None:
        """Load the emotion classification model"""
        try:
            logger.info(f"Loading emotion model: {self.model_path}")
            logger.info(f"Using device: {self.device}")
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                use_fast=True
            )
            
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path,
                num_labels=len(self.labels),
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            
            # Move model to device
            self.model.to(self.device)
            
            # Set to evaluation mode
            self.model.eval()
            
            # Create pipeline for easier inference
            self.pipeline = pipeline(
                "text-classification",
                model=self.model,
                tokenizer=self.tokenizer,
                device=0 if self.device == "cuda" else -1,
                return_all_scores=True
            )
            
            logger.info("Emotion model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load emotion model: {e}")
            raise
    
    async def predict(self, text: str) -> Tuple[str, Dict[str, float]]:
        """
        Predict emotion for a single text
        
        Args:
            text: Input text to classify
            
        Returns:
            Tuple of (predicted_emotion, emotion_scores_dict)
        """
        if not self.pipeline:
            raise RuntimeError("Model not loaded")
        
        try:
            # Run inference
            results = self.pipeline(text)
            
            # Extract scores
            scores = {}
            for result in results:
                label = result['label']
                score = result['score']
                scores[label] = score
            
            # Get predicted emotion (highest score)
            predicted_emotion = max(scores.items(), key=lambda x: x[1])[0]
            confidence = scores[predicted_emotion]
            
            logger.debug(f"Predicted emotion: {predicted_emotion} (confidence: {confidence:.3f})")
            
            return predicted_emotion, scores
            
        except Exception as e:
            logger.error(f"Emotion prediction failed: {e}")
            raise
    
    async def predict_batch(self, texts: List[str]) -> List[Tuple[str, Dict[str, float]]]:
        """
        Predict emotions for multiple texts
        
        Args:
            texts: List of texts to classify
            
        Returns:
            List of (predicted_emotion, emotion_scores_dict) tuples
        """
        if not self.pipeline:
            raise RuntimeError("Model not loaded")
        
        try:
            # Run batch inference
            results = self.pipeline(texts)
            
            predictions = []
            for result in results:
                # Extract scores for this text
                scores = {}
                for item in result:
                    label = item['label']
                    score = item['score']
                    scores[label] = score
                
                # Get predicted emotion
                predicted_emotion = max(scores.items(), key=lambda x: x[1])[0]
                predictions.append((predicted_emotion, scores))
            
            logger.debug(f"Batch prediction completed for {len(texts)} texts")
            return predictions
            
        except Exception as e:
            logger.error(f"Batch emotion prediction failed: {e}")
            raise
    
    def get_emotion_emoji(self, emotion: str) -> str:
        """Get emoji for emotion label"""
        return EMOTION_EMOJIS.get(emotion, "❓")
    
    def get_available_emotions(self) -> List[str]:
        """Get list of available emotion labels"""
        return self.labels.copy()
    
    async def cleanup(self) -> None:
        """Clean up model resources"""
        try:
            if self.model:
                del self.model
            if self.tokenizer:
                del self.tokenizer
            if self.pipeline:
                del self.pipeline
            
            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("Emotion model cleanup completed")
            
        except Exception as e:
            logger.error(f"Error during model cleanup: {e}")
    
    def get_model_info(self) -> Dict[str, str]:
        """Get model information"""
        return {
            "model_name": self.model_path,
            "device": self.device,
            "num_labels": len(self.labels),
            "labels": ", ".join(self.labels)
        }
