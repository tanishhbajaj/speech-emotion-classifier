"""
Mock emotion classification model for demo purposes
"""
import asyncio
import logging
import random
from typing import Dict, List, Tuple
from app.schemas.schemas import EMOTION_LABELS, EMOTION_EMOJIS


logger = logging.getLogger(__name__)


class MockEmotionClassifier:
    """Mock emotion classification model for demo purposes"""
    
    def __init__(self):
        self.labels = EMOTION_LABELS
        self.label_to_id = {label: idx for idx, label in enumerate(self.labels)}
        self.id_to_label = {idx: label for label, idx in self.label_to_id.items()}
        
        # Simple keyword-based emotion detection
        self.emotion_keywords = {
            'joy': ['happy', 'excited', 'great', 'wonderful', 'amazing', 'love', 'fantastic', 'awesome', 'brilliant', 'perfect'],
            'sadness': ['sad', 'lonely', 'depressed', 'down', 'miserable', 'hurt', 'broken', 'cry', 'tears', 'grief'],
            'anger': ['angry', 'mad', 'furious', 'rage', 'irritated', 'annoyed', 'frustrated', 'hate', 'stupid', 'ridiculous'],
            'fear': ['scared', 'afraid', 'frightened', 'terrified', 'worried', 'nervous', 'anxious', 'panic', 'danger', 'threat'],
            'surprise': ['surprised', 'shocked', 'amazed', 'wow', 'incredible', 'unbelievable', 'astonished', 'stunned'],
            'disgust': ['disgusting', 'gross', 'revolting', 'sick', 'nasty', 'vile', 'repulsive', 'horrible'],
            'neutral': ['fine', 'okay', 'normal', 'regular', 'usual', 'typical', 'standard', 'average', 'ordinary']
        }
        
    async def load_model(self) -> None:
        """Mock model loading"""
        logger.info("Mock emotion model loaded successfully")
        
    async def predict(self, text: str) -> Tuple[str, Dict[str, float]]:
        """
        Predict emotion for a single text using simple keyword matching
        
        Args:
            text: Input text to classify
            
        Returns:
            Tuple of (predicted_emotion, emotion_scores_dict)
        """
        if not text or not isinstance(text, str):
            return "neutral", {emotion: 0.0 for emotion in self.labels}
        
        text_lower = text.lower()
        emotion_scores = {emotion: 0.0 for emotion in self.labels}
        
        # Count keyword matches for each emotion
        for emotion, keywords in self.emotion_keywords.items():
            score = 0.0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 1.0
            
            # Add some randomness for demo purposes
            score += random.uniform(0, 0.3)
            emotion_scores[emotion] = score
        
        # If no keywords found, default to neutral
        if max(emotion_scores.values()) == 0:
            emotion_scores['neutral'] = 0.8
        else:
            # Normalize scores
            total_score = sum(emotion_scores.values())
            emotion_scores = {k: v / total_score for k, v in emotion_scores.items()}
        
        # Get predicted emotion (highest score)
        predicted_emotion = max(emotion_scores.items(), key=lambda x: x[1])[0]
        confidence = emotion_scores[predicted_emotion]
        
        logger.debug(f"Mock predicted emotion: {predicted_emotion} (confidence: {confidence:.3f})")
        
        return predicted_emotion, emotion_scores
        
    async def predict_batch(self, texts: List[str]) -> List[Tuple[str, Dict[str, float]]]:
        """
        Predict emotions for multiple texts
        
        Args:
            texts: List of texts to classify
            
        Returns:
            List of (predicted_emotion, emotion_scores_dict) tuples
        """
        predictions = []
        for text in texts:
            emotion, scores = await self.predict(text)
            predictions.append((emotion, scores))
        
        logger.debug(f"Mock batch prediction completed for {len(texts)} texts")
        return predictions
    
    def get_emotion_emoji(self, emotion: str) -> str:
        """Get emoji for emotion label"""
        return EMOTION_EMOJIS.get(emotion, "❓")
    
    def get_available_emotions(self) -> List[str]:
        """Get list of available emotion labels"""
        return self.labels.copy()
    
    async def cleanup(self) -> None:
        """Mock cleanup"""
        logger.info("Mock emotion model cleanup completed")
    
    def get_model_info(self) -> Dict[str, str]:
        """Get model information"""
        return {
            "model_name": "mock-emotion-classifier",
            "device": "cpu",
            "num_labels": len(self.labels),
            "labels": ", ".join(self.labels)
        }
