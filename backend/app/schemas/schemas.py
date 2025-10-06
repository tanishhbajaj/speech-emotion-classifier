"""
Pydantic schemas for request/response validation
"""
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, validator
import re


class TranscriptionRequest(BaseModel):
    """Request schema for audio transcription"""
    audio: bytes = Field(..., description="Audio file data")
    language: Optional[str] = Field(None, description="Language code (e.g., 'en', 'es')")
    
    @validator('language')
    def validate_language(cls, v):
        """Validate language code format"""
        if v is not None:
            if not re.match(r'^[a-z]{2}$', v):
                raise ValueError('Language must be a 2-letter ISO code (e.g., "en", "es")')
        return v


class TranscriptionResponse(BaseModel):
    """Response schema for audio transcription"""
    text: str = Field(..., description="Transcribed text")
    duration: float = Field(..., description="Audio duration in seconds")
    confidence: Optional[float] = Field(None, description="Transcription confidence score")
    language: Optional[str] = Field(None, description="Detected language code")


class EmotionRequest(BaseModel):
    """Request schema for emotion classification"""
    text: str = Field(..., min_length=1, max_length=1000, description="Text to classify")
    
    @validator('text')
    def validate_text(cls, v):
        """Validate text input"""
        if not v.strip():
            raise ValueError('Text cannot be empty or only whitespace')
        return v.strip()


class EmotionResponse(BaseModel):
    """Response schema for emotion classification"""
    emotion: str = Field(..., description="Predicted emotion label")
    scores: Dict[str, float] = Field(..., description="Emotion scores for all classes")
    confidence: float = Field(..., description="Confidence score for predicted emotion")


class CombinedRequest(BaseModel):
    """Request schema for combined transcription and emotion classification"""
    audio: bytes = Field(..., description="Audio file data")
    language: Optional[str] = Field(None, description="Language code (e.g., 'en', 'es')")
    
    @validator('language')
    def validate_language(cls, v):
        """Validate language code format"""
        if v is not None:
            if not re.match(r'^[a-z]{2}$', v):
                raise ValueError('Language must be a 2-letter ISO code (e.g., "en", "es")')
        return v


class CombinedResponse(BaseModel):
    """Response schema for combined transcription and emotion classification"""
    text: str = Field(..., description="Transcribed text")
    duration: float = Field(..., description="Audio duration in seconds")
    emotion: str = Field(..., description="Predicted emotion label")
    scores: Dict[str, float] = Field(..., description="Emotion scores for all classes")
    confidence: float = Field(..., description="Confidence score for predicted emotion")
    transcription_confidence: Optional[float] = Field(None, description="Transcription confidence score")
    language: Optional[str] = Field(None, description="Detected language code")


class ErrorResponse(BaseModel):
    """Error response schema"""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, str]] = Field(None, description="Additional error details")


class HealthResponse(BaseModel):
    """Health check response schema"""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    models_loaded: Dict[str, bool] = Field(..., description="Model loading status")


class BatchEmotionRequest(BaseModel):
    """Request schema for batch emotion classification"""
    texts: List[str] = Field(..., min_items=1, max_items=100, description="List of texts to classify")
    
    @validator('texts')
    def validate_texts(cls, v):
        """Validate text list"""
        if not v:
            raise ValueError('Texts list cannot be empty')
        
        validated_texts = []
        for text in v:
            if not text.strip():
                raise ValueError('Text cannot be empty or only whitespace')
            validated_texts.append(text.strip())
        
        return validated_texts


class BatchEmotionResponse(BaseModel):
    """Response schema for batch emotion classification"""
    results: List[EmotionResponse] = Field(..., description="Emotion classification results")
    processing_time: float = Field(..., description="Total processing time in seconds")


# Emotion labels used by the model
EMOTION_LABELS = [
    "joy",
    "sadness", 
    "anger",
    "fear",
    "surprise",
    "disgust",
    "neutral"
]

# Emotion label to emoji mapping
EMOTION_EMOJIS = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
    "disgust": "🤢",
    "neutral": "😐"
}
