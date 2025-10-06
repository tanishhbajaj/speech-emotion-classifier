"""
Dependency injection functions for FastAPI
"""
from app.models.emotion_model_mock import MockEmotionClassifier as EmotionClassifier
from app.stt.adapter_mock import MockSTTAdapter as STTAdapter

# Global model instances
emotion_classifier: EmotionClassifier = None
stt_adapter: STTAdapter = None


def get_emotion_classifier() -> EmotionClassifier:
    """Get the global emotion classifier instance"""
    if emotion_classifier is None:
        raise RuntimeError("Emotion classifier not loaded")
    return emotion_classifier


def get_stt_adapter() -> STTAdapter:
    """Get the global STT adapter instance"""
    if stt_adapter is None:
        raise RuntimeError("STT adapter not loaded")
    return stt_adapter


def set_emotion_classifier(classifier: EmotionClassifier) -> None:
    """Set the global emotion classifier instance"""
    global emotion_classifier
    emotion_classifier = classifier


def set_stt_adapter(adapter: STTAdapter) -> None:
    """Set the global STT adapter instance"""
    global stt_adapter
    stt_adapter = adapter
