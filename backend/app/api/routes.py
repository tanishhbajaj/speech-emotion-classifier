"""
API routes for Speech-to-Text → Text Emotion Classifier
"""
import logging
import time
from typing import List
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from fastapi.responses import JSONResponse

from app.dependencies import get_emotion_classifier, get_stt_adapter
from app.models.emotion_model_mock import MockEmotionClassifier as EmotionClassifier
from app.stt.adapter_mock import MockSTTAdapter as STTAdapter
from app.schemas.schemas import (
    TranscriptionResponse,
    EmotionRequest,
    EmotionResponse,
    CombinedResponse,
    BatchEmotionRequest,
    BatchEmotionResponse,
    ErrorResponse
)
from app.core.config import settings


logger = logging.getLogger(__name__)
api_router = APIRouter()


def validate_audio_file(file: UploadFile) -> None:
    """Validate uploaded audio file"""
    if not file.content_type or not file.content_type.startswith('audio/'):
        raise HTTPException(
            status_code=400,
            detail="File must be an audio file"
        )
    
    # Check file size
    if hasattr(file, 'size') and file.size and file.size > settings.MAX_AUDIO_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum size: {settings.MAX_AUDIO_SIZE} bytes"
        )


@api_router.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Bad request"},
        413: {"model": ErrorResponse, "description": "File too large"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    }
)
async def transcribe_audio(
    audio: UploadFile = File(..., description="Audio file to transcribe"),
    language: str = Form(None, description="Language code (optional)"),
    stt_adapter: STTAdapter = Depends(get_stt_adapter)
) -> TranscriptionResponse:
    """
    Transcribe audio to text using speech-to-text model
    """
    try:
        # Validate audio file
        validate_audio_file(audio)
        
        # Read audio data
        audio_data = await audio.read()
        
        if not audio_data:
            raise HTTPException(
                status_code=400,
                detail="Empty audio file"
            )
        
        logger.info(f"Transcribing audio file: {audio.filename} ({len(audio_data)} bytes)")
        
        # Transcribe audio
        start_time = time.time()
        result = await stt_adapter.transcribe(audio_data, language)
        processing_time = time.time() - start_time
        
        logger.info(f"Transcription completed in {processing_time:.2f}s")
        
        return TranscriptionResponse(
            text=result["text"],
            duration=result["duration"],
            confidence=result["confidence"],
            language=result["language"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Transcription failed: {e}")
        raise HTTPException(
            status_code=500,
            detail="Transcription failed"
        )


@api_router.post(
    "/emotion",
    response_model=EmotionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Bad request"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    }
)
async def classify_emotion(
    request: EmotionRequest,
    emotion_classifier: EmotionClassifier = Depends(get_emotion_classifier)
) -> EmotionResponse:
    """
    Classify emotion from text using the emotion classifier
    """
    try:
        logger.info(f"Classifying emotion for text: {request.text[:50]}...")
        
        # Classify emotion
        start_time = time.time()
        predicted_emotion, scores = await emotion_classifier.predict(request.text)
        processing_time = time.time() - start_time
        
        # Calculate confidence (highest score)
        confidence = scores[predicted_emotion]
        
        logger.info(f"Emotion classification completed in {processing_time:.2f}s: {predicted_emotion}")
        
        return EmotionResponse(
            emotion=predicted_emotion,
            scores=scores,
            confidence=confidence
        )
        
    except Exception as e:
        logger.error(f"Emotion classification failed: {e}")
        raise HTTPException(
            status_code=500,
            detail="Emotion classification failed"
        )


@api_router.post(
    "/transcribe-and-emotion",
    response_model=CombinedResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Bad request"},
        413: {"model": ErrorResponse, "description": "File too large"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    }
)
async def transcribe_and_classify_emotion(
    audio: UploadFile = File(..., description="Audio file to process"),
    language: str = Form(None, description="Language code (optional)"),
    stt_adapter: STTAdapter = Depends(get_stt_adapter),
    emotion_classifier: EmotionClassifier = Depends(get_emotion_classifier)
) -> CombinedResponse:
    """
    Transcribe audio and classify emotion in a single request
    """
    try:
        # Validate audio file
        validate_audio_file(audio)
        
        # Read audio data
        audio_data = await audio.read()
        
        if not audio_data:
            raise HTTPException(
                status_code=400,
                detail="Empty audio file"
            )
        
        logger.info(f"Processing audio file: {audio.filename} ({len(audio_data)} bytes)")
        
        start_time = time.time()
        
        # Step 1: Transcribe audio
        transcription_result = await stt_adapter.transcribe(audio_data, language)
        transcription_time = time.time() - start_time
        
        # Step 2: Classify emotion from transcribed text
        emotion_start_time = time.time()
        predicted_emotion, scores = await emotion_classifier.predict(transcription_result["text"])
        emotion_time = time.time() - emotion_start_time
        
        total_time = time.time() - start_time
        
        logger.info(f"Combined processing completed in {total_time:.2f}s "
                   f"(transcription: {transcription_time:.2f}s, emotion: {emotion_time:.2f}s)")
        
        return CombinedResponse(
            text=transcription_result["text"],
            duration=transcription_result["duration"],
            emotion=predicted_emotion,
            scores=scores,
            confidence=scores[predicted_emotion],
            transcription_confidence=transcription_result["confidence"],
            language=transcription_result["language"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Combined processing failed: {e}")
        raise HTTPException(
            status_code=500,
            detail="Processing failed"
        )


@api_router.post(
    "/emotion/batch",
    response_model=BatchEmotionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Bad request"},
        500: {"model": ErrorResponse, "description": "Internal server error"}
    }
)
async def classify_emotion_batch(
    request: BatchEmotionRequest,
    emotion_classifier: EmotionClassifier = Depends(get_emotion_classifier)
) -> BatchEmotionResponse:
    """
    Classify emotions for multiple texts in batch
    """
    try:
        logger.info(f"Batch emotion classification for {len(request.texts)} texts")
        
        # Classify emotions in batch
        start_time = time.time()
        predictions = await emotion_classifier.predict_batch(request.texts)
        processing_time = time.time() - start_time
        
        # Format results
        results = []
        for predicted_emotion, scores in predictions:
            confidence = scores[predicted_emotion]
            results.append(EmotionResponse(
                emotion=predicted_emotion,
                scores=scores,
                confidence=confidence
            ))
        
        logger.info(f"Batch emotion classification completed in {processing_time:.2f}s")
        
        return BatchEmotionResponse(
            results=results,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Batch emotion classification failed: {e}")
        raise HTTPException(
            status_code=500,
            detail="Batch emotion classification failed"
        )


@api_router.get("/models/info")
async def get_models_info(
    stt_adapter: STTAdapter = Depends(get_stt_adapter),
    emotion_classifier: EmotionClassifier = Depends(get_emotion_classifier)
) -> dict:
    """
    Get information about loaded models
    """
    try:
        return {
            "stt": stt_adapter.get_provider_info(),
            "emotion": emotion_classifier.get_model_info(),
            "available_emotions": emotion_classifier.get_available_emotions()
        }
    except Exception as e:
        logger.error(f"Failed to get models info: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to get models information"
        )
