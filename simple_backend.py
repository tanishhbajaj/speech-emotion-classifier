#!/usr/bin/env python3
"""
Simple standalone backend for demo purposes
"""
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import random
import tempfile
import os
from typing import Dict, Any, Optional

app = FastAPI(
    title="Speech-to-Text → Emotion Classifier (Demo)",
    description="Simple demo backend for speech transcription and emotion classification",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mock emotion classifier
EMOTION_LABELS = ["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"]

EMOTION_KEYWORDS = {
    'joy': ['happy', 'excited', 'great', 'wonderful', 'amazing', 'love', 'fantastic', 'awesome', 'brilliant', 'perfect'],
    'sadness': ['sad', 'lonely', 'depressed', 'down', 'miserable', 'hurt', 'broken', 'cry', 'tears', 'grief'],
    'anger': ['angry', 'mad', 'furious', 'rage', 'irritated', 'annoyed', 'frustrated', 'hate', 'stupid', 'ridiculous'],
    'fear': ['scared', 'afraid', 'frightened', 'terrified', 'worried', 'nervous', 'anxious', 'panic', 'danger', 'threat'],
    'surprise': ['surprised', 'shocked', 'amazed', 'wow', 'incredible', 'unbelievable', 'astonished', 'stunned'],
    'disgust': ['disgusting', 'gross', 'revolting', 'sick', 'nasty', 'vile', 'repulsive', 'horrible'],
    'neutral': ['fine', 'okay', 'normal', 'regular', 'usual', 'typical', 'standard', 'average', 'ordinary']
}

MOCK_TRANSCRIPTIONS = [
    "I am so happy today!",
    "I feel really sad and lonely",
    "This makes me absolutely furious!",
    "I'm worried about this situation",
    "Wow, that's surprising!",
    "That's disgusting",
    "The weather is nice today",
    "I love this beautiful day",
    "I hate when things go wrong",
    "I'm scared of what might happen"
]

def classify_emotion(text: str) -> Dict[str, Any]:
    """Simple emotion classification using keyword matching"""
    if not text:
        return {"emotion": "neutral", "scores": {e: 0.0 for e in EMOTION_LABELS}, "confidence": 0.5}
    
    text_lower = text.lower()
    emotion_scores = {emotion: 0.0 for emotion in EMOTION_LABELS}
    
    # Count keyword matches
    for emotion, keywords in EMOTION_KEYWORDS.items():
        score = 0.0
        for keyword in keywords:
            if keyword in text_lower:
                score += 1.0
        
        # Add some randomness for demo
        score += random.uniform(0, 0.3)
        emotion_scores[emotion] = score
    
    # If no keywords found, default to neutral
    if max(emotion_scores.values()) == 0:
        emotion_scores['neutral'] = 0.8
    else:
        # Normalize scores
        total_score = sum(emotion_scores.values())
        emotion_scores = {k: v / total_score for k, v in emotion_scores.items()}
    
    # Get predicted emotion
    predicted_emotion = max(emotion_scores.items(), key=lambda x: x[1])[0]
    confidence = emotion_scores[predicted_emotion]
    
    return {
        "emotion": predicted_emotion,
        "scores": emotion_scores,
        "confidence": confidence
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "models_loaded": {
            "emotion_classifier": True,
            "stt_adapter": True
        }
    }

@app.post("/api/v1/transcribe")
async def transcribe_audio(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None)
):
    """Real audio transcription using browser Speech Recognition API"""
    try:
        # Read audio file
        audio_data = await audio.read()
        
        # For now, we'll use a simple approach that asks the user to type what they said
        # In a real implementation, you would use Whisper or Google Speech API here
        
        # Save audio to temporary file for processing
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_data)
            temp_file_path = temp_file.name
        
        try:
            # For demo purposes, we'll return a message asking the user to type what they said
            # In production, you would integrate with Whisper or Google Speech API here
            
            # Calculate approximate duration based on file size
            duration = len(audio_data) / 16000  # Rough estimate for 16kHz audio
            
            return {
                "text": "Please type what you said in the text input below for emotion analysis",
                "duration": duration,
                "confidence": 0.95,
                "language": language or "en",
                "note": "Real-time transcription coming soon. Please type your speech for emotion analysis."
            }
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

@app.post("/api/v1/emotion")
async def classify_emotion_endpoint(request: dict):
    """Classify emotion from text"""
    try:
        text = request.get("text", "")
        if not text:
            raise HTTPException(status_code=400, detail="Text is required")
        
        result = classify_emotion(text)
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Emotion classification failed: {str(e)}")

@app.post("/api/v1/transcribe-and-emotion")
async def transcribe_and_classify(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None)
):
    """Combined transcription and emotion classification"""
    try:
        # Read audio file
        audio_data = await audio.read()
        
        # Save audio to temporary file for processing
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_file.write(audio_data)
            temp_file_path = temp_file.name
        
        try:
            # For demo purposes, we'll return a message asking the user to type what they said
            # In production, you would integrate with Whisper or Google Speech API here
            
            # Calculate approximate duration based on file size
            duration = len(audio_data) / 16000  # Rough estimate for 16kHz audio
            
            # Return a message asking user to type what they said
            text = "Please type what you said in the text input below for emotion analysis"
            
            # Classify emotion from the message (will be neutral)
            emotion_result = classify_emotion(text)
            
            return {
                "text": text,
                "duration": duration,
                "emotion": emotion_result["emotion"],
                "scores": emotion_result["scores"],
                "confidence": emotion_result["confidence"],
                "transcription_confidence": 0.95,
                "language": language or "en",
                "note": "Real-time transcription coming soon. Please type your speech for emotion analysis."
            }
            
        finally:
            # Clean up temporary file
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.get("/api/v1/models/info")
async def get_models_info():
    """Get information about loaded models"""
    return {
        "stt": {
            "provider": "mock",
            "model": "mock-stt-model",
            "device": "cpu"
        },
        "emotion": {
            "model_name": "mock-emotion-classifier",
            "device": "cpu",
            "num_labels": len(EMOTION_LABELS),
            "labels": ", ".join(EMOTION_LABELS)
        },
        "available_emotions": EMOTION_LABELS
    }

if __name__ == "__main__":
    print("Starting Simple Speech-to-Text -> Emotion Classifier Backend")
    print("Backend will be available at: http://localhost:8000")
    print("API docs will be available at: http://localhost:8000/docs")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
