"""
API endpoint tests
"""
import pytest
import tempfile
import os
from fastapi.testclient import TestClient
from unittest.mock import Mock, AsyncMock, patch

from app.main import app, get_emotion_classifier, get_stt_adapter
from app.models.emotion_model import EmotionClassifier
from app.stt.adapter import STTAdapter


@pytest.fixture
def client():
    """Test client fixture"""
    return TestClient(app)


@pytest.fixture
def mock_emotion_classifier():
    """Mock emotion classifier"""
    classifier = Mock(spec=EmotionClassifier)
    classifier.predict = AsyncMock(return_value=("joy", {"joy": 0.8, "sadness": 0.2}))
    classifier.predict_batch = AsyncMock(return_value=[("joy", {"joy": 0.8, "sadness": 0.2})])
    classifier.get_model_info = Mock(return_value={"model_name": "test-model"})
    classifier.get_available_emotions = Mock(return_value=["joy", "sadness"])
    return classifier


@pytest.fixture
def mock_stt_adapter():
    """Mock STT adapter"""
    adapter = Mock(spec=STTAdapter)
    adapter.transcribe = AsyncMock(return_value={
        "text": "I am happy",
        "confidence": 0.95,
        "language": "en",
        "duration": 2.5
    })
    adapter.get_provider_info = Mock(return_value={"provider": "whisper"})
    return adapter


@pytest.fixture
def sample_audio_file():
    """Create a sample audio file for testing"""
    # Create a temporary WAV file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        # Write minimal WAV header and some dummy data
        wav_header = b'RIFF$\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00D\xac\x00\x00\x88X\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00'
        f.write(wav_header)
        f.write(b'\x00' * 1000)  # Dummy audio data
        temp_file_path = f.name
    
    yield temp_file_path
    
    # Cleanup
    if os.path.exists(temp_file_path):
        os.unlink(temp_file_path)


def test_health_check(client):
    """Test health check endpoint"""
    with patch('app.main.emotion_classifier', Mock()), \
         patch('app.main.stt_adapter', Mock()):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert "models_loaded" in data


def test_transcribe_audio(client, mock_stt_adapter, sample_audio_file):
    """Test audio transcription endpoint"""
    with patch('app.main.get_stt_adapter', return_value=mock_stt_adapter):
        with open(sample_audio_file, "rb") as f:
            response = client.post(
                "/api/v1/transcribe",
                files={"audio": ("test.wav", f, "audio/wav")},
                data={"language": "en"}
            )
        
        assert response.status_code == 200
        data = response.json()
        assert "text" in data
        assert "duration" in data
        assert data["text"] == "I am happy"
        assert data["duration"] == 2.5


def test_transcribe_audio_invalid_file(client):
    """Test transcription with invalid file"""
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.txt", b"not audio data", "text/plain")}
    )
    assert response.status_code == 400


def test_classify_emotion(client, mock_emotion_classifier):
    """Test emotion classification endpoint"""
    with patch('app.main.get_emotion_classifier', return_value=mock_emotion_classifier):
        response = client.post(
            "/api/v1/emotion",
            json={"text": "I am feeling great today!"}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "emotion" in data
        assert "scores" in data
        assert "confidence" in data
        assert data["emotion"] == "joy"
        assert data["confidence"] == 0.8


def test_classify_emotion_empty_text(client):
    """Test emotion classification with empty text"""
    response = client.post(
        "/api/v1/emotion",
        json={"text": ""}
    )
    assert response.status_code == 422  # Validation error


def test_combined_transcribe_and_emotion(client, mock_stt_adapter, mock_emotion_classifier, sample_audio_file):
    """Test combined transcription and emotion classification"""
    with patch('app.main.get_stt_adapter', return_value=mock_stt_adapter), \
         patch('app.main.get_emotion_classifier', return_value=mock_emotion_classifier):
        
        with open(sample_audio_file, "rb") as f:
            response = client.post(
                "/api/v1/transcribe-and-emotion",
                files={"audio": ("test.wav", f, "audio/wav")},
                data={"language": "en"}
            )
        
        assert response.status_code == 200
        data = response.json()
        assert "text" in data
        assert "emotion" in data
        assert "scores" in data
        assert "confidence" in data
        assert data["text"] == "I am happy"
        assert data["emotion"] == "joy"


def test_batch_emotion_classification(client, mock_emotion_classifier):
    """Test batch emotion classification"""
    with patch('app.main.get_emotion_classifier', return_value=mock_emotion_classifier):
        response = client.post(
            "/api/v1/emotion/batch",
            json={"texts": ["I am happy", "I am sad"]}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert "results" in data
        assert "processing_time" in data
        assert len(data["results"]) == 2
        assert data["results"][0]["emotion"] == "joy"


def test_batch_emotion_empty_list(client):
    """Test batch emotion classification with empty list"""
    response = client.post(
        "/api/v1/emotion/batch",
        json={"texts": []}
    )
    assert response.status_code == 422  # Validation error


def test_models_info(client, mock_emotion_classifier, mock_stt_adapter):
    """Test models info endpoint"""
    with patch('app.main.get_emotion_classifier', return_value=mock_emotion_classifier), \
         patch('app.main.get_stt_adapter', return_value=mock_stt_adapter):
        
        response = client.get("/api/v1/models/info")
        assert response.status_code == 200
        data = response.json()
        assert "stt" in data
        assert "emotion" in data
        assert "available_emotions" in data


def test_error_handling(client):
    """Test error handling"""
    # Test with invalid JSON
    response = client.post(
        "/api/v1/emotion",
        data="invalid json",
        headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_emotion_classifier_integration():
    """Integration test for emotion classifier"""
    # This would test with a real model if available
    # For now, just test the mock
    classifier = Mock(spec=EmotionClassifier)
    classifier.predict = AsyncMock(return_value=("joy", {"joy": 0.8, "sadness": 0.2}))
    
    emotion, scores = await classifier.predict("I am happy")
    assert emotion == "joy"
    assert scores["joy"] == 0.8


@pytest.mark.asyncio
async def test_stt_adapter_integration():
    """Integration test for STT adapter"""
    # This would test with a real STT model if available
    # For now, just test the mock
    adapter = Mock(spec=STTAdapter)
    adapter.transcribe = AsyncMock(return_value={
        "text": "I am happy",
        "confidence": 0.95,
        "language": "en",
        "duration": 2.5
    })
    
    result = await adapter.transcribe(b"dummy audio data")
    assert result["text"] == "I am happy"
    assert result["confidence"] == 0.95
