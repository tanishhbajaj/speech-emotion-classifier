"""
Pytest configuration and fixtures
"""
import pytest
import asyncio
from typing import AsyncGenerator, Generator
from unittest.mock import Mock, AsyncMock

from app.models.emotion_model import EmotionClassifier
from app.stt.adapter import STTAdapter


@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
async def mock_emotion_classifier() -> AsyncGenerator[EmotionClassifier, None]:
    """Mock emotion classifier for testing"""
    classifier = Mock(spec=EmotionClassifier)
    classifier.predict = AsyncMock(return_value=("joy", {"joy": 0.8, "sadness": 0.2}))
    classifier.predict_batch = AsyncMock(return_value=[("joy", {"joy": 0.8, "sadness": 0.2})])
    classifier.get_model_info = Mock(return_value={"model_name": "test-model"})
    classifier.get_available_emotions = Mock(return_value=["joy", "sadness"])
    classifier.load_model = AsyncMock()
    classifier.cleanup = AsyncMock()
    yield classifier


@pytest.fixture
async def mock_stt_adapter() -> AsyncGenerator[STTAdapter, None]:
    """Mock STT adapter for testing"""
    adapter = Mock(spec=STTAdapter)
    adapter.transcribe = AsyncMock(return_value={
        "text": "I am happy",
        "confidence": 0.95,
        "language": "en",
        "duration": 2.5
    })
    adapter.get_provider_info = Mock(return_value={"provider": "whisper"})
    adapter.load_model = AsyncMock()
    adapter.cleanup = AsyncMock()
    yield adapter
