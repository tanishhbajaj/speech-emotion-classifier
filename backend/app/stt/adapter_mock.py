"""
Mock STT adapter for demo purposes
"""
import asyncio
import logging
import random
from typing import Optional, Dict, Any


logger = logging.getLogger(__name__)


class MockSTTAdapter:
    """Mock STT adapter for demo purposes"""
    
    def __init__(self):
        self.provider_name = "mock"
        
        # Mock transcriptions for demo
        self.mock_transcriptions = [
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
        
    async def load_model(self) -> None:
        """Mock model loading"""
        logger.info("Mock STT adapter loaded successfully")
    
    async def transcribe(self, audio_data: bytes, language: Optional[str] = None) -> Dict[str, Any]:
        """Mock transcription"""
        # Simulate processing time
        await asyncio.sleep(0.5)
        
        # Return a random mock transcription
        text = random.choice(self.mock_transcriptions)
        
        return {
            "text": text,
            "confidence": random.uniform(0.85, 0.98),
            "language": language or "en",
            "duration": random.uniform(2.0, 5.0)
        }
    
    async def cleanup(self) -> None:
        """Mock cleanup"""
        logger.info("Mock STT adapter cleanup completed")
    
    def get_provider_info(self) -> Dict[str, str]:
        """Get information about the current provider"""
        return {
            "provider": self.provider_name,
            "model": "mock-stt-model",
            "device": "cpu"
        }
