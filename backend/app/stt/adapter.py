"""
Speech-to-Text adapter with support for multiple STT providers
"""
import asyncio
import logging
import tempfile
import os
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import torch
import whisper
from app.core.config import settings


logger = logging.getLogger(__name__)


class STTProvider(ABC):
    """Abstract base class for STT providers"""
    
    @abstractmethod
    async def transcribe(self, audio_data: bytes, language: Optional[str] = None) -> Dict[str, Any]:
        """
        Transcribe audio to text
        
        Args:
            audio_data: Raw audio bytes
            language: Optional language code
            
        Returns:
            Dict with 'text', 'confidence', 'language', 'duration'
        """
        pass
    
    @abstractmethod
    async def load_model(self) -> None:
        """Load the STT model"""
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        """Clean up model resources"""
        pass


class WhisperSTTProvider(STTProvider):
    """Whisper-based STT provider"""
    
    def __init__(self):
        self.model = None
        self.model_name = settings.STT_MODEL
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    async def load_model(self) -> None:
        """Load Whisper model"""
        try:
            logger.info(f"Loading Whisper model: {self.model_name}")
            logger.info(f"Using device: {self.device}")
            
            # Load model in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            self.model = await loop.run_in_executor(
                None, 
                whisper.load_model, 
                self.model_name, 
                self.device
            )
            
            logger.info("Whisper model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load Whisper model: {e}")
            raise
    
    async def transcribe(self, audio_data: bytes, language: Optional[str] = None) -> Dict[str, Any]:
        """Transcribe audio using Whisper"""
        if not self.model:
            raise RuntimeError("Whisper model not loaded")
        
        try:
            # Save audio to temporary file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_file.write(audio_data)
                temp_file_path = temp_file.name
            
            try:
                # Run transcription in thread pool
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(
                    None,
                    self._transcribe_file,
                    temp_file_path,
                    language
                )
                
                return result
                
            finally:
                # Clean up temporary file
                if os.path.exists(temp_file_path):
                    os.unlink(temp_file_path)
                    
        except Exception as e:
            logger.error(f"Whisper transcription failed: {e}")
            raise
    
    def _transcribe_file(self, file_path: str, language: Optional[str] = None) -> Dict[str, Any]:
        """Transcribe audio file (runs in thread pool)"""
        # Configure transcription options
        options = {
            "language": language,
            "task": "transcribe",
            "fp16": self.device == "cuda"
        }
        
        # Remove None values
        options = {k: v for k, v in options.items() if v is not None}
        
        # Transcribe
        result = self.model.transcribe(file_path, **options)
        
        return {
            "text": result["text"].strip(),
            "confidence": None,  # Whisper doesn't provide confidence scores
            "language": result.get("language", language),
            "duration": result.get("segments", [{}])[0].get("end", 0) if result.get("segments") else 0
        }
    
    async def cleanup(self) -> None:
        """Clean up Whisper model resources"""
        try:
            if self.model:
                del self.model
            
            # Clear GPU memory
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            logger.info("Whisper model cleanup completed")
            
        except Exception as e:
            logger.error(f"Error during Whisper cleanup: {e}")


class GoogleSTTProvider(STTProvider):
    """Google Cloud Speech-to-Text provider (placeholder)"""
    
    def __init__(self):
        self.client = None
        
    async def load_model(self) -> None:
        """Load Google STT client"""
        # This would initialize Google Cloud Speech client
        # For now, just log that it's not implemented
        logger.warning("Google STT provider not implemented")
        raise NotImplementedError("Google STT provider not implemented")
    
    async def transcribe(self, audio_data: bytes, language: Optional[str] = None) -> Dict[str, Any]:
        """Transcribe using Google Cloud Speech"""
        raise NotImplementedError("Google STT provider not implemented")
    
    async def cleanup(self) -> None:
        """Clean up Google STT resources"""
        pass


class BrowserSTTProvider(STTProvider):
    """Browser Speech Recognition API provider (placeholder)"""
    
    def __init__(self):
        pass
        
    async def load_model(self) -> None:
        """Browser STT doesn't need server-side model loading"""
        logger.info("Browser STT provider initialized (client-side only)")
    
    async def transcribe(self, audio_data: bytes, language: Optional[str] = None) -> Dict[str, Any]:
        """Browser STT is handled client-side"""
        raise NotImplementedError("Browser STT is handled client-side")
    
    async def cleanup(self) -> None:
        """No cleanup needed for browser STT"""
        pass


class STTAdapter:
    """Adapter for different STT providers"""
    
    def __init__(self):
        self.provider: Optional[STTProvider] = None
        self.provider_name = "whisper"  # Default provider
        
    async def load_model(self) -> None:
        """Load the configured STT provider"""
        try:
            # Select provider based on configuration
            if self.provider_name == "whisper":
                self.provider = WhisperSTTProvider()
            elif self.provider_name == "google":
                self.provider = GoogleSTTProvider()
            elif self.provider_name == "browser":
                self.provider = BrowserSTTProvider()
            else:
                raise ValueError(f"Unknown STT provider: {self.provider_name}")
            
            # Load the provider
            await self.provider.load_model()
            
            logger.info(f"STT adapter loaded with provider: {self.provider_name}")
            
        except Exception as e:
            logger.error(f"Failed to load STT adapter: {e}")
            raise
    
    async def transcribe(self, audio_data: bytes, language: Optional[str] = None) -> Dict[str, Any]:
        """Transcribe audio using the configured provider"""
        if not self.provider:
            raise RuntimeError("STT provider not loaded")
        
        return await self.provider.transcribe(audio_data, language)
    
    async def cleanup(self) -> None:
        """Clean up STT adapter resources"""
        if self.provider:
            await self.provider.cleanup()
    
    def get_provider_info(self) -> Dict[str, str]:
        """Get information about the current provider"""
        return {
            "provider": self.provider_name,
            "model": settings.STT_MODEL if self.provider_name == "whisper" else "N/A",
            "device": "cuda" if torch.cuda.is_available() else "cpu"
        }
