"""
FastAPI application entry point for Speech-to-Text → Text Emotion Classifier
"""
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from app.api.routes import api_router
from app.core.config import settings
from app.core.logging import setup_logging
from app.dependencies import (
    get_emotion_classifier, 
    get_stt_adapter, 
    set_emotion_classifier, 
    set_stt_adapter,
    EmotionClassifier,
    STTAdapter
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for model loading and cleanup"""
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("Starting application...")
    
    try:
        # Load models
        logger.info("Loading emotion classifier model...")
        emotion_classifier = EmotionClassifier()
        await emotion_classifier.load_model()
        set_emotion_classifier(emotion_classifier)
        
        logger.info("Loading STT adapter...")
        stt_adapter = STTAdapter()
        await stt_adapter.load_model()
        set_stt_adapter(stt_adapter)
        
        logger.info("Application startup complete")
        
        yield
        
    except Exception as e:
        logger.error(f"Failed to start application: {e}")
        raise
    finally:
        logger.info("Shutting down application...")
        emotion_classifier = get_emotion_classifier()
        stt_adapter = get_stt_adapter()
        if emotion_classifier:
            await emotion_classifier.cleanup()
        if stt_adapter:
            await stt_adapter.cleanup()


def create_app() -> FastAPI:
    """Create and configure FastAPI application"""
    
    app = FastAPI(
        title="Speech-to-Text → Text Emotion Classifier",
        description="Production-ready API for speech transcription and emotion classification",
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan
    )
    
    # Security middleware
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=settings.ALLOWED_HOSTS
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    
    # Include API routes
    app.include_router(api_router, prefix="/api/v1")
    
    @app.get("/health")
    async def health_check() -> Dict[str, Any]:
        """Health check endpoint"""
        try:
            emotion_classifier = get_emotion_classifier()
            stt_adapter = get_stt_adapter()
            return {
                "status": "healthy",
                "version": "1.0.0",
                "models_loaded": {
                    "emotion_classifier": emotion_classifier is not None,
                    "stt_adapter": stt_adapter is not None
                }
            }
        except RuntimeError:
            return {
                "status": "starting",
                "version": "1.0.0",
                "models_loaded": {
                    "emotion_classifier": False,
                    "stt_adapter": False
                }
            }
    
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        """Global exception handler"""
        logger = logging.getLogger(__name__)
        logger.error(f"Unhandled exception: {exc}", exc_info=True)
        
        return JSONResponse(
            status_code=500,
            content={
                "error": "Internal server error",
                "message": "An unexpected error occurred"
            }
        )
    
    return app


# Create app instance
app = create_app()




if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.ENVIRONMENT == "development",
        log_level=settings.LOG_LEVEL.lower()
    )
