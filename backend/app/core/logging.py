"""
Structured logging configuration
"""
import logging
import sys
from typing import Any, Dict
import json
from datetime import datetime

from app.core.config import settings


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging"""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON"""
        log_entry: Dict[str, Any] = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)
        
        # Add extra fields from record
        for key, value in record.__dict__.items():
            if key not in [
                "name", "msg", "args", "levelname", "levelno", "pathname",
                "filename", "module", "lineno", "funcName", "created",
                "msecs", "relativeCreated", "thread", "threadName",
                "processName", "process", "getMessage", "exc_info",
                "exc_text", "stack_info"
            ]:
                log_entry[key] = value
        
        return json.dumps(log_entry, default=str)


class SensitiveDataFilter(logging.Filter):
    """Filter to remove sensitive data from logs"""
    
    SENSITIVE_KEYS = {
        "password", "token", "key", "secret", "authorization", "cookie",
        "session", "credential", "api_key", "access_token", "refresh_token"
    }
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Filter sensitive data from log records"""
        # Remove sensitive data from message
        message = record.getMessage()
        for key in self.SENSITIVE_KEYS:
            if key.lower() in message.lower():
                # Replace with placeholder
                message = message.replace(key, f"[{key.upper()}_REDACTED]")
        
        # Update record message
        record.msg = message
        record.args = ()
        
        return True


def setup_logging() -> None:
    """Setup structured logging configuration"""
    
    # Create formatter
    formatter = JSONFormatter()
    
    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(SensitiveDataFilter())
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.LOG_LEVEL))
    root_logger.handlers.clear()
    root_logger.addHandler(console_handler)
    
    # Configure specific loggers
    loggers_to_configure = [
        "app",
        "uvicorn",
        "fastapi",
        "transformers",
        "torch",
        "whisper"
    ]
    
    for logger_name in loggers_to_configure:
        logger = logging.getLogger(logger_name)
        logger.setLevel(getattr(logging, settings.LOG_LEVEL))
        logger.handlers.clear()
        logger.addHandler(console_handler)
        logger.propagate = False
    
    # Suppress noisy loggers in production
    if settings.ENVIRONMENT == "production":
        logging.getLogger("transformers").setLevel(logging.WARNING)
        logging.getLogger("torch").setLevel(logging.WARNING)
        logging.getLogger("whisper").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Get a logger instance with the given name"""
    return logging.getLogger(name)
