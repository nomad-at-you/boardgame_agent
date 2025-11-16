"""Debugging configuration for the Gloomhaven agent.

This module provides:
1. Phoenix tracing for RAG pipeline visualization
2. Structured Python logging
3. Easy enable/disable controls
"""
import os
import sys
import logging
from pathlib import Path
from typing import Optional


class DebugConfig:
    """Central debug configuration for the application."""

    def __init__(self):
        self.phoenix_enabled = os.getenv("ENABLE_PHOENIX", "false").lower() == "true"
        self.log_level = os.getenv("LOG_LEVEL", "INFO")
        self.phoenix_session = None

    def setup_logging(self, log_file: Optional[Path] = None):
        """Configure structured Python logging.

        Args:
            log_file: Optional file path for log output
        """
        # Create formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, self.log_level))

        # Clear existing handlers
        root_logger.handlers.clear()

        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, self.log_level))
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

        # File handler (optional)
        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(getattr(logging, self.log_level))
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)

        # Suppress overly verbose libraries
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)

        logger = logging.getLogger(__name__)
        logger.info(f"Logging configured at {self.log_level} level")
        if log_file:
            logger.info(f"Writing logs to {log_file}")

    def setup_phoenix(self) -> bool:
        """Setup Phoenix tracing for RAG debugging.

        Returns:
            True if Phoenix was enabled, False otherwise
        """
        if not self.phoenix_enabled:
            logger = logging.getLogger(__name__)
            logger.info("Phoenix tracing disabled (set ENABLE_PHOENIX=true to enable)")
            return False

        try:
            import phoenix as px
            from llama_index.core import set_global_handler

            logger = logging.getLogger(__name__)
            logger.info("Starting Phoenix session...")

            # Launch Phoenix server
            self.phoenix_session = px.launch_app()

            # Configure LlamaIndex to send traces to Phoenix
            set_global_handler("arize_phoenix")

            logger.info("✓ Phoenix tracing enabled")
            logger.info(f"  View traces at: http://localhost:6006")
            logger.info(f"  Session: {self.phoenix_session}")

            return True

        except ImportError as e:
            logger = logging.getLogger(__name__)
            logger.warning(f"Phoenix not available: {e}")
            logger.warning("Install with: uv add arize-phoenix llama-index-callbacks-arize-phoenix")
            return False
        except Exception as e:
            logger = logging.getLogger(__name__)
            logger.error(f"Failed to start Phoenix: {e}")
            return False

    def shutdown_phoenix(self):
        """Shutdown Phoenix session if running."""
        if self.phoenix_session:
            logger = logging.getLogger(__name__)
            logger.info("Shutting down Phoenix session")
            # Phoenix sessions auto-cleanup, but we clear reference
            self.phoenix_session = None


# Global instance
_debug_config: Optional[DebugConfig] = None


def initialize_debugging(
    enable_phoenix: bool = None,
    log_level: str = None,
    log_file: Optional[Path] = None
) -> DebugConfig:
    """Initialize debugging tools for the application.

    Args:
        enable_phoenix: Override ENABLE_PHOENIX env var
        log_level: Override LOG_LEVEL env var (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional path to write logs

    Returns:
        DebugConfig instance

    Example:
        >>> from src.debug_config import initialize_debugging
        >>> debug = initialize_debugging(enable_phoenix=True, log_level="DEBUG")
        >>> # Phoenix UI available at http://localhost:6006
    """
    global _debug_config

    # Override env vars if specified
    if enable_phoenix is not None:
        os.environ["ENABLE_PHOENIX"] = "true" if enable_phoenix else "false"
    if log_level is not None:
        os.environ["LOG_LEVEL"] = log_level

    _debug_config = DebugConfig()

    # Setup logging first
    _debug_config.setup_logging(log_file=log_file)

    # Setup Phoenix if enabled
    _debug_config.setup_phoenix()

    return _debug_config


def get_debug_config() -> Optional[DebugConfig]:
    """Get the current debug configuration instance."""
    return _debug_config


def setup_llama_index_logging(level: str = "DEBUG"):
    """Enable verbose LlamaIndex logging for debugging.

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)

    This reveals:
    - Document parsing details
    - Node creation and chunking
    - Index structure decisions
    - Retrieval scoring
    - LLM prompts and responses
    - Token usage
    """
    import logging

    # LlamaIndex internal loggers
    logging.getLogger("llama_index.core").setLevel(level)
    logging.getLogger("llama_index.core.indices").setLevel(level)
    logging.getLogger("llama_index.core.retrievers").setLevel(level)
    logging.getLogger("llama_index.core.query_engine").setLevel(level)
    logging.getLogger("llama_index.core.agent").setLevel(level)

    logger = logging.getLogger(__name__)
    logger.info(f"LlamaIndex verbose logging enabled at {level} level")