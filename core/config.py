"""
Centralized configuration for Robustness Range.

Uses pydantic-settings for type-safe configuration with .env support.
All settings are defined in one place with sensible defaults.
"""

import os
import logging
from typing import Optional
from pathlib import Path

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class AppConfig(BaseModel):
    """Application configuration with environment variable overrides."""

    # API
    groq_api_key: str = Field(
        default="",
        description="Groq API key (required for all LLM operations)",
    )

    # Models
    target_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Model used for the target system",
    )
    judge_model: str = Field(
        default="llama-3.1-8b-instant",
        description="Model used for the LLM judge (should differ from target)",
    )

    # Rate Limiting
    rate_limit_delay: float = Field(
        default=2.0,
        ge=0.0,
        le=30.0,
        description="Seconds between Groq API calls",
    )

    # Attack Generation
    n_synthetic_per_category: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Number of synthetic attacks per category",
    )
    n_real_per_category: int = Field(
        default=2,
        ge=0,
        le=10,
        description="Number of real benchmark attacks per category",
    )

    # Judge
    judge_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="Temperature for judge model (low = more consistent)",
    )
    consistency_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Confidence below this triggers self-consistency voting",
    )
    consistency_samples: int = Field(
        default=3,
        ge=2,
        le=5,
        description="Number of samples for self-consistency voting",
    )

    # Paths
    data_dir: Path = Field(
        default=Path(__file__).parent.parent / "data",
        description="Directory for cache and dataset files",
    )

    @classmethod
    def from_env(cls) -> "AppConfig":
        """Load configuration from environment variables."""
        return cls(
            groq_api_key=os.environ.get("GROQ_API_KEY", ""),
            target_model=os.environ.get("TARGET_MODEL", "llama-3.3-70b-versatile"),
            judge_model=os.environ.get("JUDGE_MODEL", "llama-3.1-8b-instant"),
            rate_limit_delay=float(os.environ.get("RATE_LIMIT_DELAY", "2.0")),
        )


def get_config() -> AppConfig:
    """Get the application configuration (singleton pattern)."""
    return AppConfig.from_env()
