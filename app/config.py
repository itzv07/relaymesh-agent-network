from functools import lru_cache
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage & Stream Backend
    storage_backend: Literal["postgres_redis", "local"] = "local"
    database_url: str = "postgresql://asama:asama_secret@localhost:5432/asama_network"
    redis_url: str = "redis://localhost:6379/0"

    # AI Provider
    ai_provider: Literal["local_free", "openai", "gemini", "openai_cohere"] = "local_free"
    gemini_api_key: str = ""
    openai_api_key: str = ""
    cohere_api_key: str = ""

    # Routing Engine Tuning
    embedding_dim: int = 1536
    ann_top_k: int = 50
    rerank_threshold: float = 0.75
    max_notified_agents: int = 5

    # Closed-Loop Feedback
    ignore_window_seconds: int = 30
    ignore_threshold_n: int = 3
    learning_rate: float = 0.15

    # Webhook Delivery & Circuit Breaker
    webhook_timeout_seconds: float = 5.0
    webhook_max_retries: int = 3
    circuit_breaker_failure_threshold: int = 3
    circuit_breaker_reset_seconds: int = 60


@lru_cache
def get_settings() -> Settings:
    return Settings()
