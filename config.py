from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    openai_api_key: str
    tavily_api_key: str
    openai_model: str = "gpt-4o-mini"
    max_completion_tokens: int = 1500
    temperature: float = 0.2
    default_max_results: int = 5

    # Timeouts (seconds)
    request_timeout: int = 60
    search_timeout: float = 15.0
    query_expansion_timeout: float = 10.0

    # Result cache
    cache_ttl: int = 300        # seconds before a cached result expires
    cache_max_size: int = 200   # max number of cached queries

    # Rate limiting
    rate_limit_per_minute: int = 10

    # Logging
    log_level:  str = "INFO"   # DEBUG | INFO | WARNING | ERROR
    log_format: str = "text"   # "text" (local) | "json" (production / Docker)

    # Redis (optional — set to enable shared cache across workers)
    # Example: redis://localhost:6379  or  redis://:password@host:6379
    redis_url: str | None = None


@lru_cache()
def get_settings() -> Settings:
    return Settings()