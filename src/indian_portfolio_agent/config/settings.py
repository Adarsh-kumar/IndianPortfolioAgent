from __future__ import annotations

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="IPA_", env_file=".env", extra="ignore")

    # OpenRouter (OpenAI-compatible)
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    # High-performance 70B model for complex macro reasoning
    openrouter_model: str = "openai/gpt-oss-120b"
    openrouter_temperature: float = 0.2

    # Storage
    data_dir: str = "data"
    outputs_dir: str = "outputs"
    policy_docs_dir: str = "policy_docs"

    # Caching
    enable_cache: bool = True


_SETTINGS: Settings | None = None


def get_settings() -> Settings:
    global _SETTINGS
    if _SETTINGS is None:
        _SETTINGS = Settings()
    return _SETTINGS

