"""Settings read from environment variables and from backend/.env.

API keys are only ever read here. They are never sent to a client and never logged.

The provider is chosen with AI_PROVIDER: OpenRouter or OpenAI. Gemini is planned, so its key
fields stay empty until then.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ folder: config.py -> core -> app -> backend
BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Which provider to use: "openrouter" or "openai". "gemini" is planned.
    ai_provider: str = "openrouter"

    # OpenRouter. The model must stay a free variant; the app never falls back to a paid model.
    openrouter_api_key: str = ""
    openrouter_model: str = "google/gemma-4-31b-it:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # OpenAI. The key is used only on the server and is never sent to a client.
    openai_api_key: str = ""
    openai_model: str = "gpt-5.4-mini"
    openai_base_url: str = "https://api.openai.com/v1"

    # Reserved for the later Gemini provider. Not used while ai_provider is openrouter.
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"

    # Limits.
    max_image_bytes: int = 8 * 1024 * 1024
    ai_timeout_seconds: float = 30.0
    ai_max_output_tokens: int = 700

    def api_key_for(self, provider: str) -> str:
        """The key for one provider. NEVER log or return the result to a client."""
        name = provider.strip().lower()
        if name == "openrouter":
            return self.openrouter_api_key.strip()
        if name == "openai":
            return self.openai_api_key.strip()
        if name == "gemini":
            return self.gemini_api_key.strip()
        return ""

    @property
    def ai_configured(self) -> bool:
        """True when a key exists for the active provider. Never returns the key."""
        return bool(self.api_key_for(self.ai_provider))

    @property
    def ai_model(self) -> str:
        name = self.ai_provider.strip().lower()
        if name == "openrouter":
            return self.openrouter_model
        if name == "openai":
            return self.openai_model
        if name == "gemini":
            return self.gemini_model
        return ""


@lru_cache
def get_settings() -> Settings:
    """One cached Settings object per process. Tests override this dependency."""
    return Settings()
