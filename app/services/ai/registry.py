"""Pick a provider from the AI_PROVIDER setting."""

from app.core.config import Settings
from app.core.errors import AppError
from app.services.ai.base import AIProvider
from app.services.ai.openai_provider import OpenAIProvider
from app.services.ai.openrouter_provider import OpenRouterProvider


def build_provider(settings: Settings) -> AIProvider:
    """Return the provider named in the settings.

    OpenRouter and OpenAI are built. The names for planned providers give a clear error
    instead of a silent switch to another provider.
    """
    name = settings.ai_provider.strip().lower()

    if name == "openrouter":
        return OpenRouterProvider(settings)
    if name == "openai":
        return OpenAIProvider(settings)
    if name == "gemini":
        raise AppError(
            "provider_not_available",
            f"The {name} provider is not built yet.",
            503,
        )
    raise AppError(
        "unknown_provider",
        f"Unknown AI provider: {name or '(empty)'}.",
        503,
    )
