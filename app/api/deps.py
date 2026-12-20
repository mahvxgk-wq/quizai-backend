"""Shared dependencies."""

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.services.ai.base import AIProvider
from app.services.ai.registry import build_provider


def get_provider(settings: Settings = Depends(get_settings)) -> AIProvider:
    """The provider for this request. Tests replace this with a fake."""
    return build_provider(settings)
