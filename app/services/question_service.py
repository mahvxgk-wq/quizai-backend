"""Image checks, then one provider call.

The service never imports a provider directly: it receives one through the route.
"""

from app.core.config import Settings
from app.core.errors import AppError
from app.services.ai.base import AIProvider, AIProviderError, QuestionAnalysis

JPEG = "image/jpeg"
PNG = "image/png"
WEBP = "image/webp"


class QuestionService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def analyze(self, provider: AIProvider, image: bytes, content_type: str) -> QuestionAnalysis:
        mime = self._check_image(image, content_type)
        try:
            return await provider.analyze_question(image, mime)
        except AIProviderError as exc:
            raise AppError(exc.code, exc.message, exc.status_code, exc.detail) from exc

    def _check_image(self, image: bytes, content_type: str) -> str:
        if not image:
            raise AppError("empty_image", "The image is empty.", 422)

        limit = self._settings.max_image_bytes
        if len(image) > limit:
            megabytes = limit // (1024 * 1024)
            raise AppError(
                "image_too_large",
                f"Image must be {megabytes} MB or smaller.",
                413,
            )

        mime = (content_type or "").split(";")[0].strip().lower()
        if mime not in (JPEG, PNG, WEBP):
            raise AppError(
                "unsupported_media_type",
                "Send a JPEG, PNG or WebP image.",
                415,
            )
        if not _looks_like(mime, image):
            raise AppError(
                "invalid_image",
                "The file is not a readable image.",
                422,
            )
        return mime


def _looks_like(mime: str, image: bytes) -> bool:
    """Check the first bytes, so a text file cannot reach the model."""
    if mime == JPEG:
        return image.startswith(b"\xff\xd8\xff")
    if mime == PNG:
        return image.startswith(b"\x89PNG\r\n\x1a\n")
    if mime == WEBP:
        return image.startswith(b"RIFF") and image[8:12] == b"WEBP"
    return False
