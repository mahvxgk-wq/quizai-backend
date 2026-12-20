"""One error type for the whole API.

Every failure leaves the server in this shape, as agreed in docs/architecture.md:

    {"error": {"code": "image_too_large", "message": "Image must be 8 MB or smaller."}}

Extra keys are allowed for diagnosis (for example `provider_status`). API keys are never
included, and provider messages are trimmed before they go in.
"""

from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse


class AppError(Exception):
    """A planned failure. The handler turns it into the error shape."""

    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 400,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.detail = detail or {}


def error_body(code: str, message: str, detail: dict[str, Any] | None = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if detail:
        error.update(detail)
    return {"error": error}


async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=error_body(exc.code, exc.message, exc.detail),
    )
