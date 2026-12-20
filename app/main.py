"""QuizAI backend entry point.

Endpoints:
  GET  /healthz                  server state and whether a key is configured
  POST /api/v1/questions/analyze one photo in, one question and decision out
"""

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from app.api.routes.questions import router as questions_router
from app.core.config import Settings, get_settings
from app.core.errors import AppError, app_error_handler

app = FastAPI(
    title="QuizAI backend",
    version="0.5.0",
    description="Reads one quiz question from a photo and decides whether to answer or ask the user.",
)

app.add_exception_handler(AppError, app_error_handler)
app.include_router(questions_router)


class HealthResponse(BaseModel):
    status: str
    provider: str
    configured: bool
    model: str


@app.get("/healthz", summary="Health check", tags=["meta"])
def healthz(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Say that the server is up, and which model it would use.

    `configured` is a true/false flag. The key itself is never included.
    """
    return HealthResponse(
        status="ok",
        provider=settings.ai_provider,
        configured=settings.ai_configured,
        model=settings.ai_model,
    )
