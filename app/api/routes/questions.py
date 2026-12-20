"""Photo to question and answer."""

import uuid

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.deps import get_provider
from app.core.config import Settings, get_settings
from app.models.question import AnalyzeResponse, QuestionPayload, Usage
from app.services.ai.base import AIProvider
from app.services.question_service import QuestionService

router = APIRouter(prefix="/api/v1", tags=["questions"])


@router.post(
    "/questions/analyze",
    response_model=AnalyzeResponse,
    summary="Read and answer one question from a photo",
)
async def analyze_question(
    image: UploadFile = File(..., description="JPEG, PNG or WebP photo of one question."),
    settings: Settings = Depends(get_settings),
    provider: AIProvider = Depends(get_provider),
) -> AnalyzeResponse:
    """Send the photo to the AI provider and return the question and decision.

    The photo is not stored. It is passed to the provider once and then dropped.
    """
    data = await image.read()
    analysis = await QuestionService(settings).analyze(
        provider,
        data,
        image.content_type or "",
    )

    prompt_tokens = int(analysis.usage.get("prompt_tokens", 0) or 0)
    completion_tokens = int(analysis.usage.get("completion_tokens", 0) or 0)
    total_tokens = int(analysis.usage.get("total_tokens", 0) or 0) or (
        prompt_tokens + completion_tokens
    )

    return AnalyzeResponse(
        request_id=uuid.uuid4().hex,
        provider=analysis.provider,
        model=analysis.model,
        question=QuestionPayload(
            text=analysis.text,
            choices=analysis.choices,
            selected_answer_index=analysis.selected_answer_index,
            needs_user_input=analysis.needs_user_input,
            explanation=analysis.explanation,
        ),
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
    )
