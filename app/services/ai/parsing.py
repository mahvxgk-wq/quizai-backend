"""Shared parsing and validation for model replies.

Both providers must return the same question contract. Keeping it in one place means
the answer and needs_user_input behavior is identical for every provider.
"""

import json
from typing import Any

from app.services.ai.base import AIProviderError, QuestionAnalysis


def parse_json_object(raw: str) -> dict[str, Any]:
    """Read the first JSON object, also when the model wrapped it in a code fence."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise AIProviderError(
            "invalid_model_output",
            "The AI model did not return valid JSON.",
            502,
        )
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise AIProviderError(
            "invalid_model_output",
            "The AI model did not return valid JSON.",
            502,
        ) from exc
    if not isinstance(data, dict):
        raise AIProviderError(
            "invalid_model_output",
            "The AI model did not return a JSON object.",
            502,
        )
    return data


def analysis_from_payload(
    data: dict[str, Any],
    *,
    provider: str,
    model: str,
    usage: dict[str, int],
) -> QuestionAnalysis:
    """Validate one model payload and turn it into the shared result type."""
    if data.get("readable") is False:
        reason = trim(str(data.get("reason") or ""))
        detail = {"reason": reason} if reason else None
        raise AIProviderError(
            "unreadable_image",
            "The photo does not show a question the model can read.",
            422,
            detail,
        )

    question = data.get("question")
    if not isinstance(question, dict):
        question = data

    text = str(question.get("text") or "").strip()
    raw_choices = question.get("choices")
    raw_choices = raw_choices if isinstance(raw_choices, list) else []
    choices = [trim(str(choice), 300) for choice in raw_choices if str(choice).strip()]

    if not text or len(choices) < 2:
        raise AIProviderError(
            "invalid_model_output",
            "The AI model did not return a question with choices.",
            502,
        )
    choices = choices[:4]

    explanation = trim(str(question.get("explanation") or ""))
    if not explanation:
        raise AIProviderError(
            "invalid_model_output",
            "The AI model did not return an explanation.",
            502,
        )

    needs_user_input = as_bool(question.get("needs_user_input"))
    if needs_user_input is None:
        raise AIProviderError(
            "invalid_model_output",
            "The AI model did not say whether user input is needed.",
            502,
        )

    selected: int | None = None
    if not needs_user_input:
        raw_index = question.get("selected_answer_index")
        if isinstance(raw_index, bool) or raw_index is None:
            raise AIProviderError(
                "invalid_model_output",
                "The AI model did not select an answer from the list.",
                502,
            )
        try:
            selected = int(raw_index)
        except (TypeError, ValueError) as exc:
            raise AIProviderError(
                "invalid_model_output",
                "The AI model did not select an answer from the list.",
                502,
            ) from exc
        if not 0 <= selected < len(choices):
            raise AIProviderError(
                "invalid_model_output",
                "The AI model selected an answer that is not in the list.",
                502,
            )

    return QuestionAnalysis(
        text=trim(text, 1000),
        choices=choices,
        selected_answer_index=selected,
        needs_user_input=needs_user_input,
        explanation=explanation,
        provider=provider,
        model=model,
        usage=usage,
    )


def as_bool(value: Any) -> bool | None:
    """Read a JSON boolean, also when a model sends it as a short string."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes"):
            return True
        if lowered in ("false", "no"):
            return False
    return None


def trim(text: str, limit: int = 300) -> str:
    return text.strip()[:limit]
