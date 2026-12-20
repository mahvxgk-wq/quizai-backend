"""OpenAI provider using the Responses API.

Sends one image and one prompt to one OpenAI model and returns one question.
There is no fallback model and no retry inside this provider.
"""

import base64
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx

from app.core.config import Settings
from app.prompts.question_prompt import SYSTEM_PROMPT, USER_PROMPT
from app.services.ai.base import AIProviderError, QuestionAnalysis
from app.services.ai.parsing import analysis_from_payload, parse_json_object, trim

# Strict JSON schema for the shared question contract. All fields are required,
# as OpenAI structured outputs asks, and a null question is allowed when unreadable.
QUESTION_FORMAT: dict[str, Any] = {
    "type": "json_schema",
    "name": "question_analysis",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "readable": {"type": "boolean"},
            "reason": {"type": "string"},
            "question": {
                "type": ["object", "null"],
                "properties": {
                    "text": {"type": "string"},
                    "choices": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "needs_user_input": {"type": "boolean"},
                    "selected_answer_index": {"type": ["integer", "null"]},
                    "explanation": {"type": "string"},
                },
                "required": [
                    "text",
                    "choices",
                    "needs_user_input",
                    "selected_answer_index",
                    "explanation",
                ],
                "additionalProperties": False,
            },
        },
        "required": ["readable", "reason", "question"],
        "additionalProperties": False,
    },
}


class OpenAIProvider:
    """Reads a question from a photo with an OpenAI Responses API model."""

    name = "openai"

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._http = http_client

    @asynccontextmanager
    async def _client(self) -> AsyncIterator[httpx.AsyncClient]:
        """Use the injected client in tests, or a short-lived client in production."""
        if self._http is not None:
            yield self._http
        else:
            async with httpx.AsyncClient() as client:
                yield client

    async def analyze_question(self, image: bytes, mime: str) -> QuestionAnalysis:
        key = self._settings.api_key_for(self.name)
        if not key:
            raise AIProviderError(
                "provider_not_configured",
                "No AI provider key is set on the server.",
                503,
            )

        model = self._settings.openai_model.strip()
        if not model:
            raise AIProviderError(
                "provider_not_configured",
                "No OpenAI model is set on the server.",
                503,
            )

        data_url = f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"
        payload: dict[str, Any] = {
            "model": model,
            "instructions": SYSTEM_PROMPT,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": USER_PROMPT},
                        {"type": "input_image", "image_url": data_url},
                    ],
                }
            ],
            "text": {"format": QUESTION_FORMAT},
            "max_output_tokens": self._settings.ai_max_output_tokens,
            "store": False,
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        url = f"{self._settings.openai_base_url.rstrip('/')}/responses"

        try:
            async with self._client() as client:
                response = await client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=self._settings.ai_timeout_seconds,
                )
        except httpx.TimeoutException as exc:
            raise AIProviderError(
                "provider_timeout",
                "The AI model took too long. Try again.",
                504,
            ) from exc
        except httpx.HTTPError as exc:
            raise AIProviderError(
                "provider_error",
                "The server could not reach the AI provider.",
                502,
            ) from exc

        if response.status_code != 200:
            raise self._error_for(response)

        return self._parse(response, model)

    def _error_for(self, response: httpx.Response) -> AIProviderError:
        status = response.status_code
        provider_message = trim(_provider_message(response))
        provider_error_code = _error_field(response, "code")
        provider_error_type = _error_field(response, "type")
        detail: dict[str, Any] = {"provider_status": status}
        if provider_message:
            detail["provider_message"] = provider_message
        if provider_error_code:
            detail["provider_error_code"] = provider_error_code
        if provider_error_type:
            detail["provider_error_type"] = provider_error_type

        if status == 402 or (
            status == 429 and provider_error_code == "insufficient_quota"
        ):
            return AIProviderError(
                "provider_payment_required",
                "The AI provider account needs credits for this request.",
                503,
                detail,
            )
        if status == 429:
            return AIProviderError(
                "provider_rate_limited",
                "The AI provider is busy or the limit is reached. Try again later.",
                429,
                detail,
                retry_after_seconds=_retry_after(response),
            )
        if status == 404:
            return AIProviderError(
                "model_unavailable",
                "The model is not available for this account.",
                503,
                detail,
            )
        if status in (401, 403):
            return AIProviderError(
                "provider_auth_failed",
                "The AI provider rejected the server key.",
                503,
                detail,
            )
        if status == 400:
            return AIProviderError(
                "provider_rejected_request",
                "The AI provider rejected the request. The photo or the model settings may not fit.",
                502,
                detail,
            )
        return AIProviderError(
            "provider_error",
            "The AI provider returned an error.",
            502,
            detail,
        )

    def _parse(self, response: httpx.Response, model: str) -> QuestionAnalysis:
        try:
            body = response.json()
        except ValueError as exc:
            raise AIProviderError(
                "invalid_model_output",
                "The AI model sent a response that is not JSON.",
                502,
            ) from exc

        if not isinstance(body, dict):
            raise AIProviderError(
                "invalid_model_output",
                "The AI model sent an empty response.",
                502,
            )

        if body.get("status") == "incomplete":
            detail = None
            incomplete = body.get("incomplete_details")
            if isinstance(incomplete, dict):
                reason = trim(str(incomplete.get("reason") or ""))
                if reason:
                    detail = {"reason": reason}
            raise AIProviderError(
                "invalid_model_output",
                "The AI model did not finish its response.",
                502,
                detail,
            )

        parts: list[str] = []
        refusal = ""
        output = body.get("output")
        if isinstance(output, list):
            for item in output:
                if not isinstance(item, dict) or item.get("type") != "message":
                    continue
                content = item.get("content")
                if not isinstance(content, list):
                    continue
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    kind = part.get("type")
                    if kind == "output_text":
                        parts.append(str(part.get("text") or ""))
                    elif kind == "refusal":
                        refusal = trim(str(part.get("refusal") or "")) or "Refused."

        if refusal and not parts:
            raise AIProviderError(
                "invalid_model_output",
                "The AI model refused to read the photo.",
                502,
                {"reason": refusal},
            )

        text = "".join(parts)
        if not text.strip():
            raise AIProviderError(
                "invalid_model_output",
                "The AI model sent an empty response.",
                502,
            )

        data = parse_json_object(text)

        return analysis_from_payload(
            data,
            provider=self.name,
            model=str(body.get("model") or model),
            usage=_usage(body.get("usage")),
        )


def _usage(raw: Any) -> dict[str, int]:
    """Map Responses API token names to the names in the QuizAI contract."""
    if not isinstance(raw, dict):
        return {}
    usage: dict[str, int] = {}
    for source, target in (
        ("input_tokens", "prompt_tokens"),
        ("output_tokens", "completion_tokens"),
        ("total_tokens", "total_tokens"),
    ):
        value = raw.get(source)
        if isinstance(value, int) and not isinstance(value, bool):
            usage[target] = value
    if (
        "total_tokens" not in usage
        and "prompt_tokens" in usage
        and "completion_tokens" in usage
    ):
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    return usage


def _provider_message(response: httpx.Response) -> str:
    """A short message from the provider, for diagnosis. Never the request headers."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:300]
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or "")
        if isinstance(error, str):
            return error
    return ""


def _error_field(response: httpx.Response, name: str) -> str:
    """One safe error field from the provider body, when it sent one."""
    try:
        body = response.json()
    except ValueError:
        return ""
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return ""
    value = error.get(name)
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        return trim(str(value))
    return ""


def _retry_after(response: httpx.Response) -> int | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0, int(value))
    except ValueError:
        return None
