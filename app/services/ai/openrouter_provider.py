"""OpenRouter provider.

Sends one image and one prompt to a free OpenRouter model and returns one question.
There is no fallback: if this model cannot answer, the caller gets an error.
No paid model is ever tried.
"""

import base64
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx

from app.core.config import Settings
from app.prompts.question_prompt import SYSTEM_PROMPT, USER_PROMPT
from app.services.ai.base import AIProviderError, QuestionAnalysis
from app.services.ai.parsing import analysis_from_payload, parse_json_object, trim


class OpenRouterProvider:
    """Reads a question from a photo with an OpenRouter chat model."""

    name = "openrouter"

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

        model = self._settings.openrouter_model.strip()
        if not model.endswith(":free"):
            raise AIProviderError(
                "paid_model_disabled",
                "QuizAI only uses free OpenRouter models whose ID ends with :free.",
                503,
            )
        data_url = f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"
        payload: dict[str, Any] = {
            "model": model,
            "temperature": 0,
            "max_tokens": self._settings.ai_max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": USER_PROMPT},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "X-Title": "QuizAI",
        }
        url = f"{self._settings.openrouter_base_url.rstrip('/')}/chat/completions"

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
        detail: dict[str, Any] = {"provider_status": status}
        if provider_message:
            detail["provider_message"] = provider_message
        # Safe, useful fields from OpenRouter's error metadata. Never the key.
        for name in ("provider_name", "limit_source", "provider_error_code", "is_byok"):
            value = _metadata_field(response, name)
            if value is not None:
                detail[name] = value

        if status == 429:
            return AIProviderError(
                "provider_rate_limited",
                "The free model is busy or the limit is reached. Try again later.",
                429,
                detail,
                retry_after_seconds=_retry_after(response),
            )
        if status == 404:
            return AIProviderError(
                "model_unavailable",
                "The free model is not available for this account. "
                "OpenRouter data policy settings can block free models.",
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
        if status == 402:
            return AIProviderError(
                "provider_payment_required",
                "This model asks for credits. QuizAI does not use paid models.",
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

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise AIProviderError(
                "invalid_model_output",
                "The AI model sent an empty response.",
                502,
            ) from exc

        if isinstance(content, list):
            content = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )

        data = parse_json_object(str(content or ""))

        return analysis_from_payload(
            data,
            provider=self.name,
            model=str(body.get("model") or model),
            usage=_usage(body.get("usage")),
        )


def _usage(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    usage: dict[str, int] = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = raw.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            usage[name] = value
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


def _metadata_field(response: httpx.Response, name: str) -> Any:
    """One field from error.metadata, when the provider sent it."""
    try:
        body = response.json()
    except ValueError:
        return None
    error = body.get("error") if isinstance(body, dict) else None
    metadata = error.get("metadata") if isinstance(error, dict) else None
    if not isinstance(metadata, dict):
        return None
    value = metadata.get(name)
    if isinstance(value, (str, int, bool)):
        return value
    return None


def _retry_after(response: httpx.Response) -> int | None:
    value = response.headers.get("Retry-After")
    if not value:
        return None
    try:
        return max(0, int(value))
    except ValueError:
        return None
