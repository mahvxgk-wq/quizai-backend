"""Route tests for POST /api/v1/questions/analyze. No network, no real model."""

import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_provider
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.main import app
from app.services.ai.base import AIProviderError, QuestionAnalysis
from app.services.ai.openai_provider import OpenAIProvider
from app.services.ai.openrouter_provider import OpenRouterProvider
from app.services.ai.registry import build_provider

client = TestClient(app)

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
SECRET = "sk-or-v1-secret-should-never-appear"


@pytest.fixture(autouse=True)
def clear_overrides():
    yield
    app.dependency_overrides.clear()


class FakeProvider:
    name = "openrouter"

    def __init__(self, result: QuestionAnalysis | None = None, error: Exception | None = None):
        self.result = result
        self.error = error
        self.calls: list[tuple[int, str]] = []

    async def analyze_question(self, image: bytes, mime: str) -> QuestionAnalysis:
        self.calls.append((len(image), mime))
        if self.error is not None:
            raise self.error
        assert self.result is not None
        return self.result


def an_analysis(**overrides) -> QuestionAnalysis:
    values = {
        "text": "What is the capital of France?",
        "choices": ["Lyon", "Paris", "Nice", "Lille"],
        "selected_answer_index": 1,
        "needs_user_input": False,
        "explanation": "Paris is the capital of France.",
        "provider": "openrouter",
        "model": "test/model:free",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    values.update(overrides)
    return QuestionAnalysis(**values)


def post(provider, data=JPEG, content_type="image/jpeg", **settings):
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **settings)
    app.dependency_overrides[get_provider] = lambda: provider
    return client.post(
        "/api/v1/questions/analyze",
        files={"image": ("question.jpg", data, content_type)},
    )


def test_success_returns_the_model_question_and_answer():
    response = post(FakeProvider(result=an_analysis()))

    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "openrouter"
    assert body["model"] == "test/model:free"
    assert body["question"]["text"] == "What is the capital of France?"
    assert body["question"]["choices"][1] == "Paris"
    assert body["question"]["selected_answer_index"] == 1
    assert body["question"]["needs_user_input"] is False
    assert body["question"]["explanation"] == "Paris is the capital of France."
    assert "confidence" not in body["question"]
    assert body["usage"]["total_tokens"] == 15
    assert len(body["request_id"]) == 32


def test_a_personal_question_asks_for_user_input():
    response = post(
        FakeProvider(
            result=an_analysis(
                text="What is my teacher's favorite food?",
                choices=["Pizza", "Rice", "Pasta", "Salad"],
                selected_answer_index=None,
                needs_user_input=True,
                explanation="This asks about a private person's preference, so you need to answer it.",
            )
        )
    )

    assert response.status_code == 200
    question = response.json()["question"]
    assert question["needs_user_input"] is True
    assert question["selected_answer_index"] is None
    assert "private person" in question["explanation"]


def test_photo_reaches_the_provider_with_its_mime_type():
    provider = FakeProvider(result=an_analysis())
    post(provider, data=PNG, content_type="image/png")

    assert provider.calls == [(len(PNG), "image/png")]


def test_missing_key_is_reported_without_the_key():
    provider = OpenRouterProvider(Settings(_env_file=None, openrouter_api_key=""))

    response = post(provider)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "provider_not_configured"


def test_rate_limit_is_forwarded_with_retry_hint():
    error = AIProviderError(
        "provider_rate_limited",
        "The free model is busy or the limit is reached. Try again later.",
        429,
        {"provider_status": 429},
        retry_after_seconds=20,
    )

    response = post(FakeProvider(error=error))

    assert response.status_code == 429
    body = response.json()["error"]
    assert body["code"] == "provider_rate_limited"
    assert body["retry_after_seconds"] == 20


def test_unavailable_model_is_a_503():
    error = AIProviderError("model_unavailable", "The free model is not available.", 503)

    response = post(FakeProvider(error=error))

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "model_unavailable"


def test_unreadable_photo_is_a_422():
    error = AIProviderError("unreadable_image", "The photo shows no readable question.", 422)

    response = post(FakeProvider(error=error))

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unreadable_image"


def test_provider_timeout_is_a_504():
    error = AIProviderError("provider_timeout", "The AI model took too long.", 504)

    response = post(FakeProvider(error=error))

    assert response.status_code == 504


def test_broken_model_output_is_a_502():
    error = AIProviderError("invalid_model_output", "The AI model did not return valid JSON.", 502)

    response = post(FakeProvider(error=error))

    assert response.status_code == 502


def test_large_image_is_rejected_before_the_provider():
    provider = FakeProvider(result=an_analysis())

    response = post(provider, max_image_bytes=10)

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "image_too_large"
    assert provider.calls == []


def test_wrong_media_type_is_rejected():
    response = post(FakeProvider(result=an_analysis()), content_type="image/gif")

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"


def test_a_text_file_with_a_jpeg_name_is_rejected():
    response = post(FakeProvider(result=an_analysis()), data=b"this is not a photo")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_image"


def test_empty_image_is_rejected():
    response = post(FakeProvider(result=an_analysis()), data=b"")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_image"


def test_the_key_never_appears_in_a_response():
    provider = FakeProvider(error=AIProviderError("provider_error", "The AI provider failed.", 502))

    response = post(provider, openrouter_api_key=SECRET)

    assert SECRET not in response.text
    assert "sk-or-" not in response.text


def test_openai_provider_is_built_when_selected():
    provider = build_provider(Settings(_env_file=None, ai_provider="openai"))

    assert isinstance(provider, OpenAIProvider)
    assert provider.name == "openai"


def test_openrouter_provider_stays_available():
    provider = build_provider(Settings(_env_file=None, ai_provider="openrouter"))

    assert isinstance(provider, OpenRouterProvider)
    assert provider.name == "openrouter"


def test_planned_providers_give_a_clear_error():
    with pytest.raises(AppError) as caught:
        build_provider(Settings(_env_file=None, ai_provider="gemini"))

    assert caught.value.code == "provider_not_available"
    assert caught.value.status_code == 503
