"""Provider tests. They use a fake HTTP transport, so nothing leaves the machine."""

import asyncio
import json

import httpx
import pytest

from app.core.config import Settings
from app.services.ai.base import AIProviderError
from app.services.ai.openrouter_provider import OpenRouterProvider

MODEL = "test/model:free"


def settings(**overrides) -> Settings:
    values = {
        "openrouter_api_key": "sk-or-test-key",
        "openrouter_model": MODEL,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_provider(handler, settings_obj: Settings | None = None) -> OpenRouterProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenRouterProvider(settings_obj or settings(), http_client=client)


def call(provider: OpenRouterProvider, image: bytes = b"\xff\xd8\xff\xe0photo"):
    return asyncio.run(provider.analyze_question(image, "image/jpeg"))


def model_reply(payload: dict, *, model: str = MODEL) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "gen-test",
            "model": model,
            "choices": [{"message": {"role": "assistant", "content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 90, "total_tokens": 1290},
        },
    )


GOOD = {
    "readable": True,
    "question": {
        "text": "Which planet is known as the Red Planet?",
        "choices": ["Venus", "Mars", "Jupiter", "Saturn"],
        "needs_user_input": False,
        "selected_answer_index": 1,
        "explanation": "Mars looks red because of iron oxide dust.",
    },
}

ASK_USER = {
    "readable": True,
    "question": {
        "text": "What is my teacher's favorite food?",
        "choices": ["Pizza", "Rice", "Pasta", "Salad"],
        "needs_user_input": True,
        "selected_answer_index": None,
        "explanation": "This asks about a private person's preference, so you need to answer it.",
    },
}


def test_sends_the_image_and_the_prompt():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return model_reply(GOOD)

    analysis = call(make_provider(handler))

    assert seen["url"].endswith("/api/v1/chat/completions")
    assert seen["auth"] == "Bearer sk-or-test-key"
    assert seen["body"]["model"] == MODEL
    assert seen["body"]["response_format"] == {"type": "json_object"}
    system_prompt = seen["body"]["messages"][0]["content"]
    assert "needs_user_input" in system_prompt
    assert "private people" in system_prompt
    image_part = seen["body"]["messages"][1]["content"][1]
    assert image_part["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert analysis.text.startswith("Which planet")


def test_parses_a_factual_answer():
    analysis = call(make_provider(lambda request: model_reply(GOOD)))

    assert analysis.choices == ["Venus", "Mars", "Jupiter", "Saturn"]
    assert analysis.selected_answer_index == 1
    assert analysis.needs_user_input is False
    assert analysis.explanation == "Mars looks red because of iron oxide dust."
    assert analysis.provider == "openrouter"
    assert analysis.model == MODEL
    assert analysis.usage["total_tokens"] == 1290


def test_parses_a_question_that_needs_user_input():
    analysis = call(make_provider(lambda request: model_reply(ASK_USER)))

    assert analysis.needs_user_input is True
    assert analysis.selected_answer_index is None
    assert "private person" in analysis.explanation


def test_ask_user_decision_ignores_a_model_supplied_answer():
    payload = json.loads(json.dumps(ASK_USER))
    payload["question"]["selected_answer_index"] = 0

    analysis = call(make_provider(lambda request: model_reply(payload)))

    assert analysis.needs_user_input is True
    assert analysis.selected_answer_index is None


def test_reads_json_wrapped_in_a_code_fence():
    fenced = "```json\n" + json.dumps(GOOD) + "\n```"
    response = httpx.Response(
        200,
        json={"model": MODEL, "choices": [{"message": {"content": fenced}}]},
    )

    analysis = call(make_provider(lambda request: response))

    assert analysis.selected_answer_index == 1


def test_missing_user_input_decision_is_rejected():
    payload = json.loads(json.dumps(GOOD))
    del payload["question"]["needs_user_input"]

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: model_reply(payload)))

    assert caught.value.code == "invalid_model_output"


def test_answer_without_a_selected_index_is_rejected():
    payload = json.loads(json.dumps(GOOD))
    payload["question"]["selected_answer_index"] = None

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: model_reply(payload)))

    assert caught.value.code == "invalid_model_output"


def test_explanation_is_required():
    payload = json.loads(json.dumps(GOOD))
    payload["question"]["explanation"] = ""

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: model_reply(payload)))

    assert caught.value.code == "invalid_model_output"


def test_a_paid_model_is_disabled_before_any_request():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return model_reply(GOOD, model="google/paid-vision")

    provider = make_provider(handler, settings(openrouter_model="google/paid-vision"))

    with pytest.raises(AIProviderError) as caught:
        call(provider)

    assert caught.value.code == "paid_model_disabled"
    assert caught.value.status_code == 503
    assert calls == 0


def test_missing_key_is_reported():
    provider = make_provider(lambda request: model_reply(GOOD), settings(openrouter_api_key=""))

    with pytest.raises(AIProviderError) as caught:
        call(provider)

    assert caught.value.code == "provider_not_configured"
    assert caught.value.status_code == 503


def test_no_endpoints_message_means_model_unavailable():
    message = (
        "No endpoints found matching your data policy (Free model publication). "
        "Configure: https://openrouter.ai/settings/privacy"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"code": 404, "message": message}})

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "model_unavailable"
    assert caught.value.status_code == 503
    assert "data policy" in caught.value.detail["provider_message"]


def test_rate_limit_keeps_the_retry_after_header():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "17"},
            json={"error": {"code": 429, "message": "Rate limit exceeded"}},
        )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.status_code == 429
    assert caught.value.detail["retry_after_seconds"] == 17


def test_upstream_rate_limit_names_the_provider():
    body = {
        "error": {
            "message": "Provider returned error",
            "code": 429,
            "metadata": {
                "provider_name": "Google AI Studio",
                "limit_source": "upstream_provider_shared_pool",
                "provider_error_code": "429",
                "raw": "temporarily rate-limited upstream",
            },
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=body)

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "provider_rate_limited"
    assert caught.value.detail["provider_name"] == "Google AI Studio"
    assert caught.value.detail["limit_source"] == "upstream_provider_shared_pool"
    assert "raw" not in caught.value.detail


def test_a_rejected_key_is_not_echoed():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"code": 401, "message": "Unauthorized"}})

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "provider_auth_failed"
    assert "sk-or-test-key" not in json.dumps(caught.value.detail)


def test_credit_errors_never_switch_to_a_paid_model():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": {"code": 402, "message": "Payment required"}})

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "provider_payment_required"
    assert caught.value.status_code == 503


def test_broken_json_is_rejected():
    response = httpx.Response(
        200,
        json={"model": MODEL, "choices": [{"message": {"content": "{not json"}}]},
    )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: response))

    assert caught.value.code == "invalid_model_output"


def test_an_index_outside_the_choices_is_rejected():
    payload = json.loads(json.dumps(GOOD))
    payload["question"]["selected_answer_index"] = 9

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: model_reply(payload)))

    assert caught.value.code == "invalid_model_output"


def test_a_photo_without_a_question_is_an_unreadable_image():
    payload = {"readable": False, "reason": "The photo is blank."}

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: model_reply(payload)))

    assert caught.value.code == "unreadable_image"
    assert caught.value.status_code == 422
    assert caught.value.detail["reason"] == "The photo is blank."


def test_a_timeout_is_reported():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timed out")

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "provider_timeout"
    assert caught.value.status_code == 504


def test_a_network_error_is_reported():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route")

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "provider_error"
    assert caught.value.status_code == 502
