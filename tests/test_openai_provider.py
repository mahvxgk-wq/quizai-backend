"""OpenAI provider tests. They use a fake HTTP transport, so nothing leaves the machine."""

import asyncio
import json

import httpx
import pytest

from app.core.config import Settings
from app.services.ai.base import AIProviderError
from app.services.ai.openai_provider import OpenAIProvider

MODEL = "gpt-5.4-mini"


def settings(**overrides) -> Settings:
    values = {
        "openai_api_key": "sk-test-openai-key",
        "openai_model": MODEL,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def make_provider(handler, settings_obj: Settings | None = None) -> OpenAIProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAIProvider(settings_obj or settings(), http_client=client)


def call(provider: OpenAIProvider, image: bytes = b"\xff\xd8\xff\xe0photo"):
    return asyncio.run(provider.analyze_question(image, "image/jpeg"))


def model_reply(payload: dict, *, model: str = MODEL) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "resp_test",
            "object": "response",
            "status": "completed",
            "model": model,
            "output": [
                {
                    "id": "msg_test",
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(payload),
                            "annotations": [],
                        }
                    ],
                }
            ],
            "usage": {
                "input_tokens": 1200,
                "output_tokens": 90,
                "total_tokens": 1290,
            },
        },
    )


GOOD = {
    "readable": True,
    "reason": "",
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
    "reason": "",
    "question": {
        "text": "What is my teacher's favorite food?",
        "choices": ["Pizza", "Rice", "Pasta", "Salad"],
        "needs_user_input": True,
        "selected_answer_index": None,
        "explanation": "This asks about a private person's preference, so you need to answer it.",
    },
}


def test_sends_the_image_and_the_prompt_to_the_responses_api():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("Authorization")
        seen["body"] = json.loads(request.content)
        return model_reply(GOOD)

    analysis = call(make_provider(handler))

    assert seen["url"].endswith("/v1/responses")
    assert seen["auth"] == "Bearer sk-test-openai-key"
    body = seen["body"]
    assert body["model"] == MODEL
    assert body["store"] is False
    assert body["instructions"].startswith("You read one photo")
    assert "needs_user_input" in body["instructions"]
    assert "private people" in body["instructions"]
    content = body["input"][0]["content"]
    assert content[0] == {
        "type": "input_text",
        "text": "Read the question in this photo, choose an answer only when facts support it, and reply with the JSON.",
    }
    assert content[1]["type"] == "input_image"
    assert content[1]["image_url"].startswith("data:image/jpeg;base64,")
    assert body["text"]["format"]["type"] == "json_schema"
    assert body["text"]["format"]["strict"] is True
    assert analysis.text.startswith("Which planet")


def test_prompt_handles_marja_clarification_without_invented_sources():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return model_reply(GOOD)

    call(make_provider(handler))

    instructions = seen["body"]["instructions"]
    assert "Twelver Shia Ja'fari fiqh" in instructions
    assert "marja'" in instructions
    assert "needs_user_input to true" in instructions
    assert "Never invent a religious source" in instructions


def test_parses_a_factual_answer_and_maps_usage():
    analysis = call(make_provider(lambda request: model_reply(GOOD)))

    assert analysis.choices == ["Venus", "Mars", "Jupiter", "Saturn"]
    assert analysis.selected_answer_index == 1
    assert analysis.needs_user_input is False
    assert analysis.explanation == "Mars looks red because of iron oxide dust."
    assert analysis.provider == "openai"
    assert analysis.model == MODEL
    assert analysis.usage == {
        "prompt_tokens": 1200,
        "completion_tokens": 90,
        "total_tokens": 1290,
    }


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
        json={
            "status": "completed",
            "model": MODEL,
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": fenced}],
                }
            ],
        },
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


def test_an_index_outside_the_choices_is_rejected():
    payload = json.loads(json.dumps(GOOD))
    payload["question"]["selected_answer_index"] = 9

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: model_reply(payload)))

    assert caught.value.code == "invalid_model_output"


def test_a_photo_without_a_question_is_an_unreadable_image():
    payload = {"readable": False, "reason": "The photo is blank.", "question": None}

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: model_reply(payload)))

    assert caught.value.code == "unreadable_image"
    assert caught.value.status_code == 422
    assert caught.value.detail["reason"] == "The photo is blank."


def test_missing_key_is_reported_before_any_request():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return model_reply(GOOD)

    provider = make_provider(handler, settings(openai_api_key=""))

    with pytest.raises(AIProviderError) as caught:
        call(provider)

    assert caught.value.code == "provider_not_configured"
    assert caught.value.status_code == 503
    assert calls == 0


def test_missing_model_is_reported_before_any_request():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return model_reply(GOOD)

    provider = make_provider(handler, settings(openai_model=""))

    with pytest.raises(AIProviderError) as caught:
        call(provider)

    assert caught.value.code == "provider_not_configured"
    assert calls == 0


def test_a_rejected_key_is_not_echoed():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={
                "error": {
                    "message": "Incorrect API key provided",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
        )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "provider_auth_failed"
    assert caught.value.status_code == 503
    assert "sk-test-openai-key" not in json.dumps(caught.value.detail)


def test_rate_limit_keeps_the_retry_after_header():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": "9"},
            json={
                "error": {
                    "message": "Rate limit reached",
                    "type": "requests",
                    "code": "rate_limit_exceeded",
                }
            },
        )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "provider_rate_limited"
    assert caught.value.status_code == 429
    assert caught.value.detail["retry_after_seconds"] == 9
    assert "free model" not in caught.value.message


def test_an_empty_credit_balance_is_a_payment_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={
                "error": {
                    "message": "You exceeded your current quota",
                    "type": "insufficient_quota",
                    "code": "insufficient_quota",
                }
            },
        )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "provider_payment_required"
    assert caught.value.status_code == 503


def test_unknown_model_is_model_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={
                "error": {
                    "message": "The model does not exist",
                    "type": "invalid_request_error",
                    "code": "model_not_found",
                }
            },
        )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "model_unavailable"
    assert caught.value.status_code == 503
    assert "sk-test-openai-key" not in json.dumps(caught.value.detail)


def test_rejected_request_is_reported():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Invalid image",
                    "type": "invalid_request_error",
                    "code": "invalid_value",
                }
            },
        )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "provider_rejected_request"
    assert caught.value.status_code == 502


def test_server_error_is_reported_without_the_key():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            500,
            json={"error": {"message": "Server error", "type": "server_error"}},
        )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(handler))

    assert caught.value.code == "provider_error"
    assert caught.value.status_code == 502


def test_an_incomplete_response_is_rejected():
    response = httpx.Response(
        200,
        json={
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [],
        },
    )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: response))

    assert caught.value.code == "invalid_model_output"


def test_a_refusal_is_rejected():
    response = httpx.Response(
        200,
        json={
            "status": "completed",
            "model": MODEL,
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "I cannot help."}],
                }
            ],
        },
    )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: response))

    assert caught.value.code == "invalid_model_output"


def test_an_empty_output_is_rejected():
    response = httpx.Response(200, json={"status": "completed", "output": []})

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: response))

    assert caught.value.code == "invalid_model_output"


def test_broken_json_is_rejected():
    response = httpx.Response(
        200,
        json={
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "{not json"}],
                }
            ],
        },
    )

    with pytest.raises(AIProviderError) as caught:
        call(make_provider(lambda request: response))

    assert caught.value.code == "invalid_model_output"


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
