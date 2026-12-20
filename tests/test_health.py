"""Health check tests. No key is needed and no model is called."""

from fastapi.testclient import TestClient

from app.core.config import Settings, get_settings
from app.main import app

client = TestClient(app)


def use_settings(**overrides) -> None:
    """Replace the real settings with test values, ignoring backend/.env."""
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None, **overrides)


def test_healthz_says_ok() -> None:
    use_settings()
    try:
        response = client.get("/healthz")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["provider"] == "openrouter"
        assert body["model"] == "google/gemma-4-31b-it:free"
        assert isinstance(body["configured"], bool)
    finally:
        app.dependency_overrides.clear()


def test_healthz_without_key_is_not_configured() -> None:
    use_settings(openrouter_api_key="")
    try:
        body = client.get("/healthz").json()
        assert body["configured"] is False
    finally:
        app.dependency_overrides.clear()


def test_healthz_with_key_hides_the_key() -> None:
    secret = "sk-or-v1-test-key-do-not-log"
    use_settings(openrouter_api_key=secret)
    try:
        response = client.get("/healthz")
        assert response.json()["configured"] is True
        assert secret not in response.text
    finally:
        app.dependency_overrides.clear()


def test_healthz_reports_the_configured_model() -> None:
    use_settings(openrouter_model="other/model:free")
    try:
        assert client.get("/healthz").json()["model"] == "other/model:free"
    finally:
        app.dependency_overrides.clear()


def test_healthz_reports_openai_when_selected() -> None:
    secret = "sk-test-openai-key-do-not-log"
    use_settings(ai_provider="openai", openai_api_key=secret)
    try:
        response = client.get("/healthz")
        body = response.json()
        assert body["provider"] == "openai"
        assert body["model"] == "gpt-5.4-mini"
        assert body["configured"] is True
        assert secret not in response.text
    finally:
        app.dependency_overrides.clear()


def test_healthz_openai_without_key_is_not_configured() -> None:
    use_settings(ai_provider="openai", openai_api_key="")
    try:
        body = client.get("/healthz").json()
        assert body["provider"] == "openai"
        assert body["configured"] is False
    finally:
        app.dependency_overrides.clear()


def test_docs_page_loads() -> None:
    assert client.get("/docs").status_code == 200
