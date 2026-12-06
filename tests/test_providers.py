import pytest

from docqa.providers.clients import _get_api_key, create_provider


def test_api_key_prefers_environment(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "environment-key")

    assert _get_api_key("GOOGLE_API_KEY") == "environment-key"


def test_missing_api_key_has_actionable_error(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    with pytest.raises(ValueError, match="Set GOOGLE_API_KEY"):
        create_provider("Gemini")
