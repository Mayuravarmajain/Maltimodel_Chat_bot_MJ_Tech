from __future__ import annotations

import os
from typing import Any

from docqa.providers.base import ProviderResult

PROVIDER_MODELS: dict[str, tuple[str, ...]] = {
    "Gemini": ("gemini-4-hydrogen", "gemini-4-carbon"),
    "Groq": ("openai/gpt-oss-20b", "openai/gpt-oss-120b"),
}
DEFAULT_MODELS = {name: models[0] for name, models in PROVIDER_MODELS.items()}


def _extract_usage(message: Any) -> tuple[int | None, int | None]:
    usage = getattr(message, "usage_metadata", None) or {}
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if input_tokens is None or output_tokens is None:
        details = getattr(message, "response_metadata", None) or {}
        token_usage = details.get("token_usage") or details.get("usage") or {}
        input_tokens = input_tokens if input_tokens is not None else (
            token_usage.get("prompt_tokens") or token_usage.get("input_tokens")
        )
        output_tokens = output_tokens if output_tokens is not None else (
            token_usage.get("completion_tokens") or token_usage.get("output_tokens")
        )
    return _optional_int(input_tokens), _optional_int(output_tokens)


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _get_api_key(name: str) -> str | None:
    value = os.getenv(name)
    if value and value.strip():
        return value

    try:
        import streamlit as st

        value = st.secrets.get(name)
    except FileNotFoundError:
        return None

    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


class LangChainProvider:
    def __init__(self, name: str, model_name: str, model: Any):
        self.name = name
        self.model_name = model_name
        self._model = model

    @property
    def chat_model(self) -> Any:
        return self._model

    def generate(self, prompt: str) -> ProviderResult:
        message = self._model.invoke(prompt)
        content = message.content
        if not isinstance(content, str):
            content = "".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            )
        input_tokens, output_tokens = _extract_usage(message)
        return ProviderResult(content, input_tokens, output_tokens)


def create_provider(name: str, model_name: str | None = None) -> LangChainProvider:
    if name not in PROVIDER_MODELS:
        raise ValueError(f"Unknown provider: {name}")
    model_name = (model_name or DEFAULT_MODELS[name]).strip()
    if not model_name:
        raise ValueError("A model name is required")

    if name == "Gemini":
        api_key = _get_api_key("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "Set GOOGLE_API_KEY in .env or Streamlit secrets to use Gemini"
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        model = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.1,
            google_api_key=api_key,
        )
    elif name == "Groq":
        api_key = _get_api_key("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "Set GROQ_API_KEY in .env or Streamlit secrets to use Groq"
            )
        from langchain_groq import ChatGroq

        model = ChatGroq(model=model_name, temperature=0.1, api_key=api_key)
    return LangChainProvider(name, model_name, model)
