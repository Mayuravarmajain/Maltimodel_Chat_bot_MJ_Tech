from __future__ import annotations

from docqa.providers.base import LLMProvider
from docqa.providers.clients import create_provider


class ProviderRouter:
    """Creates provider clients through one stable application interface."""

    def get_provider(self, name: str, model_name: str | None = None) -> LLMProvider:
        return create_provider(name, model_name)
