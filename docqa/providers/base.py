from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ProviderResult:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMProvider(Protocol):
    name: str
    model_name: str

    @property
    def chat_model(self) -> Any:
        """Return the LangChain chat model used by RAG chains."""

    def generate(self, prompt: str) -> ProviderResult:
        """Generate a response from a plain-text prompt."""
