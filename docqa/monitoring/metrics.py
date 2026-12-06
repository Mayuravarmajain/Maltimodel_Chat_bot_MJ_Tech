from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass

from docqa.config import env_float

logger = logging.getLogger(__name__)

MODEL_RATES: dict[tuple[str, str], tuple[float, float]] = {
    ("Gemini", "gemini-4-hydrogen"): (1.50, 7.50),
    ("Gemini", "gemini-4-carbon"): (4.00, 20.00),
    ("Groq", "openai/gpt-oss-20b"): (0.17, 0.36),
    ("Groq", "openai/gpt-oss-120b"): (0.33, 0.71),
}


@dataclass(frozen=True)
class RequestMetrics:
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    response_ms: float
    estimated_cost_usd: float

    def as_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


def count_tokens(text: str, model: str) -> int:
    try:
        import tiktoken

        try:
            tokenizer = tiktoken.encoding_for_model(model)
        except KeyError:
            tokenizer = tiktoken.get_encoding("cl100k_base")
        return len(tokenizer.encode(text))
    except ImportError:
        logger.info("tiktoken unavailable; using a rough whitespace token estimate")
        return len(text.split())


def _rate(provider: str, direction: str, model: str) -> float:
    if provider == "Gemini":
        key = f"GEMINI_{direction}_USD_PER_1M"
    elif provider == "Groq":
        key = f"GROQ_{direction}_USD_PER_1M"
    else:
        return 0.0
    default_rates = MODEL_RATES.get((provider, model))
    if default_rates is None:
        default_rates = (0.0, 0.0)
    default = default_rates[0] if direction == "INPUT" else default_rates[1]
    return env_float(key, default)


def measure_request(
    provider: str,
    model: str,
    prompt: str,
    answer: str,
    elapsed_seconds: float,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
) -> RequestMetrics:
    in_tokens = input_tokens if input_tokens is not None else count_tokens(prompt, model)
    out_tokens = output_tokens if output_tokens is not None else count_tokens(answer, model)
    cost = (
        in_tokens * _rate(provider, "INPUT", model)
        + out_tokens * _rate(provider, "OUTPUT", model)
    ) / 1_000_000
    return RequestMetrics(
        provider=provider,
        model=model,
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        total_tokens=in_tokens + out_tokens,
        response_ms=round(elapsed_seconds * 1000, 2),
        estimated_cost_usd=round(cost, 8),
    )


class Timer:
    def __enter__(self) -> "Timer":
        self.started = time.perf_counter()
        return self

    def __exit__(self, *_: object) -> None:
        self.elapsed = time.perf_counter() - self.started
