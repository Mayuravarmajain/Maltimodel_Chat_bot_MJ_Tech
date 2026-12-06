from docqa.monitoring.metrics import measure_request


def test_unknown_model_cost_is_zero_and_totals_are_consistent(monkeypatch):
    monkeypatch.setattr("docqa.monitoring.metrics.count_tokens", lambda text, model: len(text))
    monkeypatch.delenv("GEMINI_INPUT_USD_PER_1M", raising=False)
    monkeypatch.delenv("GEMINI_OUTPUT_USD_PER_1M", raising=False)
    result = measure_request("Gemini", "unlisted-model", "abc", "de", 0.25)
    assert result.input_tokens == 3
    assert result.output_tokens == 2
    assert result.total_tokens == 5
    assert result.response_ms == 250
    assert result.estimated_cost_usd == 0


def test_groq_model_uses_model_specific_public_rates(monkeypatch):
    monkeypatch.setattr("docqa.monitoring.metrics.count_tokens", lambda text, model: 1)
    monkeypatch.delenv("GROQ_INPUT_USD_PER_1M", raising=False)
    monkeypatch.delenv("GROQ_OUTPUT_USD_PER_1M", raising=False)
    result = measure_request("Groq", "openai/gpt-oss-120b", "p", "a", 0.1)
    assert result.estimated_cost_usd == 0.00000104
