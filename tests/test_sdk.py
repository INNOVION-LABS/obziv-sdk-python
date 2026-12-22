import time
import pytest
from unittest.mock import MagicMock, patch
import obziv
from obziv import observe, ObzivClient


def test_sdk_init_and_observe():
    client = obziv.init(
        api_key="obz_live_testkey123",
        service_name="test-svc",
        environment="test",
        base_url="http://localhost:8000",
    )
    assert ObzivClient.get_instance() is client

    recorded_spans = []
    client.record_span = lambda trace_id, span: recorded_spans.append((trace_id, span))

    @observe()
    def calculate_metrics(a, b):
        return a + b

    result = calculate_metrics(10, 20)
    assert result == 30
    assert len(recorded_spans) == 1

    trace_id, span = recorded_spans[0]
    assert span["name"] == "calculate_metrics"
    assert span["status_code"] == "OK"
    assert span["duration_ms"] >= 0.0
    assert span["line_number"] is not None


def test_sdk_llm_decorator():
    client = ObzivClient.get_instance()
    recorded_spans = []
    client.record_span = lambda trace_id, span: recorded_spans.append((trace_id, span))

    @observe.llm(model="gpt-4o", provider="openai")
    def call_ai(prompt):
        return "AI answer"

    ans = call_ai("Hello")
    assert ans == "AI answer"
    assert len(recorded_spans) == 1
    _, span = recorded_spans[0]
    assert span["kind"] == "llm"
    assert span["model"] == "gpt-4o"
    assert span["provider"] == "openai"


def test_wrap_anthropic():
    client = ObzivClient.get_instance()
    sent_spans = []
    client.record_span = lambda trace_id, span: sent_spans.append(span)

    # Mock Anthropic client
    mock_anthropic = MagicMock()
    mock_usage = MagicMock()
    mock_usage.input_tokens = 150
    mock_usage.output_tokens = 50
    mock_response = MagicMock()
    mock_response.usage = mock_usage
    mock_anthropic.messages.create.return_value = mock_response

    wrapped = obziv.wrap_anthropic(mock_anthropic)
    res = wrapped.messages.create(
        model="claude-3-5-sonnet-20241022",
        messages=[{"role": "user", "content": "Explain quantum computing"}],
    )

    assert res == mock_response
    assert len(sent_spans) == 1
    span = sent_spans[0]
    assert span["kind"] == "llm"
    assert span["provider"] == "anthropic"
    assert "claude-3-5-sonnet" in span["model"]
    assert span["prompt_tokens"] == 150
    assert span["completion_tokens"] == 50
    assert span["total_tokens"] == 200
    assert span["cost_usd"] > 0


def test_langchain_callback_handler():
    client = ObzivClient.get_instance()
    sent_spans = []
    client.send_span = lambda span: sent_spans.append(span)

    handler = obziv.ObzivCallbackHandler(trace_id="trc_test_langchain_123")
    assert handler.trace_id == "trc_test_langchain_123"

    run_id = "run-0001-aaaa"
    handler.on_llm_start(
        serialized={},
        prompts=["Test prompt"],
        run_id=run_id,
        invocation_params={"model_name": "gpt-4o"},
    )

    mock_resp = MagicMock()
    mock_resp.llm_output = {
        "token_usage": {"prompt_tokens": 12, "completion_tokens": 8}
    }
    handler.on_llm_end(mock_resp, run_id=run_id)

    assert len(sent_spans) == 1
    span = sent_spans[0]
    assert span["trace_id"] == "trc_test_langchain_123"
    assert span["kind"] == "llm"
    assert span["prompt_tokens"] == 12
    assert span["completion_tokens"] == 8
    assert span["total_tokens"] == 20
