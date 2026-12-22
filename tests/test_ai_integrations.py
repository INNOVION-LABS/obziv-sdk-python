import asyncio
import time
from types import SimpleNamespace

import obziv
from obziv.client import ObzivClient
from obziv.contrib.fastapi import ObzivFastAPIMiddleware


def _setup_mock_client():
    client = ObzivClient.get_instance()
    client.api_key = "obz_test_ai_key"
    captured = []
    client.send_span = lambda span: captured.append(span)
    return client, captured


def test_litellm_logger_captures_tokens_and_errors():
    _, captured = _setup_mock_client()
    cb = obziv.ObzivLiteLLMLogger()
    t0 = time.time()
    cb.log_success_event(
        {"model": "groq/llama-3.3-70b-versatile", "call_type": "completion"},
        {"usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200}},
        t0,
        t0 + 0.45,
    )
    assert len(captured) == 1
    assert captured[0]["kind"] == "llm"
    assert captured[0]["provider"] == "groq"
    assert captured[0]["total_tokens"] == 200
    assert captured[0]["status_code"] == "OK"

    cb.log_failure_event(
        {"model": "openai/gpt-4o", "exception": RuntimeError("rate limited")},
        None,
        t0,
        t0 + 0.1,
    )
    assert captured[1]["status_code"] == "ERROR"
    assert "rate limited" in captured[1]["error_message"]


def test_llamaindex_handler_captures_retrieve_and_llm():
    _, captured = _setup_mock_client()
    handler = obziv.ObzivLlamaIndexHandler()

    eid = handler.on_event_start("retrieve", {"serialized": {}})
    handler.on_event_end("retrieve", {"nodes": [1, 2, 3]}, event_id=eid)
    assert captured[0]["kind"] == "vector_search"
    assert captured[0]["retrieved_docs_count"] == 3

    lid = handler.on_event_start("llm", {"serialized": {"model": "gpt-4o-mini"}})
    handler.on_event_end(
        "llm",
        {"response": SimpleNamespace(raw={"usage": {"prompt_tokens": 50, "completion_tokens": 25, "total_tokens": 75}})},
        event_id=lid,
    )
    assert captured[1]["kind"] == "llm"
    assert captured[1]["model"] == "gpt-4o-mini"
    assert captured[1]["total_tokens"] == 75


def test_bedrock_wrapper_captures_converse_tokens():
    _, captured = _setup_mock_client()

    class FakeBedrock:
        def converse(self, modelId="", messages=None):
            return {"usage": {"inputTokens": 90, "outputTokens": 40, "totalTokens": 130}}

    wrapped = obziv.wrap_bedrock(FakeBedrock())
    resp = wrapped.converse(modelId="anthropic.claude-3-5-sonnet-20241022-v2:0", messages=[])
    assert resp["usage"]["totalTokens"] == 130
    assert len(captured) == 1
    assert captured[0]["provider"] == "bedrock/anthropic"
    assert captured[0]["total_tokens"] == 130


def test_agent_integrations_openai_crewai_pydantic_ai():
    _, captured = _setup_mock_client()

    proc = obziv.ObzivOpenAIAgentsProcessor()
    fake_span = SimpleNamespace(
        trace_id="trc_ag_1",
        span_id="spn_ag_1",
        parent_id=None,
        started_at="2026-12-18T00:00:00Z",
        ended_at="2026-12-18T00:00:01Z",
        error=None,
        span_data=SimpleNamespace(type="generation", model="gpt-4o", usage={"input_tokens": 10, "output_tokens": 20}),
    )
    proc.on_span_end(fake_span)
    assert captured[-1]["kind"] == "llm"
    assert captured[-1]["total_tokens"] == 30

    obziv.obziv_crewai_step_callback(SimpleNamespace(tool="web_search"))
    obziv.obziv_crewai_task_callback(SimpleNamespace(name="research_competitors", agent="researcher"))
    assert captured[-2]["name"] == "crewai.step:web_search"
    assert captured[-1]["kind"] == "chain"

    class FakePydanticAgent:
        name = "triage_agent"
        model = SimpleNamespace(model_name="claude-3-5-sonnet")

        def run_sync(self, prompt):
            return SimpleNamespace(usage=lambda: SimpleNamespace(request_tokens=40, response_tokens=60, total_tokens=100))

    ag = obziv.wrap_pydantic_ai(FakePydanticAgent())
    ag.run_sync("classify ticket")
    assert captured[-1]["provider"] == "pydantic-ai"
    assert captured[-1]["total_tokens"] == 100


def test_fastapi_middleware_ignores_health_and_prefers_public_ip():
    _, captured = _setup_mock_client()

    async def fake_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    mw = ObzivFastAPIMiddleware(fake_app, auto_instrument=False)

    async def _run():
        sent = []
        async def _send(msg):
            sent.append(msg)
        # /health must be ignored
        await mw({"type": "http", "method": "GET", "path": "/health", "headers": [], "client": ("127.0.0.1", 1234)}, None, _send)
        assert len(captured) == 0

        # Real request extracts public IP even when X-Real-IP is private
        await mw(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/predict",
                "headers": [
                    (b"x-real-ip", b"10.0.0.5"),
                    (b"x-forwarded-for", b"10.0.0.2, 159.195.42.80"),
                ],
                "client": ("10.0.0.5", 1234),
            },
            None,
            _send,
        )
        assert len(captured) == 1
        assert captured[0]["attributes"]["http.client_ip"] == "159.195.42.80"

    asyncio.run(_run())
