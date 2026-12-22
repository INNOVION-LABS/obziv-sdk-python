import logging
import time
from types import SimpleNamespace
from unittest.mock import patch

import obziv
from obziv.decorators import current_trace_id, current_parent_span_id


def test_wrap_gemini_records_span_and_tokens():
    client = obziv.init(
        api_key="obz_live_py_test",
        base_url="https://ingest.obziv.local",
        service_name="py-ai-svc",
        environment="test",
    )
    recorded = []
    with patch.object(client, "record_span", side_effect=lambda tid, sp: recorded.append((tid, sp))):
        class FakeModels:
            def generate_content(self, model="gemini-2.5-flash", contents="hello"):
                return SimpleNamespace(
                    text="world",
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=15,
                        candidates_token_count=25,
                        total_token_count=40,
                    ),
                )

        fake_genai = SimpleNamespace(models=FakeModels())
        obziv.wrap_gemini(fake_genai)
        res = fake_genai.models.generate_content(model="gemini-2.5-flash", contents="hello")
        assert res.text == "world"

    assert len(recorded) == 1
    _, span = recorded[0]
    assert span["provider"] == "google"
    assert span["model"] == "gemini-2.5-flash"
    assert span["kind"] == "llm"
    assert span["prompt_tokens"] == 15
    assert span["completion_tokens"] == 25
    assert span["total_tokens"] == 40
    assert span["status_code"] == "OK"


def test_log_handler_and_metrics():
    client = obziv.init(
        api_key="obz_live_py_test",
        base_url="https://ingest.obziv.local",
        service_name="py-api",
        environment="test",
    )
    posted = []
    with patch.object(client, "_post_json", side_effect=lambda path, payload: posted.append((path, payload))):
        test_logger = logging.getLogger("my_app.checkout")
        test_logger.setLevel(logging.INFO)
        handler = obziv.ObzivLogHandler(level=logging.INFO, client=client)
        test_logger.addHandler(handler)
        tok1 = current_trace_id.set("tr_py_log_1")
        tok2 = current_parent_span_id.set("sp_py_log_2")
        try:
            test_logger.error("Stripe charge declined")
            obziv.record_metric("checkout.latency_ms", 142.5, unit="ms", metric_type="histogram")
            time.sleep(0.1)
        finally:
            test_logger.removeHandler(handler)
            current_trace_id.reset(tok1)
            current_parent_span_id.reset(tok2)

    paths = [p for p, _ in posted]
    assert "/api/v1/telemetry/logs" in paths
    assert "/api/v1/telemetry/metrics" in paths
    log_payload = next(pl for p, pl in posted if p == "/api/v1/telemetry/logs")
    assert log_payload["logs"][0]["trace_id"] == "tr_py_log_1"
    assert log_payload["logs"][0]["level"] == "ERROR"
    assert "Stripe charge declined" in log_payload["logs"][0]["message"]


def test_default_base_url_context_manager_and_sync_flush():
    client = obziv.init(
        api_key="obz_live_py_ctx",
        service_name="ctx-service",
        environment="staging",
        auto_instrument=False,
    )
    assert client.base_url == "https://ingest.obziv.com"

    posted = []
    sent_batches = []
    with patch.object(client, "_post_json", side_effect=lambda path, payload: posted.append((path, payload))), \
         patch.object(client, "_send_batches", side_effect=lambda buf: sent_batches.append(dict(buf))):
        with obziv.observe(name="GET /ctx", kind="http"):
            with obziv.observe.db(name="SELECT 1"):
                obziv.record_log("WARNING", "Slow fallback cache miss")
                obziv.record_metric("cache.misses", 1, unit="count", metric_type="counter")
        obziv.flush()

    assert any(p == "/api/v1/telemetry/logs" for p, _ in posted)
    assert any(p == "/api/v1/telemetry/metrics" for p, _ in posted)
    log_payload = next(pl for p, pl in posted if p == "/api/v1/telemetry/logs")
    assert log_payload["logs"][0]["level"] == "WARNING"
    assert log_payload["logs"][0]["trace_id"].startswith("tr_")
    all_spans = [sp for batch in sent_batches for spans in batch.values() for sp in spans]
    assert any(sp["name"] == "GET /ctx" and sp["kind"] == "http" for sp in all_spans)
    assert any(sp["name"] == "SELECT 1" and sp["kind"] == "db" for sp in all_spans)

