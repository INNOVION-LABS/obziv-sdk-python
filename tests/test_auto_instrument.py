from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import requests
import obziv
from obziv.auto_instrument import (
    _is_obziv_ingest_url,
    _parse_sql_summary,
    _sanitize_url,
    django_db_execute_wrapper,
    instrument_requests,
)
from obziv.decorators import current_parent_span_id, current_trace_id


def test_parse_sql_summary_and_url_sanitization():
    op, table, stmt = _parse_sql_summary('SELECT id, email FROM "accounts_user" WHERE id = %s')
    assert op == "SELECT"
    assert table == "accounts_user"
    assert "SELECT id, email FROM" in stmt

    clean_url, host = _sanitize_url("https://api.stripe.com/v1/charges?api_key=sk_live_secret&limit=10")
    assert host == "api.stripe.com"
    assert "sk_live_secret" not in clean_url
    assert "limit=10" in clean_url


def test_django_db_execute_wrapper_emits_db_span_and_skips_begin():
    client = obziv.init(
        api_key="obz_test_key",
        base_url="https://ingest.obziv.com",
        service_name="test-django",
        auto_instrument=False,
    )
    captured = []
    client.record_span = lambda trace_id, span: captured.append((trace_id, span))

    t_tok = current_trace_id.set("trc_db_123")
    p_tok = current_parent_span_id.set("spn_http_root")
    try:
        conn = SimpleNamespace(vendor="postgresql", settings_dict={"NAME": "aigate_prod"})
        ctx = {"connection": conn}

        # Fast BEGIN should be skipped
        django_db_execute_wrapper(lambda *a: None, "BEGIN", (), False, ctx)
        assert len(captured) == 0

        # Real SELECT query should emit a rich child DB span
        res = django_db_execute_wrapper(
            lambda sql, params, many, c: [("row1",)],
            'SELECT * FROM "ai_model" WHERE is_active = %s',
            (True,),
            False,
            ctx,
        )
        assert res == [("row1",)]
        assert len(captured) == 1
        trace_id, span = captured[0]
        assert trace_id == "trc_db_123"
        assert span["parent_span_id"] == "spn_http_root"
        assert span["kind"] == "db"
        assert span["name"] == "SELECT ai_model"
        assert span["status_code"] == "OK"
        assert span["attributes"]["db.system"] == "postgresql"
        assert span["attributes"]["db.sql.table"] == "ai_model"
        assert span["attributes"]["db.name"] == "aigate_prod"
    finally:
        current_trace_id.reset(t_tok)
        current_parent_span_id.reset(p_tok)


def test_requests_auto_instrumentation_captures_external_error_and_skips_obziv():
    client = obziv.init(
        api_key="obz_test_key",
        base_url="https://ingest.obziv.com",
        service_name="test-svc",
        auto_instrument=False,
    )
    captured = []
    client.record_span = lambda trace_id, span: captured.append((trace_id, span))

    assert _is_obziv_ingest_url("https://ingest.obziv.com/api/v1/telemetry/ingest") is True
    assert _is_obziv_ingest_url("https://api.stripe.com/v1/charges") is False

    fake_resp = MagicMock()
    fake_resp.status_code = 502
    fake_resp.headers = {"Content-Length": "48"}
    fake_resp._content_consumed = True
    fake_resp._content = b'{"error":"upstream timeout"}'
    fake_resp.text = '{"error":"upstream timeout"}'

    t_tok = current_trace_id.set("trc_ext_999")
    p_tok = current_parent_span_id.set("spn_http_root")
    try:
        with patch.object(requests.Session, "send", return_value=fake_resp):
            # Re-install wrapper cleanly around mocked send for deterministic test
            from obziv import auto_instrument as ai_mod

            ai_mod._installed_hooks.discard("requests")
            assert instrument_requests() is True
            sess = requests.Session()
            req = requests.Request("POST", "https://api.flutterwave.com/v3/charges?token=secret123").prepare()
            sess.send(req)
            assert req.headers.get("X-Trace-ID") == "trc_ext_999"
    finally:
        current_trace_id.reset(t_tok)
        current_parent_span_id.reset(p_tok)

    assert len(captured) == 1
    trace_id, span = captured[0]
    assert trace_id == "trc_ext_999"
    assert span["kind"] == "external"
    assert span["status_code"] == "ERROR"
    assert span["attributes"]["http.host"] == "api.flutterwave.com"
    assert span["attributes"]["http.status_code"] == 502
    assert span["attributes"]["http.response_bytes"] == 48
    assert "secret123" not in span["attributes"]["http.url"]
    assert "upstream timeout" in (span["error_message"] or "")


def test_observe_db_and_external_decorators():
    client = obziv.init(
        api_key="obz_test_key",
        base_url="https://ingest.obziv.com",
        service_name="test-dec",
        auto_instrument=False,
    )
    captured = []
    client.record_span = lambda trace_id, span: captured.append((trace_id, span))

    @obziv.observe.db(name="custom.query")
    def run_query():
        return 42

    @obziv.observe.external(name="stripe.charge")
    def call_stripe():
        return "ok"

    assert run_query() == 42
    assert call_stripe() == "ok"
    assert [s["kind"] for _, s in captured] == ["db", "external"]


def test_orphan_background_db_spans_suppressed_outside_trace():
    client = obziv.init(
        api_key="obz_test_key",
        base_url="https://ingest.obziv.com",
        service_name="test-orphan",
        auto_instrument=False,
    )
    captured = []
    client.record_span = lambda trace_id, span: captured.append((trace_id, span))

    # Outside any HTTP request / Celery task / @observe span: non-error DB polling must NOT emit orphan traces
    assert current_trace_id.get() is None
    conn = SimpleNamespace(vendor="postgresql", settings_dict={"NAME": "aigate"})
    django_db_execute_wrapper(
        lambda *a: [("ok",)],
        "SELECT * FROM django_celery_beat_periodictasks",
        (),
        False,
        {"connection": conn},
    )
    assert len(captured) == 0

    # Errors outside a trace ARE still captured
    try:
        django_db_execute_wrapper(
            lambda *a: (_ for _ in ()).throw(RuntimeError("db down")),
            "SELECT * FROM django_celery_beat_periodictasks",
            (),
            False,
            {"connection": conn},
        )
    except RuntimeError:
        pass
    assert len(captured) == 1
    assert captured[0][1]["status_code"] == "ERROR"

