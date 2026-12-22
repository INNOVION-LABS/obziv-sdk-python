import sys
import types
import pytest
from unittest.mock import MagicMock

from obziv.client import ObzivClient
from obziv.decorators import observe, current_trace_id, current_parent_span_id
from obziv.contrib.fastapi import ObzivASGIMiddleware, ObzivFastAPIMiddleware
from obziv.contrib.flask import ObzivFlaskMiddleware
from obziv.contrib.wsgi import ObzivWSGIMiddleware


@pytest.mark.asyncio
async def test_fastapi_asgi_middleware():
    client = ObzivClient(api_key="test_key")
    ObzivClient.set_instance(client)

    sent_spans = []
    client.record_span = lambda tid, s: sent_spans.append(s)
    client.send_span = lambda s: sent_spans.append(s)

    async def sample_asgi_app(scope, receive, send):
        assert current_trace_id.get() is not None
        assert current_parent_span_id.get() is not None

        @observe()
        def internal_query():
            return "db_data"

        internal_query()

        await send({
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-type", b"application/json")],
        })
        await send({
            "type": "http.response.body",
            "body": b'{"ok": true}',
        })

    middleware = ObzivFastAPIMiddleware(sample_asgi_app, service_name="test-fastapi", auto_instrument=False)
    assert ObzivASGIMiddleware is ObzivFastAPIMiddleware

    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/generate",
        "headers": [
            (b"x-trace-id", b"trc_fastapi_custom_123"),
            (b"user-agent", b"pytest-agent"),
            (b"x-forwarded-for", b"10.0.0.5, 159.195.42.80"),
        ],
    }
    messages_sent = []

    async def mock_receive():
        return {"type": "http.request", "body": b""}

    async def mock_send(msg):
        messages_sent.append(msg)

    await middleware(scope, mock_receive, mock_send)

    assert len(sent_spans) == 2

    root_span = [s for s in sent_spans if s["kind"] == "http"][0]
    assert root_span["trace_id"] == "trc_fastapi_custom_123"
    assert root_span["name"] == "POST /api/v1/generate"
    assert root_span["status_code"] == "OK"
    assert root_span["attributes"]["http.method"] == "POST"
    assert root_span["attributes"]["http.client_ip"] == "159.195.42.80"
    assert root_span["attributes"]["http.response_bytes"] == len(b'{"ok": true}')

    child_span = [s for s in sent_spans if s["name"] == "internal_query"][0]
    assert child_span["trace_id"] == "trc_fastapi_custom_123"
    assert child_span["parent_span_id"] == root_span["span_id"]
    assert current_trace_id.get() is None


@pytest.mark.asyncio
async def test_fastapi_asgi_middleware_captures_exception():
    client = ObzivClient(api_key="test_key")
    ObzivClient.set_instance(client)

    sent_spans = []
    client.send_span = lambda s: sent_spans.append(s)

    async def crashing_asgi_app(scope, receive, send):
        raise RuntimeError("boom from fastapi")

    middleware = ObzivASGIMiddleware(crashing_asgi_app, service_name="test-asgi", auto_instrument=False)
    scope = {"type": "http", "method": "GET", "path": "/api/v1/crash", "headers": []}

    with pytest.raises(RuntimeError, match="boom from fastapi"):
        await middleware(scope, lambda: None, lambda _m: None)

    assert len(sent_spans) == 1
    assert sent_spans[0]["status_code"] == "ERROR"
    assert "RuntimeError: boom from fastapi" in sent_spans[0]["error_message"]
    assert sent_spans[0]["line_number"] is not None
    assert current_trace_id.get() is None


def test_flask_middleware_full_request_lifecycle(monkeypatch):
    client = ObzivClient(api_key="test_key")
    ObzivClient.set_instance(client)

    sent_spans = []
    client.record_span = lambda tid, s: sent_spans.append(s)
    client.send_span = lambda s: sent_spans.append(s)

    # Lightweight stub of flask.g and flask.request to exercise full hook execution
    fake_g = types.SimpleNamespace()
    fake_request = types.SimpleNamespace(
        method="POST",
        path="/api/orders",
        host="api.example.com",
        remote_addr="10.0.0.1",
        endpoint="create_order",
        headers={
            "X-Trace-ID": "trc_flask_lifecycle_1",
            "X-Forwarded-For": "159.195.42.80",
            "User-Agent": "pytest-flask",
        },
        environ={"SERVER_PROTOCOL": "HTTP/1.1"},
    )
    fake_flask = types.ModuleType("flask")
    fake_flask.g = fake_g
    fake_flask.request = fake_request
    monkeypatch.setitem(sys.modules, "flask", fake_flask)

    hooks = {}

    def create_order():
        return "ok"

    class FakeFlaskApp:
        view_functions = {"create_order": create_order}

        def before_request(self, fn):
            hooks["before"] = fn
            return fn

        def after_request(self, fn):
            hooks["after"] = fn
            return fn

        def teardown_request(self, fn):
            hooks["teardown"] = fn
            return fn

    app = FakeFlaskApp()
    ObzivFlaskMiddleware(app, service_name="test-flask", auto_instrument=False)

    @observe()
    def nested_flask_work():
        return 42

    hooks["before"]()
    nested_flask_work()
    resp = types.SimpleNamespace(status_code=201, headers={"Content-Length": "18"})
    hooks["after"](resp)
    assert resp.headers["X-Trace-ID"] == "trc_flask_lifecycle_1"
    hooks["teardown"](None)

    assert len(sent_spans) == 2
    root = [s for s in sent_spans if s["kind"] == "http"][0]
    child = [s for s in sent_spans if s["name"] == "nested_flask_work"][0]
    assert root["trace_id"] == "trc_flask_lifecycle_1"
    assert root["status_code"] == "OK"
    assert root["attributes"]["http.status_code"] == 201
    assert root["attributes"]["http.response_bytes"] == 18
    assert root["attributes"]["http.client_ip"] == "159.195.42.80"
    assert root["function_name"] == "create_order"
    assert child["parent_span_id"] == root["span_id"]
    assert current_trace_id.get() is None


def test_generic_wsgi_middleware():
    client = ObzivClient(api_key="test_key")
    ObzivClient.set_instance(client)

    sent_spans = []
    client.record_span = lambda tid, s: sent_spans.append(s)
    client.send_span = lambda s: sent_spans.append(s)

    def raw_wsgi_app(environ, start_response):
        @observe()
        def fetch_items():
            return ["a", "b"]

        fetch_items()
        start_response("200 OK", [("Content-Type", "application/json")])
        return [b'{"items":["a","b"]}']

    wrapped = ObzivWSGIMiddleware(raw_wsgi_app, service_name="test-wsgi", auto_instrument=False)

    captured_headers = []

    def start_response(status, headers, exc_info=None):
        captured_headers.extend(headers)

    environ = {
        "REQUEST_METHOD": "GET",
        "PATH_INFO": "/v1/items",
        "HTTP_HOST": "wsgi.example.com",
        "HTTP_X_TRACE_ID": "trc_wsgi_generic_7",
        "HTTP_X_FORWARDED_FOR": "159.195.42.80",
        "SERVER_PROTOCOL": "HTTP/1.1",
    }
    body = b"".join(wrapped(environ, start_response))

    assert body == b'{"items":["a","b"]}'
    assert ("X-Trace-ID", "trc_wsgi_generic_7") in captured_headers
    assert len(sent_spans) == 2
    root = [s for s in sent_spans if s["kind"] == "http"][0]
    child = [s for s in sent_spans if s["name"] == "fetch_items"][0]
    assert root["trace_id"] == "trc_wsgi_generic_7"
    assert root["attributes"]["http.client_ip"] == "159.195.42.80"
    assert root["attributes"]["http.response_bytes"] == len(body)
    assert root["output_payload"] == {"items": ["a", "b"]}
    assert "input_payload" not in root
    assert child["parent_span_id"] == root["span_id"]
    assert current_trace_id.get() is None


@pytest.mark.asyncio
async def test_fastapi_captures_and_redacts_json_payloads():
    client = ObzivClient(api_key="test_key")
    ObzivClient.set_instance(client)

    sent_spans = []
    client.send_span = lambda s: sent_spans.append(s)

    async def app(scope, receive, send):
        msg = await receive()
        assert b"supersecret" in msg["body"]
        await send({
            "type": "http.response.start",
            "status": 201,
            "headers": [(b"content-type", b"application/json; charset=utf-8")],
        })
        await send({
            "type": "http.response.body",
            "body": b'{"order_id": 99, "access_token": "tok_live_xyz"}',
        })

    middleware = ObzivFastAPIMiddleware(app, service_name="test-fastapi", auto_instrument=False)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/orders",
        "headers": [(b"content-type", b"application/json")],
    }

    async def receive():
        return {"type": "http.request", "body": b'{"sku":"pro","password":"supersecret"}', "more_body": False}

    async def send(_m):
        return None

    await middleware(scope, receive, send)

    assert len(sent_spans) == 1
    root = sent_spans[0]
    assert root["input_payload"] == {"sku": "pro", "password": "***REDACTED***"}
    assert root["output_payload"] == {"order_id": 99, "access_token": "***REDACTED***"}


def test_flask_and_wsgi_capture_and_redact_payloads_and_skip_html(monkeypatch):
    import io

    client = ObzivClient(api_key="test_key")
    ObzivClient.set_instance(client)

    sent_spans = []
    client.send_span = lambda s: sent_spans.append(s)

    # 1. Flask JSON POST + redaction
    fake_g = types.SimpleNamespace()
    fake_request = types.SimpleNamespace(
        method="POST",
        path="/api/invoices",
        host="api.example.com",
        remote_addr="10.0.0.1",
        endpoint=None,
        content_length=42,
        headers={"Content-Type": "application/json"},
        environ={"SERVER_PROTOCOL": "HTTP/1.1"},
        get_data=lambda cache=True: b'{"customer":"Ada","api_key":"sk_secret"}',
    )
    fake_flask = types.ModuleType("flask")
    fake_flask.g = fake_g
    fake_flask.request = fake_request
    monkeypatch.setitem(sys.modules, "flask", fake_flask)

    hooks = {}

    class FakeFlaskApp:
        view_functions = {}

        def before_request(self, fn):
            hooks["before"] = fn
            return fn

        def after_request(self, fn):
            hooks["after"] = fn
            return fn

        def teardown_request(self, fn):
            hooks["teardown"] = fn
            return fn

    ObzivFlaskMiddleware(FakeFlaskApp(), service_name="test-flask", auto_instrument=False)
    hooks["before"]()
    resp = types.SimpleNamespace(
        status_code=201,
        headers={"Content-Type": "application/json", "Content-Length": "24"},
        direct_passthrough=False,
        is_streamed=False,
        get_data=lambda as_text=False: b'{"id": 7, "ok": true}',
    )
    hooks["after"](resp)
    hooks["teardown"](None)

    assert len(sent_spans) == 1
    assert sent_spans[0]["input_payload"] == {"customer": "Ada", "api_key": "***REDACTED***"}
    assert sent_spans[0]["output_payload"] == {"id": 7, "ok": True}

    # 2. WSGI POST preserves wsgi.input for downstream app and skips HTML response capture
    sent_spans.clear()
    downstream_received = []

    def wsgi_post_app(environ, start_response):
        downstream_received.append(environ["wsgi.input"].read())
        start_response("200 OK", [("Content-Type", "text/html")])
        return [b"<html><body>ok</body></html>"]

    raw_body = b'{"subject":"help","secret":"top"}'
    wrapped = ObzivWSGIMiddleware(wsgi_post_app, service_name="test-wsgi", auto_instrument=False)
    environ = {
        "REQUEST_METHOD": "POST",
        "PATH_INFO": "/tickets",
        "CONTENT_TYPE": "application/json",
        "CONTENT_LENGTH": str(len(raw_body)),
        "wsgi.input": io.BytesIO(raw_body),
        "SERVER_PROTOCOL": "HTTP/1.1",
    }
    wrapped(environ, lambda _s, _h, _e=None: None)

    assert downstream_received == [raw_body]
    assert len(sent_spans) == 1
    assert sent_spans[0]["input_payload"] == {"subject": "help", "secret": "***REDACTED***"}
    assert "output_payload" not in sent_spans[0]
