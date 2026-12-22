import inspect
import logging
import time
import traceback
import uuid
from typing import Callable, Optional

from obziv.client import ObzivClient
from obziv.contrib.django import (
    _DEFAULT_IGNORE_PATHS,
    _MAX_PAYLOAD_CAPTURE_BYTES,
    _get_process_resource_metrics,
    _is_capturable_content_type,
    _is_private_ip,
    _sanitize_payload,
    _utc_iso,
)
from obziv.decorators import current_parent_span_id, current_trace_id

logger = logging.getLogger("obziv.fastapi")


def _extract_asgi_client_ip(header_map: dict[str, str], scope: dict) -> str:
    candidates: list[str] = []
    for key in ("cf-connecting-ip", "true-client-ip"):
        val = (header_map.get(key) or "").strip()
        if val:
            candidates.append(val)
    xff = (header_map.get("x-forwarded-for") or "").strip()
    if xff:
        candidates.extend(p.strip() for p in xff.split(",") if p.strip())
    real_ip = (header_map.get("x-real-ip") or "").strip()
    if real_ip:
        candidates.append(real_ip)
    client = scope.get("client")
    if client and client[0]:
        candidates.append(str(client[0]).strip())
    for ip in candidates:
        if not _is_private_ip(ip):
            return ip
    return candidates[0] if candidates else ""


class ObzivFastAPIMiddleware:
    """
    FastAPI & Starlette ASGI middleware for zero-configuration HTTP request tracing,
    auto-instrumentation (SQLAlchemy/asyncpg/psycopg/Redis/httpx/ERROR logs),
    source code endpoint correlation, and context propagation to child spans.
    """

    def __init__(
        self,
        app: Callable,
        service_name: Optional[str] = None,
        environment: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        ignore_paths: Optional[tuple[str, ...]] = None,
        auto_instrument: bool = True,
        capture_payloads: bool = True,
    ):
        self.app = app
        self._ignore_paths = tuple(ignore_paths) if ignore_paths is not None else _DEFAULT_IGNORE_PATHS
        self._capture_payloads = bool(capture_payloads)
        self.client = ObzivClient.get_instance()
        if not self.client:
            self.client = ObzivClient(
                api_key=api_key,
                base_url=base_url,
                service_name=service_name,
                environment=environment,
            )
            ObzivClient.set_instance(self.client)
        else:
            if service_name:
                self.client.service_name = service_name
            if environment:
                self.client.environment = environment
            if api_key:
                self.client.api_key = api_key
            if base_url:
                self.client.base_url = base_url.rstrip("/")

        if auto_instrument:
            try:
                from obziv.auto_instrument import auto_instrument as _enable_auto

                _enable_auto()
            except Exception:
                pass

    def _should_skip(self, path: str, header_map: dict[str, str], scope: dict) -> bool:
        if path.startswith("/static/") or path in self._ignore_paths:
            return True
        if path == "/" and not header_map.get("x-forwarded-for"):
            client = scope.get("client")
            remote = str(client[0]) if client and client[0] else ""
            if remote in ("127.0.0.1", "::1", ""):
                return True
        return False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        header_map = {k.decode("latin1").lower(): v.decode("latin1") for k, v in headers.items()}
        path = scope.get("path", "/")
        if not self.client or not self.client.api_key or self._should_skip(path, header_map, scope):
            await self.app(scope, receive, send)
            return

        trace_id = (
            header_map.get("x-trace-id")
            or header_map.get("x-request-id")
            or header_map.get("traceparent")
            or f"trc_{uuid.uuid4().hex[:16]}"
        )
        root_span_id = f"spn_root_{uuid.uuid4().hex[:12]}"

        t_token = current_trace_id.set(trace_id)
        s_token = current_parent_span_id.set(root_span_id)

        start_time = time.time()
        start_perf = time.perf_counter()
        start_iso = _utc_iso(start_time)

        method = scope.get("method", "GET")
        status_code = 500
        response_bytes = 0
        exception: Optional[BaseException] = None

        should_capture_req = (
            self._capture_payloads
            and method.upper() not in ("GET", "HEAD", "OPTIONS", "TRACE")
            and _is_capturable_content_type(header_map.get("content-type"))
        )
        req_chunks: list[bytes] = []
        req_captured_len = 0

        async def receive_wrapper():
            nonlocal req_captured_len
            message = await receive()
            if should_capture_req and isinstance(message, dict) and message.get("type") == "http.request":
                body_chunk = message.get("body")
                if body_chunk and req_captured_len < _MAX_PAYLOAD_CAPTURE_BYTES:
                    take = body_chunk[: _MAX_PAYLOAD_CAPTURE_BYTES - req_captured_len]
                    req_chunks.append(take)
                    req_captured_len += len(take)
            return message

        capture_resp_body = False
        resp_chunks: list[bytes] = []
        resp_captured_len = 0

        async def send_wrapper(message):
            nonlocal status_code, response_bytes, capture_resp_body, resp_captured_len
            if message["type"] == "http.response.start":
                status_code = message.get("status", 200)
                resp_headers = list(message.get("headers", []))
                if self._capture_payloads:
                    resp_ct = None
                    for hk, hv in resp_headers:
                        if hk.decode("latin1").lower() == "content-type":
                            resp_ct = hv.decode("latin1")
                            break
                    capture_resp_body = _is_capturable_content_type(resp_ct)
                resp_headers.append((b"x-trace-id", trace_id.encode("latin1")))
                message["headers"] = resp_headers
            elif message["type"] == "http.response.body":
                body_chunk = message.get("body")
                if body_chunk:
                    response_bytes += len(body_chunk)
                    if capture_resp_body and resp_captured_len < _MAX_PAYLOAD_CAPTURE_BYTES:
                        take = body_chunk[: _MAX_PAYLOAD_CAPTURE_BYTES - resp_captured_len]
                        resp_chunks.append(take)
                        resp_captured_len += len(take)
            await send(message)

        try:
            await self.app(scope, receive_wrapper if should_capture_req else receive, send_wrapper)
        except Exception as exc:
            exception = exc
            status_code = 500
            raise
        finally:
            duration_ms = (time.perf_counter() - start_perf) * 1000.0

            file_path = None
            line_number = None
            func_name = None
            if exception and getattr(exception, "__traceback__", None):
                try:
                    frames = traceback.extract_tb(exception.__traceback__)
                    chosen = frames[-1] if frames else None
                    for fr in reversed(frames):
                        fn = fr.filename.replace("\\", "/")
                        if "/site-packages/" not in fn and "/usr/local/lib/" not in fn:
                            chosen = fr
                            break
                    if chosen:
                        file_path = chosen.filename
                        line_number = chosen.lineno
                        func_name = chosen.name
                except Exception:
                    pass
            if not file_path:
                endpoint = scope.get("endpoint")
                if endpoint:
                    try:
                        file_path = inspect.getsourcefile(endpoint)
                        _, start_line = inspect.getsourcelines(endpoint)
                        line_number = start_line
                        func_name = getattr(endpoint, "__name__", None)
                    except Exception:
                        pass

            client_ip = _extract_asgi_client_ip(header_map, scope)

            protocol = (
                header_map.get("x-forwarded-protocol")
                or header_map.get("x-http-version")
                or ""
            ).strip()
            if not protocol:
                via = (header_map.get("via") or "").strip()
                if via.startswith("3.") or "h3" in via.lower():
                    protocol = "HTTP/3"
                elif via.startswith("2.") or "h2" in via.lower():
                    protocol = "HTTP/2"
            if not protocol:
                protocol = f"HTTP/{scope.get('http_version', '1.1')}"

            attrs = {
                "http.method": method,
                "http.path": path,
                "http.route": path,
                "http.status_code": status_code,
                "http.user_agent": header_map.get("user-agent"),
                "http.host": header_map.get("host"),
                "http.client_ip": client_ip,
                "http.referer": header_map.get("referer"),
                "http.country": (
                    header_map.get("cf-ipcountry")
                    or header_map.get("x-country-code")
                    or header_map.get("x-vercel-ip-country")
                ),
                "http.city": header_map.get("cf-ipcity") or header_map.get("x-vercel-ip-city"),
                "http.protocol": protocol[:20],
                "process.component": "api",
                **_get_process_resource_metrics(),
            }
            if response_bytes > 0:
                attrs["http.response_bytes"] = response_bytes

            error_msg = None
            if exception:
                error_msg = f"{type(exception).__name__}: {exception}"
            elif status_code >= 500:
                error_msg = f"HTTP {status_code} on {method} {path}"

            span_payload = {
                "trace_id": trace_id,
                "span_id": root_span_id,
                "name": f"{method} {path}",
                "kind": "http",
                "start_time": start_iso,
                "end_time": _utc_iso(start_time + max(duration_ms, 0.0) / 1000.0),
                "duration_ms": round(duration_ms, 2),
                "status_code": "ERROR" if (exception or status_code >= 500) else "OK",
                "error_message": error_msg,
                "file_path": file_path,
                "line_number": line_number,
                "function_name": func_name,
                "attributes": attrs,
            }
            if self._capture_payloads:
                if req_chunks:
                    safe_in = _sanitize_payload(b"".join(req_chunks))
                    if safe_in is not None:
                        span_payload["input_payload"] = safe_in
                if resp_chunks:
                    safe_out = _sanitize_payload(b"".join(resp_chunks))
                    if safe_out is not None:
                        span_payload["output_payload"] = safe_out

            if self.client:
                self.client.send_span(span_payload)

            current_trace_id.reset(t_token)
            current_parent_span_id.reset(s_token)


# Pure ASGI 3.0 alias for Starlette, Litestar, Quart, Sanic, and any ASGI framework
ObzivASGIMiddleware = ObzivFastAPIMiddleware

