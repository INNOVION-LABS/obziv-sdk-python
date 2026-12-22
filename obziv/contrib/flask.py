import inspect
import logging
import time
import traceback
import uuid
from typing import Any, Optional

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

logger = logging.getLogger("obziv.flask")


def _extract_flask_client_ip(request: Any) -> str:
    candidates: list[str] = []
    for header in ("CF-Connecting-IP", "True-Client-IP"):
        val = (request.headers.get(header) or "").strip()
        if val:
            candidates.append(val)
    xff = (request.headers.get("X-Forwarded-For") or "").strip()
    if xff:
        candidates.extend(p.strip() for p in xff.split(",") if p.strip())
    real_ip = (request.headers.get("X-Real-IP") or "").strip()
    if real_ip:
        candidates.append(real_ip)
    remote = (getattr(request, "remote_addr", "") or "").strip()
    if remote:
        candidates.append(remote)
    for ip in candidates:
        if not _is_private_ip(ip):
            return ip
    return candidates[0] if candidates else ""


class ObzivFlaskMiddleware:
    """
    Flask & WSGI middleware for zero-configuration HTTP request tracing,
    auto-instrumentation (SQLAlchemy/psycopg/Redis/requests/httpx/ERROR logs),
    source code endpoint correlation, and context propagation to child spans.
    """

    def __init__(
        self,
        app: Optional[Any] = None,
        service_name: Optional[str] = None,
        environment: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        ignore_paths: Optional[tuple[str, ...]] = None,
        auto_instrument: bool = True,
        capture_payloads: bool = True,
    ):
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

        if app is not None:
            self.init_app(app)

    def _should_skip(self, request: Any) -> bool:
        path = getattr(request, "path", "") or ""
        if path.startswith("/static/") or path in self._ignore_paths:
            return True
        if path == "/" and not request.headers.get("X-Forwarded-For"):
            if (getattr(request, "remote_addr", "") or "") in ("127.0.0.1", "::1", ""):
                return True
        return False

    def init_app(self, app: Any):
        try:
            from flask import g, request
        except ImportError:
            logger.warning("Flask package not installed. ObzivFlaskMiddleware registered in passive mode.")
            if hasattr(app, "before_request"):
                app.before_request(lambda: None)
            if hasattr(app, "after_request"):
                app.after_request(lambda res: res)
            if hasattr(app, "teardown_request"):
                app.teardown_request(lambda exc: None)
            return

        @app.before_request
        def _before_request():
            if not self.client or not self.client.api_key or self._should_skip(request):
                return
            trace_id = (
                request.headers.get("X-Trace-ID")
                or request.headers.get("X-Request-ID")
                or request.headers.get("traceparent")
                or f"trc_{uuid.uuid4().hex[:16]}"
            )
            root_span_id = f"spn_root_{uuid.uuid4().hex[:12]}"

            g._obziv_trace_id = trace_id
            g._obziv_span_id = root_span_id
            g._obziv_start_time = time.time()
            g._obziv_start_perf = time.perf_counter()
            g._obziv_start_iso = _utc_iso(g._obziv_start_time)
            g._obziv_resp_bytes = 0
            g._obziv_req_body = None
            g._obziv_resp_body = None

            if (
                self._capture_payloads
                and str(getattr(request, "method", "GET")).upper() not in ("GET", "HEAD", "OPTIONS", "TRACE")
                and _is_capturable_content_type(request.headers.get("Content-Type"))
                and hasattr(request, "get_data")
            ):
                try:
                    cl = getattr(request, "content_length", None)
                    if cl is None or int(cl) <= _MAX_PAYLOAD_CAPTURE_BYTES:
                        raw_in = request.get_data(cache=True)
                        if raw_in:
                            g._obziv_req_body = raw_in[:_MAX_PAYLOAD_CAPTURE_BYTES]
                except Exception:
                    pass

            g._obziv_t_token = current_trace_id.set(trace_id)
            g._obziv_s_token = current_parent_span_id.set(root_span_id)

        @app.after_request
        def _after_request(response):
            trace_id = getattr(g, "_obziv_trace_id", None)
            if trace_id:
                response.headers["X-Trace-ID"] = trace_id
            g._obziv_status_code = response.status_code
            try:
                raw_cl = response.headers.get("Content-Length")
                if raw_cl is not None:
                    g._obziv_resp_bytes = int(raw_cl)
                elif hasattr(response, "calculate_content_length"):
                    g._obziv_resp_bytes = int(response.calculate_content_length() or 0)
            except Exception:
                g._obziv_resp_bytes = 0
            if (
                self._capture_payloads
                and trace_id
                and not getattr(response, "direct_passthrough", False)
                and not getattr(response, "is_streamed", False)
                and hasattr(response, "get_data")
            ):
                try:
                    resp_ct = response.headers.get("Content-Type") or getattr(response, "mimetype", None)
                    if _is_capturable_content_type(resp_ct):
                        raw_out = response.get_data(as_text=False)
                        if raw_out:
                            g._obziv_resp_body = raw_out[:_MAX_PAYLOAD_CAPTURE_BYTES]
                except Exception:
                    pass
            return response

        @app.teardown_request
        def _teardown_request(exception=None):
            trace_id = getattr(g, "_obziv_trace_id", None)
            if not trace_id:
                return

            root_span_id = getattr(g, "_obziv_span_id", "")
            start_time = getattr(g, "_obziv_start_time", time.time())
            start_iso = getattr(g, "_obziv_start_iso", _utc_iso(start_time))
            start_perf = getattr(g, "_obziv_start_perf", time.perf_counter())
            duration_ms = (time.perf_counter() - start_perf) * 1000.0
            status_code = getattr(g, "_obziv_status_code", 500 if exception else 200)
            resp_bytes = int(getattr(g, "_obziv_resp_bytes", 0) or 0)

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
                endpoint_name = request.endpoint
                if endpoint_name and endpoint_name in app.view_functions:
                    view_fn = app.view_functions[endpoint_name]
                    try:
                        file_path = inspect.getsourcefile(view_fn)
                        _, start_line = inspect.getsourcelines(view_fn)
                        line_number = start_line
                        func_name = getattr(view_fn, "__name__", None)
                    except Exception:
                        pass

            client_ip = _extract_flask_client_ip(request)
            protocol = (
                request.headers.get("X-Forwarded-Protocol")
                or request.headers.get("X-HTTP-Version")
                or ""
            ).strip()
            if not protocol:
                via = (request.headers.get("Via") or "").strip()
                if via.startswith("3.") or "h3" in via.lower():
                    protocol = "HTTP/3"
                elif via.startswith("2.") or "h2" in via.lower():
                    protocol = "HTTP/2"
            if not protocol:
                protocol = request.environ.get("SERVER_PROTOCOL", "HTTP/1.1")

            attrs = {
                "http.method": request.method,
                "http.path": request.path,
                "http.route": request.path,
                "http.status_code": status_code,
                "http.user_agent": request.headers.get("User-Agent"),
                "http.host": request.host,
                "http.client_ip": client_ip,
                "http.referer": request.headers.get("Referer"),
                "http.country": (
                    request.headers.get("CF-IPCountry")
                    or request.headers.get("X-Country-Code")
                    or request.headers.get("X-Vercel-IP-Country")
                ),
                "http.city": request.headers.get("CF-IPCity") or request.headers.get("X-Vercel-IP-City"),
                "http.protocol": protocol[:20],
                "process.component": "api",
                **_get_process_resource_metrics(),
            }
            if resp_bytes > 0:
                attrs["http.response_bytes"] = resp_bytes

            error_msg = None
            if exception:
                error_msg = f"{type(exception).__name__}: {exception}"
            elif status_code >= 500:
                error_msg = f"HTTP {status_code} on {request.method} {request.path}"

            span_payload = {
                "trace_id": trace_id,
                "span_id": root_span_id,
                "name": f"{request.method} {request.path}",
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
                req_body = getattr(g, "_obziv_req_body", None)
                if req_body:
                    safe_in = _sanitize_payload(req_body)
                    if safe_in is not None:
                        span_payload["input_payload"] = safe_in
                resp_body = getattr(g, "_obziv_resp_body", None)
                if resp_body:
                    safe_out = _sanitize_payload(resp_body)
                    if safe_out is not None:
                        span_payload["output_payload"] = safe_out

            if self.client:
                self.client.send_span(span_payload)

            t_token = getattr(g, "_obziv_t_token", None)
            s_token = getattr(g, "_obziv_s_token", None)
            if t_token:
                current_trace_id.reset(t_token)
            if s_token:
                current_parent_span_id.reset(s_token)
