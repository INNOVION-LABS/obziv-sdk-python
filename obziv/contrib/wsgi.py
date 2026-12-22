import io
import time
import traceback
import uuid
from typing import Any, Callable, Iterable, Optional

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


def _extract_wsgi_client_ip(environ: dict) -> str:
    candidates: list[str] = []
    for key in ("HTTP_CF_CONNECTING_IP", "HTTP_TRUE_CLIENT_IP"):
        val = (environ.get(key) or "").strip()
        if val:
            candidates.append(val)
    xff = (environ.get("HTTP_X_FORWARDED_FOR") or "").strip()
    if xff:
        candidates.extend(p.strip() for p in xff.split(",") if p.strip())
    real_ip = (environ.get("HTTP_X_REAL_IP") or "").strip()
    if real_ip:
        candidates.append(real_ip)
    remote = (environ.get("REMOTE_ADDR") or "").strip()
    if remote:
        candidates.append(remote)
    for ip in candidates:
        if not _is_private_ip(ip):
            return ip
    return candidates[0] if candidates else ""


class ObzivWSGIMiddleware:
    """
    Framework-agnostic PEP-3333 WSGI middleware for Bottle, Pyramid, Falcon,
    CherryPy, Flask, or any Python WSGI application.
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

    def _should_skip(self, path: str, environ: dict) -> bool:
        if path.startswith("/static/") or path in self._ignore_paths:
            return True
        if path == "/" and not environ.get("HTTP_X_FORWARDED_FOR"):
            if (environ.get("REMOTE_ADDR") or "") in ("127.0.0.1", "::1", ""):
                return True
        return False

    def __call__(self, environ: dict, start_response: Callable) -> Iterable[bytes]:
        path = environ.get("PATH_INFO", "/") or "/"
        if not self.client or not self.client.api_key or self._should_skip(path, environ):
            return self.app(environ, start_response)

        trace_id = (
            environ.get("HTTP_X_TRACE_ID")
            or environ.get("HTTP_X_REQUEST_ID")
            or environ.get("HTTP_TRACEPARENT")
            or f"trc_{uuid.uuid4().hex[:16]}"
        )
        root_span_id = f"spn_root_{uuid.uuid4().hex[:12]}"

        t_token = current_trace_id.set(trace_id)
        s_token = current_parent_span_id.set(root_span_id)

        start_time = time.time()
        start_perf = time.perf_counter()
        start_iso = _utc_iso(start_time)

        method = environ.get("REQUEST_METHOD", "GET")
        status_code = 500
        response_bytes = 0
        exception: Optional[BaseException] = None
        req_body_bytes: Optional[bytes] = None
        resp_body_bytes: Optional[bytes] = None
        resp_content_type: Optional[str] = None

        if (
            self._capture_payloads
            and method.upper() not in ("GET", "HEAD", "OPTIONS", "TRACE")
            and _is_capturable_content_type(environ.get("CONTENT_TYPE"))
        ):
            try:
                raw_cl = environ.get("CONTENT_LENGTH")
                cl = int(raw_cl) if raw_cl not in (None, "") else 0
                wsgi_in = environ.get("wsgi.input")
                if wsgi_in is not None and 0 < cl <= _MAX_PAYLOAD_CAPTURE_BYTES:
                    data = wsgi_in.read(cl)
                    if data:
                        req_body_bytes = data
                        environ["wsgi.input"] = io.BytesIO(data)
            except Exception:
                pass

        def wrapped_start_response(status: str, headers: list, exc_info: Any = None):
            nonlocal status_code, resp_content_type
            try:
                status_code = int(str(status).split(" ", 1)[0])
            except Exception:
                status_code = 200
            out_headers = list(headers)
            for hk, hv in out_headers:
                if str(hk).lower() == "content-type":
                    resp_content_type = str(hv)
                    break
            out_headers.append(("X-Trace-ID", trace_id))
            return start_response(status, out_headers, exc_info)

        try:
            body_iter = self.app(environ, wrapped_start_response)
            chunks = list(body_iter)
            if hasattr(body_iter, "close"):
                body_iter.close()
            captured_resp_chunks: list[bytes] = []
            captured_resp_len = 0
            should_capture_resp = self._capture_payloads and _is_capturable_content_type(resp_content_type)
            for chunk in chunks:
                if chunk:
                    response_bytes += len(chunk)
                    if should_capture_resp and captured_resp_len < _MAX_PAYLOAD_CAPTURE_BYTES:
                        take = chunk[: _MAX_PAYLOAD_CAPTURE_BYTES - captured_resp_len]
                        captured_resp_chunks.append(take)
                        captured_resp_len += len(take)
            if captured_resp_chunks:
                resp_body_bytes = b"".join(captured_resp_chunks)
            return chunks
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

            protocol = (
                environ.get("HTTP_X_FORWARDED_PROTOCOL")
                or environ.get("HTTP_X_HTTP_VERSION")
                or environ.get("SERVER_PROTOCOL")
                or "HTTP/1.1"
            ).strip()

            attrs = {
                "http.method": method,
                "http.path": path,
                "http.route": path,
                "http.status_code": status_code,
                "http.user_agent": environ.get("HTTP_USER_AGENT"),
                "http.host": environ.get("HTTP_HOST") or environ.get("SERVER_NAME"),
                "http.client_ip": _extract_wsgi_client_ip(environ),
                "http.referer": environ.get("HTTP_REFERER"),
                "http.country": (
                    environ.get("HTTP_CF_IPCOUNTRY")
                    or environ.get("HTTP_X_COUNTRY_CODE")
                    or environ.get("HTTP_X_VERCEL_IP_COUNTRY")
                ),
                "http.city": environ.get("HTTP_CF_IPCITY") or environ.get("HTTP_X_VERCEL_IP_CITY"),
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

            span_payload: dict[str, Any] = {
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
                if req_body_bytes:
                    safe_in = _sanitize_payload(req_body_bytes)
                    if safe_in is not None:
                        span_payload["input_payload"] = safe_in
                if resp_body_bytes:
                    safe_out = _sanitize_payload(resp_body_bytes)
                    if safe_out is not None:
                        span_payload["output_payload"] = safe_out

            self.client.send_span(span_payload)

            current_trace_id.reset(t_token)
            current_parent_span_id.reset(s_token)
