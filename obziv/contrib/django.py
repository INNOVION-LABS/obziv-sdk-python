from datetime import datetime, timezone
import inspect
import ipaddress
import json
import logging
import os
import resource
import sys
import time
import traceback
import uuid
from typing import Any, Optional

from obziv.decorators import current_parent_span_id, current_trace_id

logger = logging.getLogger("obziv.django")


def _utc_iso(ts: Optional[float] = None) -> str:
    return datetime.fromtimestamp(time.time() if ts is None else ts, tz=timezone.utc).isoformat().replace("+00:00", "Z")

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_SENSITIVE_KEYS = (
    "authorization", "api_key", "apikey", "token", "secret", "password", "passwd", "pwd",
    "x-api-key", "cookie", "set-cookie", "credit_card", "card_number", "cvv", "ssn",
    "private_key", "jwt", "session", "bearer", "pin",
)
_MAX_PAYLOAD_CAPTURE_BYTES = 8192
_SENSITIVE_TEXT_JSON_RE = re.compile(
    r'("[^"]*(?:password|passwd|pwd|secret|token|api_?key|authorization|cookie|credit_?card|card_?number|cvv|ssn|private_?key|jwt|session|bearer)[^"]*"\s*:\s*)("[^"\\]*(?:\\.[^"\\]*)*"|[^,}\]\s]+)',
    re.IGNORECASE,
)
_SENSITIVE_TEXT_KV_RE = re.compile(
    r'\b([a-z0-9_.-]*(?:password|passwd|pwd|secret|token|api_?key|authorization|cookie|credit_?card|card_?number|cvv|ssn|private_?key|jwt|session|bearer)[a-z0-9_.-]*\s*[:=]\s*)([^\s&;,"\']+)',
    re.IGNORECASE,
)
_SENSITIVE_BEARER_RE = re.compile(r'\bBearer\s+[A-Za-z0-9._~+/=-]{8,}', re.IGNORECASE)


def _redact_text(text: str) -> str:
    text = _SENSITIVE_TEXT_JSON_RE.sub(r'\1"***REDACTED***"', text)
    text = _SENSITIVE_TEXT_KV_RE.sub(r'\1***REDACTED***', text)
    text = _SENSITIVE_BEARER_RE.sub('Bearer ***REDACTED***', text)
    return text


def _sanitize_query_string(raw_qs: str) -> str:
    if not raw_qs:
        return ""
    try:
        pairs = parse_qsl(raw_qs, keep_blank_values=True)
        redacted = [
            (k, "***REDACTED***" if any(sk in k.lower() for sk in _SENSITIVE_KEYS) else v)
            for k, v in pairs
        ]
        return urlencode(redacted)
    except Exception:
        return _redact_text(raw_qs)


def _sanitize_referer(raw_ref: str) -> str:
    if not raw_ref:
        return ""
    try:
        parts = urlsplit(raw_ref)
        netloc = parts.netloc.split("@")[-1] if "@" in parts.netloc else parts.netloc
        clean_q = _sanitize_query_string(parts.query)
        return urlunsplit((parts.scheme, netloc, parts.path, clean_q, ""))
    except Exception:
        return _redact_text(raw_ref)


def _is_capturable_content_type(content_type: Optional[str]) -> bool:
    """Capture API payloads (JSON/text/form) while skipping HTML pages, binary files, and SSE streams."""
    if not content_type:
        return False
    ct = content_type.split(";", 1)[0].strip().lower()
    if ct in (
        "application/json",
        "application/problem+json",
        "application/vnd.api+json",
        "application/x-www-form-urlencoded",
        "application/graphql",
        "text/plain",
    ):
        return True
    return ct.endswith("+json")


_DEFAULT_IGNORE_PATHS = (
    "/health",
    "/health/",
    "/healthz",
    "/healthz/",
    "/ready",
    "/ready/",
    "/livez",
    "/livez/",
    "/metrics",
    "/metrics/",
)


def _sanitize_payload(value: Any, max_chars: int = 2000) -> Any:
    """Redact secrets and bound payload size before telemetry export."""
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray)):
        try:
            value = value.decode("utf-8", errors="replace")
        except Exception:
            return "<binary>"
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = json.loads(stripped)
            return _sanitize_payload(parsed, max_chars=max_chars)
        except Exception:
            if not stripped.startswith("{") and not stripped.startswith("[") and "=" in stripped:
                try:
                    pairs = parse_qsl(stripped, keep_blank_values=True)
                    if pairs:
                        form_obj = {
                            k: ("***REDACTED***" if any(sk in k.lower() for sk in _SENSITIVE_KEYS) else v)
                            for k, v in pairs[:50]
                        }
                        return form_obj
                except Exception:
                    pass
            safe_str = _redact_text(stripped)
            return safe_str[:max_chars] + ("...(truncated)" if len(safe_str) > max_chars else "")
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            kl = str(k).lower()
            if any(sk in kl for sk in _SENSITIVE_KEYS):
                cleaned[k] = "***REDACTED***"
            else:
                cleaned[k] = _sanitize_payload(v, max_chars=max_chars)
        serialized = json.dumps(cleaned, default=str)
        if len(serialized) > max_chars:
            return {"_truncated": True, "preview": serialized[:max_chars]}
        return cleaned
    if isinstance(value, list):
        return [_sanitize_payload(item, max_chars=max_chars) for item in value[:20]]
    return value


def _get_process_resource_metrics() -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    try:
        rusage = resource.getrusage(resource.RUSAGE_SELF)
        rss = float(rusage.ru_maxrss)
        rss_mb = rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
        if os.path.exists("/proc/self/status"):
            with open("/proc/self/status", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2 and parts[1].isdigit():
                            rss_mb = float(parts[1]) / 1024.0
                        break
        metrics["process.memory.rss_mb"] = round(rss_mb, 2)
    except Exception:
        pass
    try:
        load1, _, _ = os.getloadavg()
        cpus = max(os.cpu_count() or 1, 1)
        metrics["system.cpu.pct"] = round(min(100.0, (load1 / cpus) * 100.0), 1)
    except Exception:
        pass
    return metrics


def _is_private_ip(raw_ip: str) -> bool:
    try:
        ip_obj = ipaddress.ip_address(raw_ip.strip())
        return ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved
    except ValueError:
        return False


def _extract_client_ip(request) -> str:
    meta = getattr(request, "META", {}) or {}
    candidates: list[str] = []
    for header in ("HTTP_CF_CONNECTING_IP", "HTTP_TRUE_CLIENT_IP"):
        val = (meta.get(header) or "").strip()
        if val:
            candidates.append(val)
    forwarded_for = (meta.get("HTTP_X_FORWARDED_FOR") or "").strip()
    if forwarded_for:
        candidates.extend(part.strip() for part in forwarded_for.split(",") if part.strip())
    real_ip = (meta.get("HTTP_X_REAL_IP") or "").strip()
    if real_ip:
        candidates.append(real_ip)
    remote = (meta.get("REMOTE_ADDR") or "").strip()
    if remote:
        candidates.append(remote)

    for ip in candidates:
        if not _is_private_ip(ip):
            return ip
    return candidates[0] if candidates else ""


class ObzivMiddleware:
    """
    Sync + Async (WSGI & ASGI) Django middleware for zero-configuration request tracing,
    DB/HTTP auto-instrumentation, view resolution, and exception tracking with Obziv.

    Installation in Django settings.py:
    -----------------------------------
    MIDDLEWARE = [
        ...,
        'obziv.ObzivDjangoMiddleware',
    ]

    OBZIV = {
        'API_KEY': os.getenv('OBZIV_API_KEY'),
        'SERVICE_NAME': 'my-django-service',
        'INGEST_URL': os.getenv('OBZIV_INGEST_URL', 'https://ingest.obziv.com'),
        'ENVIRONMENT': 'production',
    }
    """

    sync_capable = True
    async_capable = True

    def __init__(self, get_response):
        self.get_response = get_response
        self._is_async = inspect.iscoroutinefunction(get_response)
        try:
            from asgiref.sync import iscoroutinefunction, markcoroutinefunction

            self._is_async = iscoroutinefunction(get_response)
            if self._is_async:
                markcoroutinefunction(self)
        except Exception:
            pass

        obziv_cfg: dict[str, Any] = {}
        try:
            from django.conf import settings
            from django.core.exceptions import ImproperlyConfigured

            if getattr(settings, "configured", False):
                raw_cfg = getattr(settings, "OBZIV", None)
                if not isinstance(raw_cfg, dict):
                    raise ImproperlyConfigured(
                        "ObzivDjangoMiddleware requires an OBZIV = { ... } dict in Django settings.py."
                    )
                if "API_KEY" not in raw_cfg:
                    raise ImproperlyConfigured(
                        "settings.OBZIV must declare 'API_KEY' (or set 'ENABLED': False to disable in tests)."
                    )
                if raw_cfg.get("ENABLED", True) and not str(raw_cfg.get("API_KEY") or "").strip():
                    raise ImproperlyConfigured(
                        "settings.OBZIV['API_KEY'] cannot be empty when ObzivDjangoMiddleware is enabled. "
                        "Provide your OBZIV_API_KEY or set 'ENABLED': False."
                    )
                obziv_cfg = raw_cfg
        except ImportError:
            obziv_cfg = {}

        self._enabled = bool(obziv_cfg.get("ENABLED", True))
        self._ignore_paths = tuple(obziv_cfg.get("IGNORE_PATHS", _DEFAULT_IGNORE_PATHS))
        self._capture_payloads = bool(obziv_cfg.get("CAPTURE_PAYLOADS", True))

        from obziv.client import ObzivClient

        self.client = ObzivClient.get_instance()
        if not self._enabled:
            return

        if obziv_cfg and self.client:
            if obziv_cfg.get("API_KEY"):
                self.client.api_key = obziv_cfg["API_KEY"]
            if obziv_cfg.get("SERVICE_NAME"):
                self.client.service_name = obziv_cfg["SERVICE_NAME"]
            if obziv_cfg.get("INGEST_URL"):
                self.client.base_url = str(obziv_cfg["INGEST_URL"]).rstrip("/")
            if obziv_cfg.get("ENVIRONMENT"):
                self.client.environment = obziv_cfg["ENVIRONMENT"]

        # Zero-config Sentry-style auto-instrumentation (Django ORM, SQLAlchemy, Redis,
        # psycopg, MongoDB, Qdrant/Chroma, requests/httpx/aiohttp/urllib3, ERROR logs)
        if obziv_cfg.get("AUTO_INSTRUMENT", True):
            try:
                from obziv.auto_instrument import auto_instrument

                auto_instrument(
                    capture_db_queries=bool(obziv_cfg.get("TRACK_DB_QUERIES", True)),
                    capture_external_http=bool(obziv_cfg.get("TRACK_EXTERNAL_HTTP", True)),
                    capture_errors=bool(obziv_cfg.get("CAPTURE_ERRORS", True)),
                    db_min_duration_ms=float(obziv_cfg.get("DB_MIN_DURATION_MS", 0.0)),
                )
            except Exception:
                pass

    def _should_skip(self, request) -> bool:
        path = getattr(request, "path", "") or ""
        if path.startswith("/static/") or path in self._ignore_paths:
            return True
        if path == "/" and not request.META.get("HTTP_X_FORWARDED_FOR"):
            remote_addr = request.META.get("REMOTE_ADDR", "")
            if remote_addr in ("127.0.0.1", "::1", ""):
                return True
        return False

    def _prepare_request(self, request):
        trace_id = (
            request.headers.get("X-Trace-ID")
            or request.headers.get("X-Request-ID")
            or f"trc_{uuid.uuid4().hex[:16]}"
        )
        root_span_id = f"spn_root_{uuid.uuid4().hex[:12]}"
        t_token = current_trace_id.set(trace_id)
        s_token = current_parent_span_id.set(root_span_id)

        req_body = None
        if self._capture_payloads and getattr(request, "method", "") in ("POST", "PUT", "PATCH"):
            req_ct = getattr(request, "content_type", "") or request.META.get("CONTENT_TYPE", "")
            raw_len = request.META.get("CONTENT_LENGTH") or "0"
            try:
                content_len = int(raw_len)
            except Exception:
                content_len = 0
            if _is_capturable_content_type(req_ct) and (content_len <= 0 or content_len <= _MAX_PAYLOAD_CAPTURE_BYTES):
                try:
                    req_body = request.body[:_MAX_PAYLOAD_CAPTURE_BYTES]
                except Exception:
                    req_body = None

        return trace_id, root_span_id, t_token, s_token, time.time(), time.perf_counter(), req_body

    def _finish_request(
        self,
        request,
        trace_id: str,
        root_span_id: str,
        t_token,
        s_token,
        start_time: float,
        start_perf: float,
        req_body: Any,
        response: Any,
        exception: Optional[BaseException],
    ) -> None:
        try:
            duration_ms = (time.perf_counter() - start_perf) * 1000.0
            start_iso = _utc_iso(start_time)
            end_iso = _utc_iso(start_time + max(duration_ms, 0.0) / 1000.0)
            status_code = getattr(response, "status_code", 500 if exception else 200)

            view_func = getattr(request, "_obziv_view_func", None)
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
            if not file_path and view_func:
                try:
                    target_func = getattr(view_func, "view_class", view_func)
                    file_path = inspect.getsourcefile(target_func)
                    _, start_line = inspect.getsourcelines(target_func)
                    line_number = start_line
                    func_name = getattr(target_func, "__name__", None)
                except Exception:
                    pass

            client_ip = _extract_client_ip(request)
            query_string = request.META.get("QUERY_STRING", "")
            attrs: dict[str, Any] = {
                "http.method": request.method,
                "http.path": request.path,
                "http.route": request.path,
                "http.status_code": status_code,
                "http.user_agent": (request.headers.get("User-Agent", "") or "")[:250],
                "process.component": "api",
                **_get_process_resource_metrics(),
            }
            if client_ip:
                attrs["http.client_ip"] = client_ip
            if query_string:
                attrs["http.query_string"] = query_string[:500]
            country = (
                request.META.get("HTTP_CF_IPCOUNTRY")
                or request.META.get("HTTP_X_COUNTRY_CODE")
                or request.META.get("HTTP_X_VERCEL_IP_COUNTRY")
                or ""
            ).strip()
            if country and country.upper() != "XX":
                attrs["http.country"] = country.upper()[:8]
            city = (
                request.META.get("HTTP_CF_IPCITY")
                or request.META.get("HTTP_X_CITY")
                or request.META.get("HTTP_X_VERCEL_IP_CITY")
                or ""
            ).strip()
            if city:
                attrs["http.city"] = city[:80]
            referer = request.META.get("HTTP_REFERER", "").strip()
            if referer:
                attrs["http.referer"] = referer[:200]
            protocol = (
                request.META.get("HTTP_X_FORWARDED_PROTOCOL")
                or request.META.get("HTTP_X_HTTP_VERSION")
                or ""
            ).strip()
            if not protocol:
                via = request.META.get("HTTP_VIA", "").strip()
                if via.startswith("3.") or "h3" in via.lower():
                    protocol = "HTTP/3"
                elif via.startswith("2.") or "h2" in via.lower():
                    protocol = "HTTP/2"
            if not protocol:
                protocol = request.META.get("SERVER_PROTOCOL", "").strip()
            if protocol:
                attrs["http.protocol"] = protocol[:20]

            resp_bytes = 0
            if response is not None:
                try:
                    raw_cl = response.get("Content-Length") if hasattr(response, "get") else None
                    if raw_cl is not None:
                        resp_bytes = int(raw_cl)
                    elif not getattr(response, "streaming", False) and hasattr(response, "content"):
                        resp_bytes = len(response.content or b"")
                except Exception:
                    resp_bytes = 0
            if resp_bytes > 0:
                attrs["http.response_bytes"] = resp_bytes

            error_msg = None
            if exception is not None:
                error_msg = f"{type(exception).__name__}: {exception}"[:500]
            elif status_code >= 500:
                error_msg = f"HTTP {status_code} on {request.method} {request.path}"

            span: dict[str, Any] = {
                "trace_id": trace_id,
                "span_id": root_span_id,
                "name": f"{request.method} {request.path}",
                "kind": "http",
                "start_time": start_iso,
                "end_time": end_iso,
                "duration_ms": round(duration_ms, 2),
                "status_code": "ERROR" if (exception or status_code >= 500) else "OK",
                "error_message": error_msg,
                "file_path": file_path,
                "line_number": line_number,
                "function_name": func_name,
                "attributes": attrs,
            }
            if self._capture_payloads:
                req_ct = getattr(request, "content_type", None) or (getattr(request, "META", {}) or {}).get("CONTENT_TYPE")
                if req_body and (not req_ct or _is_capturable_content_type(req_ct)):
                    safe_in = _sanitize_payload(req_body)
                    if safe_in is not None:
                        span["input_payload"] = safe_in
                if response is not None and not getattr(response, "streaming", False) and hasattr(response, "content"):
                    try:
                        resp_ct = response.get("Content-Type") if hasattr(response, "get") else None
                        if not resp_ct or _is_capturable_content_type(resp_ct):
                            safe_out = _sanitize_payload(response.content[:_MAX_PAYLOAD_CAPTURE_BYTES])
                            if safe_out is not None:
                                span["output_payload"] = safe_out
                    except Exception:
                        pass

            if self.client and self.client.api_key:
                self.client.send_span(span)
        finally:
            current_trace_id.reset(t_token)
            current_parent_span_id.reset(s_token)

    def _wrap_sync_stream(
        self,
        request,
        response,
        trace_id: str,
        root_span_id: str,
        start_time: float,
        start_perf: float,
        req_body: Any,
    ):
        original_content = response.streaming_content

        def _gen():
            t_tok = current_trace_id.set(trace_id)
            s_tok = current_parent_span_id.set(root_span_id)
            stream_exc: Optional[BaseException] = None
            try:
                for chunk in original_content:
                    yield chunk
            except Exception as exc:
                stream_exc = exc
                raise
            finally:
                self._finish_request(
                    request,
                    trace_id,
                    root_span_id,
                    t_tok,
                    s_tok,
                    start_time,
                    start_perf,
                    req_body,
                    response,
                    stream_exc,
                )

        response.streaming_content = _gen()
        return response

    def _wrap_async_stream(
        self,
        request,
        response,
        trace_id: str,
        root_span_id: str,
        start_time: float,
        start_perf: float,
        req_body: Any,
    ):
        original_content = response.streaming_content

        async def _agen():
            t_tok = current_trace_id.set(trace_id)
            s_tok = current_parent_span_id.set(root_span_id)
            stream_exc: Optional[BaseException] = None
            try:
                async for chunk in original_content:
                    yield chunk
            except Exception as exc:
                stream_exc = exc
                raise
            finally:
                self._finish_request(
                    request,
                    trace_id,
                    root_span_id,
                    t_tok,
                    s_tok,
                    start_time,
                    start_perf,
                    req_body,
                    response,
                    stream_exc,
                )

        response.streaming_content = _agen()
        return response

    def __call__(self, request):
        if self._is_async:
            return self.__acall__(request)

        if not self._enabled or not self.client or not self.client.api_key or self._should_skip(request):
            return self.get_response(request)

        trace_id, root_span_id, t_token, s_token, start_time, start_perf, req_body = self._prepare_request(request)
        response = None
        exception = None
        deferred_to_stream = False
        try:
            response = self.get_response(request)
            if response and hasattr(response, "headers"):
                response.headers["X-Trace-ID"] = trace_id
            if response is not None and getattr(response, "streaming", False) is True and hasattr(response, "streaming_content"):
                deferred_to_stream = True
                if hasattr(response.streaming_content, "__aiter__"):
                    return self._wrap_async_stream(
                        request, response, trace_id, root_span_id, start_time, start_perf, req_body
                    )
                return self._wrap_sync_stream(
                    request, response, trace_id, root_span_id, start_time, start_perf, req_body
                )
            return response
        except Exception as exc:
            exception = exc
            raise
        finally:
            if deferred_to_stream:
                current_trace_id.reset(t_token)
                current_parent_span_id.reset(s_token)
            else:
                self._finish_request(
                    request, trace_id, root_span_id, t_token, s_token, start_time, start_perf, req_body, response, exception
                )

    async def __acall__(self, request):
        if not self._enabled or not self.client or not self.client.api_key or self._should_skip(request):
            return await self.get_response(request)

        trace_id, root_span_id, t_token, s_token, start_time, start_perf, req_body = self._prepare_request(request)
        response = None
        exception = None
        deferred_to_stream = False
        try:
            response = await self.get_response(request)
            if response and hasattr(response, "headers"):
                response.headers["X-Trace-ID"] = trace_id
            if response is not None and getattr(response, "streaming", False) is True and hasattr(response, "streaming_content"):
                deferred_to_stream = True
                if hasattr(response.streaming_content, "__aiter__"):
                    return self._wrap_async_stream(
                        request, response, trace_id, root_span_id, start_time, start_perf, req_body
                    )
                return self._wrap_sync_stream(
                    request, response, trace_id, root_span_id, start_time, start_perf, req_body
                )
            return response
        except Exception as exc:
            exception = exc
            raise
        finally:
            if deferred_to_stream:
                current_trace_id.reset(t_token)
                current_parent_span_id.reset(s_token)
            else:
                self._finish_request(
                    request, trace_id, root_span_id, t_token, s_token, start_time, start_perf, req_body, response, exception
                )

    def process_view(self, request, view_func, view_args, view_kwargs):
        request._obziv_view_func = view_func
        return None
