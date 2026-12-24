import os
import re
import json
import time
import atexit
import linecache
import queue
import threading
import logging
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Optional, Any

try:
    import requests
except ImportError:  # pragma: no cover - stdlib urllib fallback keeps SDK zero-dependency
    requests = None

logger = logging.getLogger("obziv")

_CODE_CTX_SKIP_MARKERS = (
    "/site-packages/",
    "/dist-packages/",
    "/usr/lib/python",
    "/usr/local/lib/python",
    "<frozen ",
    "<string>",
)
_CODE_CTX_SECRET_RE = re.compile(
    r"(obz_live_[A-Za-z0-9_\-]{12,}|sk-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|Bearer\s+[A-Za-z0-9._~+/=-]{12,})",
    re.IGNORECASE,
)


def _extract_local_code_context(
    file_path: Optional[str],
    line_number: Optional[int],
    radius: int = 5,
) -> Optional[dict[str, Any]]:
    """Read ±radius lines around file_path:line_number from local source via stdlib linecache."""
    if not file_path or not line_number:
        return None
    try:
        target = int(line_number)
        if target < 1:
            return None
        raw = str(file_path)
        norm = raw.replace("\\", "/")
        if any(marker in norm for marker in _CODE_CTX_SKIP_MARKERS):
            return None

        resolved = raw
        if not os.path.isabs(resolved):
            resolved = os.path.join(os.getcwd(), raw)
        if not os.path.isfile(resolved):
            return None

        all_lines = linecache.getlines(resolved)
        if not all_lines or target > len(all_lines):
            return None

        start_line = max(1, target - radius)
        end_line = min(len(all_lines), target + radius)
        snippet_lines: list[dict[str, Any]] = []
        for ln in range(start_line, end_line + 1):
            text = all_lines[ln - 1].rstrip("\r\n")
            if len(text) > 240:
                text = text[:240] + "…"
            text = _CODE_CTX_SECRET_RE.sub("***REDACTED***", text)
            snippet_lines.append(
                {
                    "line_number": ln,
                    "content": text,
                    "is_target": ln == target,
                }
            )
        return {
            "start_line": start_line,
            "end_line": end_line,
            "target_line": target,
            "lines": snippet_lines,
        }
    except Exception:
        return None


class ObzivClient:
    _instance: Optional["ObzivClient"] = None
    _lock = threading.Lock()

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        service_name: Optional[str] = None,
        environment: Optional[str] = None,
        batch_size: int = 20,
        flush_interval: float = 2.0,
    ):
        self.api_key = api_key or os.getenv("OBZIV_API_KEY")
        self.base_url = (
            base_url
            or os.getenv("OBZIV_INGEST_URL")
            or "https://ingest.obziv.com"
        ).rstrip("/")
        self.service_name = service_name or os.getenv("OBZIV_SERVICE_NAME", "default-service")
        self.environment = environment or os.getenv("OBZIV_ENVIRONMENT", "production")

        self.batch_size = batch_size
        self.flush_interval = flush_interval

        self._queue: queue.Queue = queue.Queue(maxsize=10000)
        self._buf_lock = threading.Lock()
        self._span_buffer: dict[str, list[dict[str, Any]]] = {}
        self._logs_buffer: list[dict[str, Any]] = []
        self._metrics_buffer: list[dict[str, Any]] = []
        self._last_ingest_error_at: float = 0.0
        self._running = True

        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

        atexit.register(self.flush)

    @classmethod
    def get_instance(cls) -> "ObzivClient":
        with cls._lock:
            if cls._instance is None:
                cls._instance = ObzivClient()
            return cls._instance

    @classmethod
    def set_instance(cls, client: "ObzivClient"):
        with cls._lock:
            cls._instance = client

    def record_span(self, trace_id: str, span: dict[str, Any]):
        if not self.api_key:
            return
        try:
            fp = span.get("file_path")
            ln = span.get("line_number")
            if fp and ln:
                attrs = span.get("attributes")
                if not isinstance(attrs, dict):
                    attrs = {}
                    span["attributes"] = attrs
                if "code.context" not in attrs:
                    ctx = _extract_local_code_context(fp, ln)
                    if ctx is not None:
                        attrs["code.context"] = ctx
                # Normalize absolute paths to repo-relative for clean display & GitHub matching
                try:
                    cwd = os.getcwd().replace("\\", "/").rstrip("/")
                    norm_fp = str(fp).replace("\\", "/")
                    if cwd and norm_fp.startswith(cwd + "/"):
                        span["file_path"] = norm_fp[len(cwd) + 1 :]
                except Exception:
                    pass
        except Exception:
            pass
        try:
            self._queue.put_nowait(("span", trace_id, span))
        except queue.Full:
            logger.warning("Obziv buffer queue is full. Dropping span.")

    def send_span(self, span: dict[str, Any]):
        trace_id = span.get("trace_id") or "default_trace"
        self.record_span(trace_id, span)

    def record_log(
        self,
        level: str,
        message: str,
        logger_name: Optional[str] = None,
        trace_id: Optional[str] = None,
        span_id: Optional[str] = None,
        file_path: Optional[str] = None,
        line_number: Optional[int] = None,
        function_name: Optional[str] = None,
        attributes: Optional[dict[str, Any]] = None,
    ):
        """Queue a structured log entry for batched delivery to Obziv (/api/v1/telemetry/logs)."""
        if not self.api_key:
            return
        if not trace_id or not span_id:
            try:
                from obziv.decorators import current_parent_span_id, current_trace_id

                trace_id = trace_id or current_trace_id.get()
                span_id = span_id or current_parent_span_id.get()
            except Exception:
                pass
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": (level or "INFO").upper(),
            "message": str(message),
            "logger": logger_name or "",
            "trace_id": trace_id or "",
            "span_id": span_id or "",
            "file_path": file_path or "",
            "line_number": int(line_number) if line_number else 0,
            "function_name": function_name or "",
            "attributes": attributes or {},
        }
        try:
            self._queue.put_nowait(("log", entry, None))
        except queue.Full:
            logger.warning("Obziv log buffer queue is full. Dropping log entry.")

    def record_metric(
        self,
        name: str,
        value: float,
        unit: str = "",
        metric_type: str = "gauge",
        attributes: Optional[dict[str, Any]] = None,
    ):
        """Queue a custom numeric metric point for batched delivery to Obziv (/api/v1/telemetry/metrics)."""
        if not self.api_key or not name:
            return
        point: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "name": name,
            "value": float(value),
            "unit": unit,
            "type": metric_type or "gauge",
            "attributes": attributes or {},
        }
        try:
            self._queue.put_nowait(("metric", point, None))
        except queue.Full:
            logger.warning("Obziv metric buffer queue is full. Dropping metric point.")

    def _report_ingest_error(self, status_code: int, body: str) -> None:
        now = time.time()
        if now - self._last_ingest_error_at < 60.0:
            return
        self._last_ingest_error_at = now
        detail = (body or "").strip()
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict) and parsed.get("message"):
                detail = str(parsed["message"])
        except Exception:
            pass
        msg = detail[:320] if detail else f"HTTP {status_code}"
        logger.error("[Obziv] Telemetry rejected (HTTP %s): %s", status_code, msg)

    def _post_json(self, path: str, payload: dict[str, Any]):
        if not self.api_key:
            return
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "X-API-Key": self.api_key,
            "Content-Type": "application/json",
            "User-Agent": "obziv-sdk-python/0.1.2",
        }
        tok = None
        try:
            from obziv.auto_instrument import _in_obziv_internal

            tok = _in_obziv_internal.set(True)
        except Exception:
            pass
        try:
            url = f"{self.base_url}{path}"
            if requests is not None:
                resp = requests.post(url, json=payload, headers=headers, timeout=5)
                if resp.status_code >= 400:
                    self._report_ingest_error(resp.status_code, resp.text)
            else:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload, default=str).encode("utf-8"),
                    headers=headers,
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        resp.read()
                except urllib.error.HTTPError as http_err:
                    err_body = http_err.read().decode("utf-8", errors="ignore")
                    self._report_ingest_error(http_err.code, err_body)
        except Exception as e:
            logger.debug(f"Telemetry request error ({path}): {e}")
        finally:
            if tok is not None:
                try:
                    from obziv.auto_instrument import _in_obziv_internal

                    _in_obziv_internal.reset(tok)
                except Exception:
                    pass

    def _send_logs(self, logs: list[dict[str, Any]]):
        if not self.api_key or not logs:
            return
        self._post_json(
            "/api/v1/telemetry/logs",
            {
                "service_name": self.service_name,
                "environment": self.environment,
                "logs": list(logs),
            },
        )

    def _send_metrics(self, metrics: list[dict[str, Any]]):
        if not self.api_key or not metrics:
            return
        self._post_json(
            "/api/v1/telemetry/metrics",
            {
                "service_name": self.service_name,
                "environment": self.environment,
                "metrics": list(metrics),
            },
        )

    def _absorb_item(self, item: tuple) -> None:
        kind = item[0]
        if kind == "span":
            self._span_buffer.setdefault(item[1], []).append(item[2])
        elif kind == "log":
            self._logs_buffer.append(item[1])
        elif kind == "metric":
            self._metrics_buffer.append(item[1])

    def _take_buffers(self, *, include_spans: bool = True) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
        with self._buf_lock:
            spans = {}
            if include_spans and self._span_buffer:
                spans = self._span_buffer
                self._span_buffer = {}
            logs = self._logs_buffer
            self._logs_buffer = []
            metrics = self._metrics_buffer
            self._metrics_buffer = []
        return spans, logs, metrics

    def _worker_loop(self):
        last_flush = time.time()

        while self._running:
            try:
                timeout = max(0.05, self.flush_interval - (time.time() - last_flush))
                item = self._queue.get(timeout=timeout)
                with self._buf_lock:
                    self._absorb_item(item)
                self._queue.task_done()
                # Drain any immediately queued items so bursts batch cleanly
                for _ in range(100):
                    try:
                        extra = self._queue.get_nowait()
                        with self._buf_lock:
                            self._absorb_item(extra)
                        self._queue.task_done()
                    except queue.Empty:
                        break
            except queue.Empty:
                pass

            with self._buf_lock:
                total_buffered = sum(len(s) for s in self._span_buffer.values())
                has_aux = bool(self._logs_buffer or self._metrics_buffer)
            time_since_flush = time.time() - last_flush
            should_flush_spans = (total_buffered >= self.batch_size) or (
                time_since_flush >= self.flush_interval and total_buffered > 0
            )

            if should_flush_spans or has_aux:
                spans_batch, logs_batch, metrics_batch = self._take_buffers(include_spans=should_flush_spans)
                if logs_batch:
                    self._send_logs(logs_batch)
                if metrics_batch:
                    self._send_metrics(metrics_batch)
                if spans_batch:
                    self._send_batches(spans_batch)
                    last_flush = time.time()

    def _send_batches(self, buffer: dict[str, list[dict[str, Any]]]):
        if not self.api_key or not buffer:
            return

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "X-API-Key": self.api_key,
            "Content-Type": "application/json",
            "User-Agent": "obziv-sdk-python/0.1.2",
        }

        for trace_id, spans in buffer.items():
            # Prefer explicit trace_name or root/HTTP span so child DB/HTTP spans don't rename the trace
            primary_span = next(
                (s for s in spans if s.get("kind") == "http" and not s.get("parent_span_id")),
                next(
                    (s for s in spans if not s.get("parent_span_id")),
                    next((s for s in spans if s.get("kind") == "http"), spans[0]),
                ),
            )
            trace_name = primary_span.get("trace_name") or primary_span.get("name") or "trace"
            payload = {
                "trace_id": trace_id,
                "name": trace_name,
                "service_name": self.service_name,
                "environment": self.environment,
                "spans": spans,
            }
            tok = None
            try:
                from obziv.auto_instrument import _in_obziv_internal

                tok = _in_obziv_internal.set(True)
            except Exception:
                pass
            try:
                endpoint = f"{self.base_url}/api/v1/telemetry/ingest"
                if requests is not None:
                    resp = requests.post(endpoint, json=payload, headers=headers, timeout=5)
                    if resp.status_code >= 400:
                        self._report_ingest_error(resp.status_code, resp.text)
                    elif resp.status_code not in [200, 201, 202]:
                        logger.debug(f"Failed to post telemetry batch: {resp.status_code} {resp.text}")
                else:
                    req = urllib.request.Request(
                        endpoint,
                        data=json.dumps(payload, default=str).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=5) as resp:
                            resp.read()
                    except urllib.error.HTTPError as http_err:
                        err_body = http_err.read().decode("utf-8", errors="ignore")
                        self._report_ingest_error(http_err.code, err_body)
            except Exception as e:
                logger.debug(f"Telemetry ingestion request error: {e}")
            finally:
                if tok is not None:
                    try:
                        from obziv.auto_instrument import _in_obziv_internal

                        _in_obziv_internal.reset(tok)
                    except Exception:
                        pass

    def flush(self):
        """Flush all remaining buffered spans, logs, and metrics synchronously."""
        while not self._queue.empty():
            try:
                item = self._queue.get_nowait()
                with self._buf_lock:
                    self._absorb_item(item)
                self._queue.task_done()
            except queue.Empty:
                break
        spans_batch, logs_batch, metrics_batch = self._take_buffers(include_spans=True)
        if spans_batch:
            self._send_batches(spans_batch)
        if logs_batch:
            self._send_logs(logs_batch)
        if metrics_batch:
            self._send_metrics(metrics_batch)
