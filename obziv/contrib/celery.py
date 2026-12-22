import time
import uuid
import inspect
import logging
from typing import Optional
from obziv.client import ObzivClient
from obziv.decorators import current_trace_id, current_parent_span_id
from obziv.contrib.django import _get_process_resource_metrics, _utc_iso

logger = logging.getLogger("obziv.celery")

_task_start_times = {}
_task_spans = {}
_task_tokens = {}
_celery_initialized = False


def init_celery(
    app=None,
    service_name: Optional[str] = None,
    environment: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
):
    """
    Instrument Celery background task worker with Obziv distributed tracing.
    Captures task start, completion, failure, duration, and propagates trace
    context into nested LLM, DB, external HTTP, and vector database spans.
    """
    global _celery_initialized
    try:
        from celery import signals
    except ImportError:
        logger.warning("Celery is not installed. Skipping Obziv Celery instrumentation.")
        return

    # Automatically reuse Django's settings.OBZIV when available so Django+Celery
    # apps only need `obziv.init_celery(app)` without duplicating credentials.
    django_cfg = {}
    try:
        from django.conf import settings as django_settings

        if getattr(django_settings, "configured", False):
            django_cfg = getattr(django_settings, "OBZIV", {}) or {}
        else:
            django_cfg = getattr(django_settings, "OBZIV", {}) or {}
    except Exception:
        django_cfg = {}

    client = ObzivClient.get_instance()
    resolved_api_key = api_key or django_cfg.get("API_KEY")
    resolved_base_url = base_url or django_cfg.get("INGEST_URL")
    resolved_service = service_name or django_cfg.get("SERVICE_NAME")
    resolved_env = environment or django_cfg.get("ENVIRONMENT")

    if resolved_api_key:
        client.api_key = resolved_api_key
    if resolved_base_url:
        client.base_url = str(resolved_base_url).rstrip("/")
    if resolved_service:
        client.service_name = resolved_service
    if resolved_env:
        client.environment = resolved_env

    try:
        from obziv.auto_instrument import auto_instrument

        auto_instrument()
    except Exception:
        pass

    if _celery_initialized:
        return
    _celery_initialized = True

    @signals.task_prerun.connect(weak=False)
    def obziv_task_prerun(sender=None, task_id=None, task=None, args=None, kwargs=None, **kw):
        headers = getattr(task.request, "headers", {}) or {}
        trace_id = (
            headers.get("X-Trace-ID")
            or headers.get("x-trace-id")
            or (kwargs.get("obziv_trace_id") if isinstance(kwargs, dict) else None)
            or f"tr_cel_{uuid.uuid4().hex[:16]}"
        )
        root_span_id = f"spn_cel_{uuid.uuid4().hex[:12]}"

        t_tok = current_trace_id.set(trace_id)
        s_tok = current_parent_span_id.set(root_span_id)

        _task_start_times[task_id] = time.perf_counter()
        _task_spans[task_id] = (trace_id, root_span_id)
        _task_tokens[task_id] = (t_tok, s_tok)

    @signals.task_postrun.connect(weak=False)
    def obziv_task_postrun(sender=None, task_id=None, task=None, retval=None, state=None, **kw):
        start_time = _task_start_times.pop(task_id, None)
        span_info = _task_spans.pop(task_id, None)
        tokens = _task_tokens.pop(task_id, None)

        if tokens:
            try:
                current_trace_id.reset(tokens[0])
                current_parent_span_id.reset(tokens[1])
            except Exception:
                pass

        if not start_time or not span_info:
            return

        dur_ms = round((time.perf_counter() - start_time) * 1000, 2)
        trace_id, root_span_id = span_info
        task_name = getattr(task, "name", str(sender))

        file_path = None
        line_number = None
        if hasattr(task, "run"):
            try:
                file_path = inspect.getsourcefile(task.run)
                _, line_number = inspect.getsourcelines(task.run)
            except Exception:
                pass

        span = {
            "trace_id": trace_id,
            "span_id": root_span_id,
            "name": f"celery.{task_name}",
            "kind": "task",
            "start_time": _utc_iso(time.time() - (dur_ms / 1000.0)),
            "end_time": _utc_iso(),
            "duration_ms": dur_ms,
            "status_code": "OK" if state in ("SUCCESS", None) else "ERROR",
            "file_path": file_path,
            "line_number": line_number,
            "function_name": task_name,
            "attributes": {
                "celery.task_id": task_id,
                "celery.task_name": task_name,
                "celery.state": state,
                "process.component": "worker",
                **_get_process_resource_metrics(),
            },
        }

        active_client = ObzivClient.get_instance()
        if active_client:
            active_client.send_span(span)

    @signals.task_failure.connect(weak=False)
    def obziv_task_failure(sender=None, task_id=None, exception=None, **kw):
        start_time = _task_start_times.pop(task_id, None)
        span_info = _task_spans.pop(task_id, None)
        tokens = _task_tokens.pop(task_id, None)

        if tokens:
            try:
                current_trace_id.reset(tokens[0])
                current_parent_span_id.reset(tokens[1])
            except Exception:
                pass

        if not start_time or not span_info:
            return

        dur_ms = round((time.perf_counter() - start_time) * 1000, 2)
        trace_id, root_span_id = span_info
        task_name = getattr(sender, "name", str(sender))

        span = {
            "trace_id": trace_id,
            "span_id": root_span_id,
            "name": f"celery.{task_name}",
            "kind": "task",
            "start_time": _utc_iso(time.time() - (dur_ms / 1000.0)),
            "end_time": _utc_iso(),
            "duration_ms": dur_ms,
            "status_code": "ERROR",
            "error_message": str(exception) if exception else "Task failed",
            "function_name": task_name,
            "attributes": {
                "celery.task_id": task_id,
                "celery.task_name": task_name,
                "error.type": type(exception).__name__ if exception else "Exception",
                "process.component": "worker",
                **_get_process_resource_metrics(),
            },
        }

        active_client = ObzivClient.get_instance()
        if active_client:
            active_client.send_span(span)
