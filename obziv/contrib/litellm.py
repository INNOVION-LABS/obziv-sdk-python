"""
LiteLLM integration for Obziv observability.

Usage:
    import obziv
    obziv.instrument_litellm()
"""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Optional

from obziv.client import ObzivClient
from obziv.contrib.django import _utc_iso
from obziv.decorators import current_parent_span_id, current_trace_id

logger = logging.getLogger("obziv.litellm")


def _extract_usage(response_obj: Any) -> tuple[int, int, int]:
    usage = None
    if isinstance(response_obj, dict):
        usage = response_obj.get("usage")
    elif hasattr(response_obj, "usage"):
        usage = getattr(response_obj, "usage", None)
    if usage is None:
        return 0, 0, 0
    if isinstance(usage, dict):
        p = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
        c = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
        t = int(usage.get("total_tokens") or (p + c))
        return p, c, t
    p = int(getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", None) or 0)
    c = int(getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", None) or 0)
    t = int(getattr(usage, "total_tokens", None) or (p + c))
    return p, c, t


def _to_epoch(value: Any, fallback: float) -> float:
    if value is None:
        return fallback
    if isinstance(value, (int, float)):
        return float(value)
    if hasattr(value, "timestamp"):
        try:
            return float(value.timestamp())
        except Exception:
            return fallback
    return fallback


class ObzivLiteLLMLogger:
    """
    Compatible with LiteLLM's CustomLogger callback interface (`litellm.callbacks.append(...)`).
    Records sync and async completion/embedding spans with model, provider, tokens, and errors.
    """

    def _emit(
        self,
        kwargs: dict[str, Any],
        response_obj: Any,
        start_time: Any,
        end_time: Any,
        *,
        is_error: bool = False,
    ) -> None:
        client = ObzivClient.get_instance()
        if not client or not client.api_key:
            return

        now = time.time()
        st = _to_epoch(start_time, now)
        et = _to_epoch(end_time, now)
        duration_ms = round(max(0.0, (et - st) * 1000.0), 2)

        model = str(kwargs.get("model") or getattr(response_obj, "model", None) or "unknown")
        litellm_params = kwargs.get("litellm_params") or {}
        provider = str(
            litellm_params.get("custom_llm_provider")
            or (model.split("/", 1)[0] if "/" in model else "litellm")
        )
        call_type = str(kwargs.get("call_type") or "completion").lower()
        kind = "embedding" if "embed" in call_type else "llm"
        prompt_tokens, completion_tokens, total_tokens = _extract_usage(response_obj)

        exc = kwargs.get("exception")
        error_msg = str(exc) if exc else ("LiteLLM request failed" if is_error else None)

        trace_id = current_trace_id.get() or f"trc_{uuid.uuid4().hex[:16]}"
        span: dict[str, Any] = {
            "trace_id": trace_id,
            "span_id": f"spn_llm_{uuid.uuid4().hex[:12]}",
            "parent_span_id": current_parent_span_id.get(),
            "name": f"litellm.{call_type}",
            "kind": kind,
            "start_time": _utc_iso(st),
            "end_time": _utc_iso(et),
            "duration_ms": duration_ms,
            "status_code": "ERROR" if is_error else "OK",
            "error_message": error_msg,
            "provider": provider,
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "attributes": {
                "ai.framework": "litellm",
                "ai.provider": provider,
                "ai.model": model,
                "ai.call_type": call_type,
            },
        }
        client.send_span(span)

    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._emit(kwargs or {}, response_obj, start_time, end_time, is_error=False)

    def log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._emit(kwargs or {}, response_obj, start_time, end_time, is_error=True)

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self._emit(kwargs or {}, response_obj, start_time, end_time, is_error=False)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self._emit(kwargs or {}, response_obj, start_time, end_time, is_error=True)


def instrument_litellm() -> Optional[ObzivLiteLLMLogger]:
    """Register ObzivLiteLLMLogger on `litellm.callbacks` (idempotent)."""
    try:
        import litellm
    except ImportError:
        logger.debug("litellm is not installed; skipping Obziv LiteLLM instrumentation.")
        return None

    callbacks = getattr(litellm, "callbacks", None)
    if callbacks is None:
        litellm.callbacks = []
        callbacks = litellm.callbacks

    for existing in callbacks:
        if isinstance(existing, ObzivLiteLLMLogger):
            return existing

    cb = ObzivLiteLLMLogger()
    callbacks.append(cb)
    return cb
