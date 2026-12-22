"""
LlamaIndex callback handler for Obziv observability.

Usage:
    from llama_index.core import Settings
    from llama_index.core.callbacks import CallbackManager
    from obziv import ObzivLlamaIndexHandler

    Settings.callback_manager = CallbackManager([ObzivLlamaIndexHandler()])
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Optional

from obziv.client import ObzivClient
from obziv.contrib.django import _utc_iso
from obziv.decorators import current_parent_span_id, current_trace_id

_EVENT_KIND_MAP = {
    "llm": "llm",
    "embedding": "embedding",
    "retrieve": "vector_search",
    "reranking": "rag",
    "synthesize": "rag",
    "query": "chain",
    "agent_step": "tool",
    "function_call": "tool",
}


class ObzivLlamaIndexHandler:
    """
    Lightweight LlamaIndex CallbackHandler compatible with `llama_index.core.callbacks.CallbackManager`.
    Captures LLM, embedding, vector retrieval, reranking, and query pipeline spans.
    """

    event_starts_to_ignore: list[Any] = []
    event_ends_to_ignore: list[Any] = []

    def __init__(self, event_starts_to_ignore=None, event_ends_to_ignore=None):
        self.event_starts_to_ignore = list(event_starts_to_ignore or [])
        self.event_ends_to_ignore = list(event_ends_to_ignore or [])
        self._active: dict[str, dict[str, Any]] = {}

    def start_trace(self, trace_id: Optional[str] = None) -> None:
        return None

    def end_trace(self, trace_id: Optional[str] = None, trace_map: Optional[dict[str, list[str]]] = None) -> None:
        return None

    def on_event_start(
        self,
        event_type: Any,
        payload: Optional[dict[str, Any]] = None,
        event_id: str = "",
        parent_id: str = "",
        **kwargs: Any,
    ) -> str:
        eid = event_id or uuid.uuid4().hex
        et = str(getattr(event_type, "value", event_type) or "chain").lower()
        self._active[eid] = {
            "event_type": et,
            "start_time": time.time(),
            "start_perf": time.perf_counter(),
            "payload": dict(payload or {}),
            "trace_id": current_trace_id.get() or f"trc_{uuid.uuid4().hex[:16]}",
            "parent_span_id": current_parent_span_id.get(),
        }
        return eid

    def on_event_end(
        self,
        event_type: Any,
        payload: Optional[dict[str, Any]] = None,
        event_id: str = "",
        **kwargs: Any,
    ) -> None:
        rec = self._active.pop(event_id, None)
        if not rec:
            return
        client = ObzivClient.get_instance()
        if not client or not client.api_key:
            return

        duration_ms = round((time.perf_counter() - rec["start_perf"]) * 1000.0, 2)
        end_payload = payload or {}
        start_payload = rec["payload"]
        et = rec["event_type"]
        kind = _EVENT_KIND_MAP.get(et, "chain")

        model = None
        serialized = start_payload.get("serialized") or {}
        if isinstance(serialized, dict):
            model = serialized.get("model") or serialized.get("model_name")

        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        resp = end_payload.get("response")
        raw = getattr(resp, "raw", None)
        if isinstance(raw, dict) and isinstance(raw.get("usage"), dict):
            u = raw["usage"]
            prompt_tokens = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
            completion_tokens = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
            total_tokens = int(u.get("total_tokens") or (prompt_tokens + completion_tokens))

        nodes = end_payload.get("nodes") or []
        retrieved_count = len(nodes) if isinstance(nodes, (list, tuple)) else None
        exc = end_payload.get("exception")

        span: dict[str, Any] = {
            "trace_id": rec["trace_id"],
            "span_id": f"spn_li_{uuid.uuid4().hex[:12]}",
            "parent_span_id": rec["parent_span_id"],
            "name": f"llamaindex.{et}",
            "kind": kind,
            "start_time": _utc_iso(rec["start_time"]),
            "end_time": _utc_iso(rec["start_time"] + max(duration_ms, 0.0) / 1000.0),
            "duration_ms": duration_ms,
            "status_code": "ERROR" if exc else "OK",
            "error_message": str(exc) if exc else None,
            "provider": "llamaindex",
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "attributes": {
                "ai.framework": "llamaindex",
                "llamaindex.event_type": et,
            },
        }
        if retrieved_count is not None and kind in ("vector_search", "rag"):
            span["retrieved_docs_count"] = retrieved_count
        client.send_span(span)
