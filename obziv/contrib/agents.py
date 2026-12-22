"""
AI Agent framework integrations for Obziv (OpenAI Agents SDK, CrewAI, PydanticAI).
Zero required runtime dependencies.
"""

from __future__ import annotations

import functools
import inspect
import time
import uuid
from typing import Any, Optional

from obziv.client import ObzivClient
from obziv.contrib.django import _utc_iso
from obziv.decorators import current_parent_span_id, current_trace_id


class ObzivOpenAIAgentsProcessor:
    """
    TracingProcessor compatible with OpenAI Agents SDK (`agents.tracing.add_trace_processor(...)`).
    Records agent runs, tool calls, handoffs, guardrails, and LLM generations.
    """

    def on_trace_start(self, trace: Any) -> None:
        return None

    def on_trace_end(self, trace: Any) -> None:
        return None

    def on_span_start(self, span: Any) -> None:
        return None

    def on_span_end(self, span: Any) -> None:
        client = ObzivClient.get_instance()
        if not client or not client.api_key:
            return

        span_data = getattr(span, "span_data", None)
        span_type = str(getattr(span_data, "type", "agent") or "agent").lower()
        kind = "llm" if span_type == "generation" else ("tool" if span_type in ("function", "tool") else "chain")
        name = (
            getattr(span_data, "name", None)
            or getattr(span_data, "model", None)
            or f"agent.{span_type}"
        )

        usage = getattr(span_data, "usage", None) or {}
        prompt_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0) if isinstance(usage, dict) else 0
        completion_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0) if isinstance(usage, dict) else 0
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens)) if isinstance(usage, dict) else 0

        err = getattr(span, "error", None)
        now = time.time()
        started_at = getattr(span, "started_at", None)
        ended_at = getattr(span, "ended_at", None)
        start_iso = str(started_at) if started_at else _utc_iso(now)
        end_iso = str(ended_at) if ended_at else _utc_iso(now)

        trace_id = current_trace_id.get() or str(getattr(span, "trace_id", "") or f"trc_{uuid.uuid4().hex[:16]}")
        client.send_span(
            {
                "trace_id": trace_id,
                "span_id": str(getattr(span, "span_id", "") or f"spn_ag_{uuid.uuid4().hex[:12]}"),
                "parent_span_id": getattr(span, "parent_id", None) or current_parent_span_id.get(),
                "name": str(name)[:200],
                "kind": kind,
                "start_time": start_iso,
                "end_time": end_iso,
                "duration_ms": 0.0,
                "status_code": "ERROR" if err else "OK",
                "error_message": str(err) if err else None,
                "provider": "openai-agents",
                "model": getattr(span_data, "model", None),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "attributes": {
                    "ai.framework": "openai-agents",
                    "agent.span_type": span_type,
                },
            }
        )

    def shutdown(self) -> None:
        client = ObzivClient.get_instance()
        if client:
            client.flush()

    def force_flush(self) -> None:
        client = ObzivClient.get_instance()
        if client:
            client.flush()


def obziv_crewai_step_callback(step_output: Any) -> None:
    """Pass to `Crew(..., step_callback=obziv_crewai_step_callback)` or `Agent(step_callback=...)`."""
    client = ObzivClient.get_instance()
    if not client or not client.api_key:
        return
    now = time.time()
    tool_name = getattr(step_output, "tool", None) or type(step_output).__name__
    trace_id = current_trace_id.get() or f"trc_{uuid.uuid4().hex[:16]}"
    client.send_span(
        {
            "trace_id": trace_id,
            "span_id": f"spn_crew_{uuid.uuid4().hex[:12]}",
            "parent_span_id": current_parent_span_id.get(),
            "name": f"crewai.step:{tool_name}"[:200],
            "kind": "tool",
            "start_time": _utc_iso(now),
            "end_time": _utc_iso(now),
            "duration_ms": 0.0,
            "status_code": "OK",
            "provider": "crewai",
            "attributes": {
                "ai.framework": "crewai",
                "crewai.tool": str(tool_name),
            },
        }
    )


def obziv_crewai_task_callback(task_output: Any) -> None:
    """Pass to `Crew(..., task_callback=obziv_crewai_task_callback)`."""
    client = ObzivClient.get_instance()
    if not client or not client.api_key:
        return
    now = time.time()
    task_name = getattr(task_output, "name", None) or getattr(task_output, "description", None) or "task"
    trace_id = current_trace_id.get() or f"trc_{uuid.uuid4().hex[:16]}"
    client.send_span(
        {
            "trace_id": trace_id,
            "span_id": f"spn_crew_{uuid.uuid4().hex[:12]}",
            "parent_span_id": current_parent_span_id.get(),
            "name": f"crewai.task:{str(task_name)[:80]}",
            "kind": "chain",
            "start_time": _utc_iso(now),
            "end_time": _utc_iso(now),
            "duration_ms": 0.0,
            "status_code": "OK",
            "provider": "crewai",
            "attributes": {
                "ai.framework": "crewai",
                "crewai.agent": str(getattr(task_output, "agent", "") or ""),
            },
        }
    )


def wrap_pydantic_ai(agent: Any) -> Any:
    """Wrap a PydanticAI `Agent` (`run` and `run_sync`) to emit traced LLM/agent spans."""
    if getattr(agent, "_obziv_wrapped", False):
        return agent

    def _emit_result(method_name: str, start_time: float, start_perf: float, result: Any, exc: Optional[BaseException]):
        client = ObzivClient.get_instance()
        if not client or not client.api_key:
            return
        duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
        usage_fn = getattr(result, "usage", None)
        usage = usage_fn() if callable(usage_fn) else None
        p_tok = int(getattr(usage, "request_tokens", None) or getattr(usage, "input_tokens", None) or 0) if usage else 0
        c_tok = int(getattr(usage, "response_tokens", None) or getattr(usage, "output_tokens", None) or 0) if usage else 0
        t_tok = int(getattr(usage, "total_tokens", None) or (p_tok + c_tok)) if usage else 0
        model_obj = getattr(agent, "model", None)
        model_name = str(getattr(model_obj, "model_name", None) or model_obj or "unknown")
        trace_id = current_trace_id.get() or f"trc_{uuid.uuid4().hex[:16]}"
        client.send_span(
            {
                "trace_id": trace_id,
                "span_id": f"spn_pai_{uuid.uuid4().hex[:12]}",
                "parent_span_id": current_parent_span_id.get(),
                "name": f"pydantic_ai.{getattr(agent, 'name', None) or method_name}",
                "kind": "llm",
                "start_time": _utc_iso(start_time),
                "end_time": _utc_iso(start_time + max(duration_ms, 0.0) / 1000.0),
                "duration_ms": duration_ms,
                "status_code": "ERROR" if exc else "OK",
                "error_message": f"{type(exc).__name__}: {exc}" if exc else None,
                "provider": "pydantic-ai",
                "model": model_name,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": t_tok,
                "attributes": {
                    "ai.framework": "pydantic-ai",
                    "ai.model": model_name,
                },
            }
        )

    for method_name in ("run", "run_sync"):
        orig = getattr(agent, method_name, None)
        if not callable(orig):
            continue
        if inspect.iscoroutinefunction(orig):
            @functools.wraps(orig)
            async def _async_wrapped(*args, __orig=orig, __m=method_name, **kwargs):
                st, sp = time.time(), time.perf_counter()
                res, err = None, None
                try:
                    res = await __orig(*args, **kwargs)
                    return res
                except Exception as exc:
                    err = exc
                    raise
                finally:
                    _emit_result(__m, st, sp, res, err)

            setattr(agent, method_name, _async_wrapped)
        else:
            @functools.wraps(orig)
            def _sync_wrapped(*args, __orig=orig, __m=method_name, **kwargs):
                st, sp = time.time(), time.perf_counter()
                res, err = None, None
                try:
                    res = __orig(*args, **kwargs)
                    return res
                except Exception as exc:
                    err = exc
                    raise
                finally:
                    _emit_result(__m, st, sp, res, err)

            setattr(agent, method_name, _sync_wrapped)

    setattr(agent, "_obziv_wrapped", True)
    return agent
