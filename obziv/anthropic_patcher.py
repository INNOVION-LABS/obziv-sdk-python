import time
import inspect
import functools
from typing import Any, Optional
from datetime import datetime, timezone
from decimal import Decimal
from .client import ObzivClient
from .decorators import current_trace_id, current_parent_span_id
from .auto_instrument import find_caller_frame

# Anthropic token cost estimations (per 1K tokens)
ANTHROPIC_PRICING = {
    "claude-3-5-sonnet": {"input": Decimal("0.003"), "output": Decimal("0.015")},
    "claude-3-opus": {"input": Decimal("0.015"), "output": Decimal("0.075")},
    "claude-3-haiku": {"input": Decimal("0.00025"), "output": Decimal("0.00125")},
}


def _calc_anthropic_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    normalized = model.lower()
    pricing = None
    for key, val in ANTHROPIC_PRICING.items():
        if key in normalized:
            pricing = val
            break

    if not pricing:
        pricing = {"input": Decimal("0.003"), "output": Decimal("0.015")}

    cost = (Decimal(input_tokens) / 1000 * pricing["input"]) + (
        Decimal(output_tokens) / 1000 * pricing["output"]
    )
    return float(cost)


def wrap_anthropic(client: Any) -> Any:
    """
    Wraps an Anthropic client instance to automatically record messages creations,
    input/output tokens, latencies, and execution costs.
    """
    if hasattr(client, "messages") and hasattr(client.messages, "create"):
        original_create = client.messages.create

        @functools.wraps(original_create)
        def wrapped_create(*args, **kwargs):
            model = kwargs.get("model", "claude-3-5-sonnet")
            file_path, line_no, func_name = find_caller_frame()

            start_dt = datetime.now(timezone.utc)
            t0 = time.perf_counter()

            trace_id = current_trace_id.get() or f"trc_{int(time.time()*1000)}"
            parent_id = current_parent_span_id.get()
            span_id = f"spn_{int(time.time()*1000)}_{id(kwargs)%10000}"

            error_msg = None
            response = None
            status = "OK"

            try:
                response = original_create(*args, **kwargs)
                return response
            except Exception as exc:
                error_msg = str(exc)
                status = "ERROR"
                raise
            finally:
                duration_ms = (time.perf_counter() - t0) * 1000.0
                end_dt = datetime.now(timezone.utc)

                prompt_tokens = 0
                completion_tokens = 0
                if response and hasattr(response, "usage") and response.usage:
                    prompt_tokens = getattr(response.usage, "input_tokens", 0)
                    completion_tokens = getattr(response.usage, "output_tokens", 0)

                total_tokens = prompt_tokens + completion_tokens
                cost = _calc_anthropic_cost(model, prompt_tokens, completion_tokens)

                span_payload = {
                    "trace_id": trace_id,
                    "span_id": span_id,
                    "parent_span_id": parent_id,
                    "name": f"anthropic.messages.create ({model})",
                    "kind": "llm",
                    "provider": "anthropic",
                    "model": model,
                    "start_time": start_dt.isoformat(),
                    "end_time": end_dt.isoformat(),
                    "duration_ms": duration_ms,
                    "status_code": status,
                    "error_message": error_msg,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "cost_usd": cost,
                    "file_path": file_path,
                    "line_number": line_no,
                    "function_name": func_name,
                    "attributes": {
                        "temperature": kwargs.get("temperature"),
                        "max_tokens": kwargs.get("max_tokens"),
                    },
                }

                obziv_client = ObzivClient.get_instance()
                if obziv_client:
                    obziv_client.record_span(trace_id, span_payload)

        client.messages.create = wrapped_create

    return client
