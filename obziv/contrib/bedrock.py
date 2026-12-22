"""
AWS Bedrock (`boto3` bedrock-runtime) instrumentation for Obziv.

Usage:
    import boto3, obziv
    bedrock = obziv.wrap_bedrock(boto3.client("bedrock-runtime", region_name="us-east-1"))
"""

from __future__ import annotations

import functools
import json
import time
import uuid
from typing import Any

from obziv.client import ObzivClient
from obziv.contrib.django import _utc_iso
from obziv.decorators import current_parent_span_id, current_trace_id


def _infer_provider(model_id: str) -> str:
    low = (model_id or "").lower()
    for prefix in ("anthropic", "amazon", "meta", "mistral", "cohere", "ai21", "deepseek"):
        if prefix in low:
            return f"bedrock/{prefix}"
    return "aws-bedrock"


def _extract_bedrock_tokens(resp: Any) -> tuple[int, int, int]:
    if not isinstance(resp, dict):
        return 0, 0, 0
    usage = resp.get("usage")
    if isinstance(usage, dict):
        p = int(usage.get("inputTokens") or usage.get("prompt_tokens") or 0)
        c = int(usage.get("outputTokens") or usage.get("completion_tokens") or 0)
        t = int(usage.get("totalTokens") or (p + c))
        return p, c, t
    # invoke_model returns HTTP headers with x-amzn-bedrock-input-token-count
    meta_headers = (resp.get("ResponseMetadata") or {}).get("HTTPHeaders") or {}
    if isinstance(meta_headers, dict):
        p = int(meta_headers.get("x-amzn-bedrock-input-token-count") or 0)
        c = int(meta_headers.get("x-amzn-bedrock-output-token-count") or 0)
        if p or c:
            return p, c, p + c
    return 0, 0, 0


def wrap_bedrock(client: Any) -> Any:
    """Wrap a boto3 `bedrock-runtime` client (`converse`, `invoke_model`, `converse_stream`)."""
    if getattr(client, "_obziv_wrapped", False):
        return client

    for method_name in ("converse", "invoke_model", "converse_stream"):
        original = getattr(client, method_name, None)
        if not callable(original):
            continue

        @functools.wraps(original)
        def _wrapped(*args, __orig=original, __method=method_name, **kwargs):
            obz = ObzivClient.get_instance()
            start_time = time.time()
            start_perf = time.perf_counter()
            model_id = str(kwargs.get("modelId") or "unknown")
            provider = _infer_provider(model_id)
            kind = "embedding" if "embed" in model_id.lower() else "llm"
            status = "OK"
            err_msg = None
            prompt_tokens = completion_tokens = total_tokens = 0
            try:
                resp = __orig(*args, **kwargs)
                prompt_tokens, completion_tokens, total_tokens = _extract_bedrock_tokens(resp)
                return resp
            except Exception as exc:
                status = "ERROR"
                err_msg = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                if obz and obz.api_key:
                    duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
                    trace_id = current_trace_id.get() or f"trc_{uuid.uuid4().hex[:16]}"
                    obz.send_span(
                        {
                            "trace_id": trace_id,
                            "span_id": f"spn_br_{uuid.uuid4().hex[:12]}",
                            "parent_span_id": current_parent_span_id.get(),
                            "name": f"bedrock.{__method}",
                            "kind": kind,
                            "start_time": _utc_iso(start_time),
                            "end_time": _utc_iso(start_time + max(duration_ms, 0.0) / 1000.0),
                            "duration_ms": duration_ms,
                            "status_code": status,
                            "error_message": err_msg,
                            "provider": provider,
                            "model": model_id,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": total_tokens,
                            "attributes": {
                                "ai.framework": "aws-bedrock",
                                "ai.provider": provider,
                                "ai.model": model_id,
                                "bedrock.operation": __method,
                            },
                        }
                    )

        setattr(client, method_name, _wrapped)

    setattr(client, "_obziv_wrapped", True)
    return client
