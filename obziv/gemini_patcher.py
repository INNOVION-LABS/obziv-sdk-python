import functools
import inspect
import time
import uuid
from datetime import datetime, timezone
from typing import Any
from .client import ObzivClient
from .decorators import current_trace_id, current_parent_span_id
from .auto_instrument import find_caller_frame


def _extract_gemini_usage(response: Any) -> tuple[int, int, int]:
    usage = getattr(response, "usage_metadata", None)
    if not usage:
        return 0, 0, 0
    prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_tokens = int(getattr(usage, "total_token_count", 0) or (prompt_tokens + completion_tokens))
    return prompt_tokens, completion_tokens, total_tokens


def _emit_gemini_span(
    name: str,
    kind: str,
    model: str,
    start_dt: datetime,
    start_perf: float,
    response: Any = None,
    error: Exception | None = None,
    file_path: str | None = None,
    line_no: int | None = None,
    function_name: str | None = None,
):
    end_dt = datetime.now(timezone.utc)
    duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
    trace_id = current_trace_id.get() or f"tr_{uuid.uuid4().hex[:16]}"
    parent_id = current_parent_span_id.get()
    span_id = f"sp_{uuid.uuid4().hex[:12]}"

    prompt_tok, comp_tok, total_tok = _extract_gemini_usage(response) if response is not None else (0, 0, 0)
    span = {
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_span_id": parent_id,
        "name": name,
        "kind": kind,
        "start_time": start_dt.isoformat(),
        "end_time": end_dt.isoformat(),
        "duration_ms": duration_ms,
        "status_code": "ERROR" if error else "OK",
        "error_message": str(error) if error else None,
        "provider": "google",
        "model": model,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "total_tokens": total_tok,
        "file_path": file_path,
        "line_number": line_no,
        "function_name": function_name,
        "attributes": {"gen_ai.system": "google", "gen_ai.request.model": model},
    }
    ObzivClient.get_instance().record_span(trace_id, span)


def wrap_gemini(client: Any) -> Any:
    """
    Wraps a Google GenAI client (`google.genai.Client`) or legacy `GenerativeModel`
    to automatically record LLM generation and embedding spans with token usage.
    """
    # 1. Modern `google-genai` sync client (`client.models.generate_content` / `embed_content`)
    if hasattr(client, "models"):
        models_obj = client.models
        if hasattr(models_obj, "generate_content"):
            orig_gen = models_obj.generate_content

            @functools.wraps(orig_gen)
            def wrapped_generate(*args, **kwargs):
                model = kwargs.get("model") or (args[0] if args else "gemini")
                file_path, line_no, func_name = find_caller_frame()
                start_dt = datetime.now(timezone.utc)
                start_perf = time.perf_counter()
                try:
                    resp = orig_gen(*args, **kwargs)
                    _emit_gemini_span(
                        "google.genai.generate_content",
                        "llm",
                        str(model),
                        start_dt,
                        start_perf,
                        response=resp,
                        file_path=file_path,
                        line_no=line_no,
                        function_name=func_name,
                    )
                    return resp
                except Exception as exc:
                    _emit_gemini_span(
                        "google.genai.generate_content",
                        "llm",
                        str(model),
                        start_dt,
                        start_perf,
                        error=exc,
                        file_path=file_path,
                        line_no=line_no,
                        function_name=func_name,
                    )
                    raise

            models_obj.generate_content = wrapped_generate

        if hasattr(models_obj, "embed_content"):
            orig_embed = models_obj.embed_content

            @functools.wraps(orig_embed)
            def wrapped_embed(*args, **kwargs):
                model = kwargs.get("model") or (args[0] if args else "text-embedding-004")
                file_path, line_no, func_name = find_caller_frame()
                start_dt = datetime.now(timezone.utc)
                start_perf = time.perf_counter()
                try:
                    resp = orig_embed(*args, **kwargs)
                    _emit_gemini_span(
                        "google.genai.embed_content",
                        "embedding",
                        str(model),
                        start_dt,
                        start_perf,
                        response=resp,
                        file_path=file_path,
                        line_no=line_no,
                        function_name=func_name,
                    )
                    return resp
                except Exception as exc:
                    _emit_gemini_span("google.genai.embed_content", "embedding", str(model), start_dt, start_perf, error=exc)
                    raise

            models_obj.embed_content = wrapped_embed

    # 2. Modern `google-genai` async client (`client.aio.models.generate_content`)
    if hasattr(client, "aio") and hasattr(client.aio, "models") and hasattr(client.aio.models, "generate_content"):
        aio_models = client.aio.models
        orig_agen = aio_models.generate_content

        @functools.wraps(orig_agen)
        async def wrapped_agenerate(*args, **kwargs):
            model = kwargs.get("model") or (args[0] if args else "gemini")
            start_dt = datetime.now(timezone.utc)
            start_perf = time.perf_counter()
            try:
                resp = await orig_agen(*args, **kwargs)
                _emit_gemini_span("google.genai.generate_content", "llm", str(model), start_dt, start_perf, response=resp)
                return resp
            except Exception as exc:
                _emit_gemini_span("google.genai.generate_content", "llm", str(model), start_dt, start_perf, error=exc)
                raise

        aio_models.generate_content = wrapped_agenerate

    # 3. Legacy `google.generativeai.GenerativeModel`
    if hasattr(client, "generate_content") and not hasattr(client, "models"):
        orig_legacy = client.generate_content
        model_name = getattr(client, "model_name", "gemini")

        @functools.wraps(orig_legacy)
        def wrapped_legacy(*args, **kwargs):
            start_dt = datetime.now(timezone.utc)
            start_perf = time.perf_counter()
            try:
                resp = orig_legacy(*args, **kwargs)
                _emit_gemini_span("google.gemini.generate_content", "llm", str(model_name), start_dt, start_perf, response=resp)
                return resp
            except Exception as exc:
                _emit_gemini_span("google.gemini.generate_content", "llm", str(model_name), start_dt, start_perf, error=exc)
                raise

        client.generate_content = wrapped_legacy

    return client
