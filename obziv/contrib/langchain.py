import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from obziv.client import ObzivClient

try:
    from langchain_core.callbacks.base import BaseCallbackHandler
except ImportError:
    # Graceful fallback if langchain_core is not present
    class BaseCallbackHandler:  # type: ignore
        pass


class ObzivCallbackHandler(BaseCallbackHandler):
    """
    LangChain & LangGraph callback handler that streams telemetry spans
    for LLM inferences, tool invocations, chain executions, and retriever lookups.
    """

    def __init__(self, trace_id: Optional[str] = None):
        super().__init__()
        self.trace_id = trace_id or f"trc_lc_{uuid.uuid4().hex[:12]}"
        self._active_spans: Dict[str, Dict[str, Any]] = {}
        self.client = ObzivClient.get_instance()

    def _start_span(
        self,
        run_id: str,
        parent_run_id: Optional[str],
        name: str,
        kind: str,
        extra_attrs: Optional[Dict[str, Any]] = None,
    ):
        span_id = f"spn_{run_id.replace('-', '')[:16]}"
        parent_span_id = (
            f"spn_{parent_run_id.replace('-', '')[:16]}" if parent_run_id else None
        )
        self._active_spans[run_id] = {
            "span_id": span_id,
            "parent_span_id": parent_span_id,
            "name": name,
            "kind": kind,
            "start_time": datetime.now(timezone.utc),
            "start_perf": time.perf_counter(),
            "attributes": extra_attrs or {},
        }

    def _end_span(
        self,
        run_id: str,
        status: str = "OK",
        error_msg: Optional[str] = None,
        llm_metrics: Optional[Dict[str, Any]] = None,
    ):
        span_info = self._active_spans.pop(run_id, None)
        if not span_info:
            return

        end_dt = datetime.now(timezone.utc)
        dur_ms = (time.perf_counter() - span_info["start_perf"]) * 1000.0

        payload = {
            "trace_id": self.trace_id,
            "span_id": span_info["span_id"],
            "parent_span_id": span_info["parent_span_id"],
            "name": span_info["name"],
            "kind": span_info["kind"],
            "start_time": span_info["start_time"].isoformat(),
            "end_time": end_dt.isoformat(),
            "duration_ms": dur_ms,
            "status_code": status,
            "error_message": error_msg,
            "attributes": span_info.get("attributes", {}),
        }

        if llm_metrics:
            payload.update(llm_metrics)

        if self.client:
            self.client.send_span(payload)

    # --- LLM Callbacks ---
    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: Any,
        parent_run_id: Optional[Any] = None,
        **kwargs: Any,
    ):
        model = kwargs.get("invocation_params", {}).get("model_name") or kwargs.get(
            "invocation_params", {}
        ).get("model", "llm")
        self._start_span(
            str(run_id),
            str(parent_run_id) if parent_run_id else None,
            f"llm / {model}",
            "llm",
            {"model": model, "prompts_count": len(prompts)},
        )

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any):
        llm_metrics = {}
        if hasattr(response, "llm_output") and response.llm_output:
            token_usage = response.llm_output.get("token_usage", {})
            prompt_t = token_usage.get(
                "prompt_tokens", token_usage.get("input_tokens", 0)
            )
            completion_t = token_usage.get(
                "completion_tokens", token_usage.get("output_tokens", 0)
            )
            llm_metrics["prompt_tokens"] = prompt_t
            llm_metrics["completion_tokens"] = completion_t
            llm_metrics["total_tokens"] = prompt_t + completion_t

        self._end_span(str(run_id), status="OK", llm_metrics=llm_metrics)

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any):
        self._end_span(str(run_id), status="ERROR", error_msg=str(error))

    # --- Chain / Agent Callbacks ---
    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: Any,
        parent_run_id: Optional[Any] = None,
        **kwargs: Any,
    ):
        name = serialized.get("name", "chain")
        self._start_span(
            str(run_id),
            str(parent_run_id) if parent_run_id else None,
            f"chain / {name}",
            "chain",
        )

    def on_chain_end(self, outputs: Dict[str, Any], *, run_id: Any, **kwargs: Any):
        self._end_span(str(run_id), status="OK")

    def on_chain_error(self, error: BaseException, *, run_id: Any, **kwargs: Any):
        self._end_span(str(run_id), status="ERROR", error_msg=str(error))

    # --- Tool Callbacks ---
    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: Any,
        parent_run_id: Optional[Any] = None,
        **kwargs: Any,
    ):
        tool_name = serialized.get("name", "tool")
        self._start_span(
            str(run_id),
            str(parent_run_id) if parent_run_id else None,
            f"tool / {tool_name}",
            "tool",
            {"input": input_str[:250]},
        )

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any):
        self._end_span(str(run_id), status="OK")

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any):
        self._end_span(str(run_id), status="ERROR", error_msg=str(error))

    # --- Retriever / RAG Callbacks ---
    def on_retriever_start(
        self,
        serialized: Dict[str, Any],
        query: str,
        *,
        run_id: Any,
        parent_run_id: Optional[Any] = None,
        **kwargs: Any,
    ):
        retriever_name = serialized.get("name", "retriever")
        self._start_span(
            str(run_id),
            str(parent_run_id) if parent_run_id else None,
            f"vector_search / {retriever_name}",
            "vector_search",
            {"query": query[:250]},
        )

    def on_retriever_end(self, documents: List[Any], *, run_id: Any, **kwargs: Any):
        self._end_span(
            str(run_id),
            status="OK",
            llm_metrics={
                "retrieved_docs_count": len(documents) if documents else 0,
            },
        )

    def on_retriever_error(self, error: BaseException, *, run_id: Any, **kwargs: Any):
        self._end_span(str(run_id), status="ERROR", error_msg=str(error))
