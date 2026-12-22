import time
import uuid
import inspect
import asyncio
import functools
import os
from datetime import datetime, timezone
from contextvars import ContextVar
from typing import Optional, Callable, Any
from .client import ObzivClient

current_trace_id: ContextVar[Optional[str]] = ContextVar("current_trace_id", default=None)
current_parent_span_id: ContextVar[Optional[str]] = ContextVar("current_parent_span_id", default=None)


class _ObserveContextDecorator:
    """Supports both `@obziv.observe(...)` decoration and `with obziv.observe(...):` / `async with obziv.observe(...):`."""

    def __init__(
        self,
        parent: "ObserveDecorator",
        name: Optional[str] = None,
        kind: str = "internal",
        default_model: Optional[str] = None,
        default_provider: Optional[str] = None,
        vector_db: Optional[str] = None,
        default_attributes: Optional[dict[str, Any]] = None,
        file_path: Optional[str] = None,
        line_number: Optional[int] = None,
        function_name: Optional[str] = None,
    ):
        self._parent = parent
        self._name = name
        self._kind = kind
        self._default_model = default_model
        self._default_provider = default_provider
        self._vector_db = vector_db
        self._default_attributes = dict(default_attributes or {})
        self._override_file_path = file_path
        self._override_line_number = line_number
        self._override_function_name = function_name
        self._active_stack: list[tuple] = []

    def __call__(self, func: Callable):
        fn_name = self._name or func.__name__

        code_file = self._override_file_path
        code_line = self._override_line_number
        if not code_file:
            try:
                raw_file = inspect.getsourcefile(func) or inspect.getfile(func)
                cwd = os.getcwd().replace("\\", "/").rstrip("/")
                norm = str(raw_file).replace("\\", "/")
                code_file = norm[len(cwd) + 1 :] if cwd and norm.startswith(cwd + "/") else norm
                _, code_line = inspect.getsourcelines(func)
            except Exception:
                code_file = None
                code_line = None

        if asyncio.iscoroutinefunction(func):
            @functools.wraps(func)
            async def async_wrapper(*args, **kwargs):
                return await self._parent._execute(
                    func, True, args, kwargs, fn_name, self._kind, code_file, code_line,
                    self._default_model, self._default_provider, self._vector_db,
                    self._default_attributes, self._override_function_name,
                )
            return async_wrapper

        @functools.wraps(func)
        def sync_wrapper(*args, **kwargs):
            return self._parent._execute_sync(
                func, False, args, kwargs, fn_name, self._kind, code_file, code_line,
                self._default_model, self._default_provider, self._vector_db,
                self._default_attributes, self._override_function_name,
            )
        return sync_wrapper

    def __enter__(self):
        trace_id = current_trace_id.get() or f"tr_{uuid.uuid4().hex[:16]}"
        parent_span_id = current_parent_span_id.get()
        span_id = f"sp_{uuid.uuid4().hex[:12]}"

        t_token = current_trace_id.set(trace_id)
        s_token = current_parent_span_id.set(span_id)

        code_file = None
        code_line = None
        try:
            frame = inspect.currentframe()
            caller = frame.f_back if frame else None
            if caller:
                code_file = caller.f_code.co_filename
                code_line = caller.f_lineno
        except Exception:
            pass

        start_time = datetime.now(timezone.utc)
        start_t = time.perf_counter()
        self._active_stack.append(
            (trace_id, span_id, parent_span_id, t_token, s_token, start_time, start_t, code_file, code_line)
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self._active_stack:
            return False
        trace_id, span_id, parent_span_id, t_token, s_token, start_time, start_t, code_file, code_line = (
            self._active_stack.pop()
        )
        end_t = time.perf_counter()
        end_time = datetime.now(timezone.utc)
        duration_ms = (end_t - start_t) * 1000.0
        status = "ERROR" if exc_val is not None else "OK"
        error_msg = str(exc_val) if exc_val is not None else None

        span = self._parent._build_span(
            trace_id,
            span_id,
            parent_span_id,
            self._name or f"{self._kind}.span",
            self._kind,
            start_time,
            end_time,
            duration_ms,
            status,
            error_msg,
            code_file,
            code_line,
            self._default_model,
            self._default_provider,
            self._vector_db,
            dict(self._default_attributes),
        )
        ObzivClient.get_instance().record_span(trace_id, span)
        current_trace_id.reset(t_token)
        current_parent_span_id.reset(s_token)
        return False

    async def __aenter__(self):
        return self.__enter__()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        return self.__exit__(exc_type, exc_val, exc_tb)


class ObserveDecorator:
    def __call__(
        self,
        name: Optional[str] = None,
        kind: str = "internal",
    ):
        return self._make_decorator(name=name, kind=kind)

    def llm(
        self,
        model: Optional[str] = None,
        provider: Optional[str] = None,
        name: Optional[str] = None,
        file_path: Optional[str] = None,
        line_number: Optional[int] = None,
        function_name: Optional[str] = None,
    ):
        return self._make_decorator(
            name=name,
            kind="llm",
            default_model=model,
            default_provider=provider,
            file_path=file_path,
            line_number=line_number,
            function_name=function_name,
        )

    def vector_search(
        self,
        vector_db: Optional[str] = None,
        name: Optional[str] = None,
    ):
        return self._make_decorator(name=name, kind="vector_search", vector_db=vector_db)

    def db(
        self,
        name: Optional[str] = None,
    ):
        return self._make_decorator(name=name, kind="db")

    def external(
        self,
        name: Optional[str] = None,
    ):
        return self._make_decorator(name=name, kind="external")

    def job(
        self,
        name: Optional[str] = None,
    ):
        """Trace a standalone cron job, background task, or CLI script as a parent Worker trace."""
        return self._make_decorator(
            name=name,
            kind="internal",
            default_attributes={"process.component": "worker"},
        )

    def _make_decorator(
        self,
        name: Optional[str] = None,
        kind: str = "internal",
        default_model: Optional[str] = None,
        default_provider: Optional[str] = None,
        vector_db: Optional[str] = None,
        default_attributes: Optional[dict[str, Any]] = None,
        file_path: Optional[str] = None,
        line_number: Optional[int] = None,
        function_name: Optional[str] = None,
    ):
        return _ObserveContextDecorator(
            parent=self,
            name=name,
            kind=kind,
            default_model=default_model,
            default_provider=default_provider,
            vector_db=vector_db,
            default_attributes=default_attributes,
            file_path=file_path,
            line_number=line_number,
            function_name=function_name,
        )

    def _build_span(
        self,
        trace_id: str,
        span_id: str,
        parent_id: Optional[str],
        fn_name: str,
        kind: str,
        start_time: datetime,
        end_time: datetime,
        duration_ms: float,
        status: str,
        error_msg: Optional[str],
        code_file: Optional[str],
        code_line: Optional[int],
        default_model: Optional[str],
        default_provider: Optional[str],
        vector_db: Optional[str],
        extra_attrs: dict,
        caller_function: Optional[str] = None,
    ) -> dict[str, Any]:
        span = {
            "trace_id": trace_id,
            "span_id": span_id,
            "parent_span_id": parent_id,
            "name": fn_name,
            "kind": kind,
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_ms": duration_ms,
            "status_code": status,
            "error_message": error_msg,
            "file_path": code_file,
            "line_number": code_line,
            "function_name": caller_function or fn_name,
            "provider": default_provider,
            "model": default_model,
            "vector_db": vector_db,
            "prompt_tokens": extra_attrs.get("prompt_tokens", 0),
            "completion_tokens": extra_attrs.get("completion_tokens", 0),
            "total_tokens": extra_attrs.get("total_tokens", 0),
            "attributes": extra_attrs,
        }
        return span

    def _execute_sync(
        self, func, is_async, args, kwargs, fn_name, kind, code_file, code_line,
        default_model, default_provider, vector_db, default_attributes=None, caller_function=None
    ):
        trace_id = current_trace_id.get() or f"tr_{uuid.uuid4().hex[:16]}"
        parent_span_id = current_parent_span_id.get()
        span_id = f"sp_{uuid.uuid4().hex[:12]}"

        t_token = current_trace_id.set(trace_id)
        s_token = current_parent_span_id.set(span_id)

        start_time = datetime.now(timezone.utc)
        start_t = time.perf_counter()
        status = "OK"
        error_msg = None
        extra_attrs = dict(default_attributes or {})

        try:
            result = func(*args, **kwargs)
            # Check for usage metadata in return value
            if hasattr(result, "usage") and result.usage:
                extra_attrs["prompt_tokens"] = getattr(result.usage, "prompt_tokens", 0)
                extra_attrs["completion_tokens"] = getattr(result.usage, "completion_tokens", 0)
                extra_attrs["total_tokens"] = getattr(result.usage, "total_tokens", 0)
            return result
        except Exception as e:
            status = "ERROR"
            error_msg = str(e)
            raise
        finally:
            end_t = time.perf_counter()
            end_time = datetime.now(timezone.utc)
            duration_ms = (end_t - start_t) * 1000.0

            span = self._build_span(
                trace_id, span_id, parent_span_id, fn_name, kind, start_time, end_time,
                duration_ms, status, error_msg, code_file, code_line,
                default_model, default_provider, vector_db, extra_attrs, caller_function
            )
            ObzivClient.get_instance().record_span(trace_id, span)

            current_trace_id.reset(t_token)
            current_parent_span_id.reset(s_token)

    async def _execute(
        self, func, is_async, args, kwargs, fn_name, kind, code_file, code_line,
        default_model, default_provider, vector_db, default_attributes=None, caller_function=None
    ):
        trace_id = current_trace_id.get() or f"tr_{uuid.uuid4().hex[:16]}"
        parent_span_id = current_parent_span_id.get()
        span_id = f"sp_{uuid.uuid4().hex[:12]}"

        t_token = current_trace_id.set(trace_id)
        s_token = current_parent_span_id.set(span_id)

        start_time = datetime.now(timezone.utc)
        start_t = time.perf_counter()
        status = "OK"
        error_msg = None
        extra_attrs = dict(default_attributes or {})

        try:
            result = await func(*args, **kwargs)
            if hasattr(result, "usage") and result.usage:
                extra_attrs["prompt_tokens"] = getattr(result.usage, "prompt_tokens", 0)
                extra_attrs["completion_tokens"] = getattr(result.usage, "completion_tokens", 0)
                extra_attrs["total_tokens"] = getattr(result.usage, "total_tokens", 0)
            return result
        except Exception as e:
            status = "ERROR"
            error_msg = str(e)
            raise
        finally:
            end_t = time.perf_counter()
            end_time = datetime.now(timezone.utc)
            duration_ms = (end_t - start_t) * 1000.0

            span = self._build_span(
                trace_id, span_id, parent_span_id, fn_name, kind, start_time, end_time,
                duration_ms, status, error_msg, code_file, code_line,
                default_model, default_provider, vector_db, extra_attrs, caller_function
            )
            ObzivClient.get_instance().record_span(trace_id, span)

            current_trace_id.reset(t_token)
            current_parent_span_id.reset(s_token)


observe = ObserveDecorator()
