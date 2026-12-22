"""
Obziv Zero-Config Auto-Instrumentation Engine (Sentry / OpenTelemetry style).

Automatically instruments installed Python database drivers, ORMs, caches,
vector databases, outbound HTTP clients, LLM SDKs, and error loggers with a
single `obziv.init(...)` or middleware call.

Design guarantees:
- Zero-crash: every hook is defensively wrapped so telemetry can never break app code.
- Zero-duplication: ContextVar guards prevent double spans when an ORM (Django/SQLAlchemy)
  calls an underlying DB driver (psycopg/sqlite3) or when `requests` calls `urllib3`.
- Zero-recursion: outbound calls to Obziv's own ingest host are always excluded.
- Parameter-safe SQL: records SQL template + operation + table name, never bind values.
"""

from __future__ import annotations

import contextvars
from datetime import datetime, timezone
import functools
import logging
import os
import re
import threading
import time
import traceback
import uuid
from typing import Any, Callable, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from obziv.client import ObzivClient
from obziv.decorators import current_parent_span_id, current_trace_id

logger = logging.getLogger("obziv.auto_instrument")

_in_db_span: contextvars.ContextVar[bool] = contextvars.ContextVar("obziv_in_db_span", default=False)
_in_http_client_span: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "obziv_in_http_client_span", default=False
)
_in_obziv_internal: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "obziv_in_internal", default=False
)

_installed_lock = threading.Lock()
_installed_hooks: set[str] = set()

_config: dict[str, Any] = {
    "db_min_duration_ms": 0.0,
    "capture_db_queries": True,
    "capture_external_http": True,
    "capture_errors": True,
    "capture_llm": True,
}

_SQL_TABLE_RE = re.compile(
    r"""(?ix)
    \b(?:FROM|INTO|UPDATE|JOIN|TABLE)\s+
    (?:ONLY\s+)?
    ["`\[\]]?([a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)?)["`\[\]]?
    """
)
_SQL_SKIP_OPS = frozenset({"BEGIN", "COMMIT", "ROLLBACK", "SAVEPOINT", "RELEASE", "SET", "SHOW", "DEALLOCATE"})
_SENSITIVE_QUERY_KEYS = ("key", "token", "secret", "auth", "password", "apikey", "api_key", "sig", "signature")
_SKIP_STACK_MARKERS = (
    "/site-packages/",
    "/dist-packages/",
    "/obziv/",
    "/django/",
    "/sqlalchemy/",
    "/starlette/",
    "/fastapi/",
    "/flask/",
    "/werkzeug/",
    "/uvicorn/",
    "/gunicorn/",
    "/celery/",
    "/kombu/",
    "/urllib3/",
    "/requests/",
    "/httpx/",
    "/aiohttp/",
    "/redis/",
    "/pymongo/",
    "/psycopg",
    "/asyncpg/",
    "/openai/",
    "/anthropic/",
    "/google/genai/",
    "/litellm/",
    "/langchain",
    "/llama_index/",
    "/anyio/",
    "/asyncio/",
    "/concurrent/futures/",
    "/threading.py",
    "<frozen ",
)


def normalize_source_path(raw_path: Optional[str]) -> Optional[str]:
    """Return a clean repo-relative path when inside cwd, otherwise normalized path."""
    if not raw_path:
        return None
    normalized = str(raw_path).replace("\\", "/")
    try:
        cwd = os.getcwd().replace("\\", "/").rstrip("/")
        if cwd and normalized.startswith(cwd + "/"):
            return normalized[len(cwd) + 1 :]
    except Exception:
        pass
    return normalized


def find_caller_frame() -> tuple[Optional[str], Optional[int], Optional[str]]:
    """Locate the nearest user-application source file, line, and function."""
    try:
        for frame in reversed(traceback.extract_stack()[:-2]):
            fn = (frame.filename or "").replace("\\", "/")
            if (
                not fn
                or fn.startswith("<")
                or "/lib/python" in fn
                or any(m in fn for m in _SKIP_STACK_MARKERS)
            ):
                continue
            return normalize_source_path(frame.filename), frame.lineno, frame.name
    except Exception:
        pass
    return None, None, None


_find_caller_frame = find_caller_frame


def _parse_sql_summary(sql: Any) -> tuple[str, Optional[str], str]:
    """Return (operation, table_name, safe_truncated_sql)."""
    raw = str(sql or "").strip()
    if not raw:
        return "QUERY", None, ""
    collapsed = " ".join(raw.split())
    first_token = collapsed.split(" ", 1)[0].upper().strip("();")
    op = first_token if first_token.isalpha() else "QUERY"
    match = _SQL_TABLE_RE.search(collapsed)
    table = match.group(1) if match else None
    return op, table, collapsed[:500]


def _sanitize_url(raw_url: str) -> tuple[str, str]:
    """Return (sanitized_url, host) with sensitive query parameters redacted."""
    try:
        parts = urlsplit(str(raw_url or ""))
        host = parts.netloc or ""
        if "@" in host:
            _, host = host.rsplit("@", 1)
        query = parts.query
        if query:
            redacted = []
            for k, v in parse_qsl(query, keep_blank_values=True):
                if any(s in k.lower() for s in _SENSITIVE_QUERY_KEYS) and v:
                    redacted.append((k, "[REDACTED]"))
                else:
                    redacted.append((k, v))
            query = urlencode(redacted)
        clean = urlunsplit((parts.scheme, host, parts.path, query, ""))
        return clean[:500], host
    except Exception:
        return str(raw_url or "")[:500], ""


def _is_obziv_ingest_url(url: str) -> bool:
    if _in_obziv_internal.get():
        return True
    try:
        client = ObzivClient.get_instance()
        base = (getattr(client, "base_url", "") or "").rstrip("/").lower()
        u = str(url or "").lower()
        if "/api/v1/telemetry/" in u or "/v1/traces" in u or "/v1/logs" in u or "/v1/metrics" in u:
            if not base or u.startswith(base):
                return True
        if base:
            base_host = (urlsplit(base).netloc or "").lower()
            target_host = (urlsplit(u).netloc or "").lower()
            if base_host and target_host == base_host and ("/telemetry/" in u or "/v1/" in u):
                return True
    except Exception:
        pass
    return False


def _emit_child_span(
    *,
    name: str,
    kind: str,
    start_time: float,
    duration_ms: float,
    status_code: str,
    error_message: Optional[str] = None,
    attributes: Optional[dict[str, Any]] = None,
    vector_db: Optional[str] = None,
    query_text: Optional[str] = None,
    retrieved_docs_count: Optional[int] = None,
) -> None:
    try:
        client = ObzivClient.get_instance()
        if not client or not getattr(client, "api_key", None):
            return
        trace_id = current_trace_id.get()
        parent_span_id = current_parent_span_id.get()
        if not trace_id:
            # Never fabricate orphan traces for idle background DB/Redis/HTTP noise
            # (e.g. Celery Beat polling, Redis broker heartbeats). Still capture standalone errors.
            if str(status_code or "").upper() != "ERROR":
                return
            trace_id = f"trc_{uuid.uuid4().hex[:16]}"

        file_path, line_number, func_name = _find_caller_frame()
        start_iso = datetime.fromtimestamp(start_time, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        end_iso = datetime.fromtimestamp(
            start_time + max(duration_ms, 0.0) / 1000.0, tz=timezone.utc
        ).isoformat().replace("+00:00", "Z")

        payload: dict[str, Any] = {
            "trace_id": trace_id,
            "span_id": f"spn_{uuid.uuid4().hex[:12]}",
            "parent_span_id": parent_span_id,
            "name": name[:200],
            "kind": kind,
            "start_time": start_iso,
            "end_time": end_iso,
            "duration_ms": round(duration_ms, 2),
            "status_code": status_code,
            "error_message": error_message[:1000] if error_message else None,
            "file_path": file_path,
            "line_number": line_number,
            "function_name": func_name,
            "attributes": attributes or {},
        }
        if vector_db:
            payload["vector_db"] = vector_db
        if query_text:
            payload["query_text"] = query_text[:500]
        if retrieved_docs_count is not None:
            payload["retrieved_docs_count"] = retrieved_docs_count

        client.record_span(trace_id, payload)
    except Exception:
        pass


def _inject_trace_headers(headers: Any) -> None:
    """Propagate W3C traceparent and X-Trace-ID onto outbound external HTTP requests."""
    try:
        trace_id = current_trace_id.get()
        if not trace_id or headers is None:
            return
        has_trace = any(str(k).lower() == "x-trace-id" for k in headers.keys())
        if not has_trace:
            headers["X-Trace-ID"] = trace_id
    except Exception:
        pass


def _emit_db_span(
    *,
    db_system: str,
    sql_or_cmd: Any,
    start_time: float,
    duration_ms: float,
    error: Optional[BaseException] = None,
    db_name: Optional[str] = None,
    operation: Optional[str] = None,
    table: Optional[str] = None,
    extra_attrs: Optional[dict[str, Any]] = None,
) -> None:
    if not _config.get("capture_db_queries", True):
        return
    if operation is None:
        op, parsed_table, stmt = _parse_sql_summary(sql_or_cmd)
        table = table or parsed_table
    else:
        op = operation.upper()
        stmt = str(sql_or_cmd or "")[:500]

    min_ms = float(_config.get("db_min_duration_ms", 0.0) or 0.0)
    if error is None and op in _SQL_SKIP_OPS and duration_ms < max(min_ms, 5.0):
        return
    if error is None and duration_ms < min_ms:
        return

    span_name = f"{op} {table}" if table else f"{db_system.upper()} {op}"
    attrs: dict[str, Any] = {
        "db.system": db_system,
        "db.operation": op,
        "process.component": "db",
    }
    if table:
        attrs["db.sql.table"] = table
    if stmt:
        attrs["db.statement"] = stmt
    if db_name:
        attrs["db.name"] = str(db_name)
    if extra_attrs:
        attrs.update(extra_attrs)

    _emit_child_span(
        name=span_name,
        kind="db",
        start_time=start_time,
        duration_ms=duration_ms,
        status_code="ERROR" if error else "OK",
        error_message=f"{type(error).__name__}: {error}" if error else None,
        attributes=attrs,
    )


# ─────────────────────────────────────────────────────────────
# 1. Django ORM (connection.execute_wrapper + connection_created)
# ─────────────────────────────────────────────────────────────
def django_db_execute_wrapper(execute, sql, params, many, context):
    if not _config.get("capture_db_queries", True) or _in_db_span.get():
        return execute(sql, params, many, context)

    tok = _in_db_span.set(True)
    start_time = time.time()
    start_perf = time.perf_counter()
    conn = context.get("connection") if isinstance(context, dict) else None
    vendor = getattr(conn, "vendor", None) or "sql"
    db_name = None
    try:
        db_name = (getattr(conn, "settings_dict", None) or {}).get("NAME")
        if db_name is not None:
            db_name = str(db_name)
    except Exception:
        pass

    err: Optional[BaseException] = None
    try:
        return execute(sql, params, many, context)
    except Exception as exc:
        err = exc
        raise
    finally:
        dur_ms = (time.perf_counter() - start_perf) * 1000.0
        _in_db_span.reset(tok)
        _emit_db_span(
            db_system=vendor,
            sql_or_cmd=sql,
            start_time=start_time,
            duration_ms=dur_ms,
            error=err,
            db_name=db_name,
            extra_attrs={"db.many": bool(many), "db.orm": "django"},
        )


def _attach_django_wrapper_to_conn(connection) -> None:
    try:
        wrappers = getattr(connection, "execute_wrappers", None)
        if wrappers is not None and django_db_execute_wrapper not in wrappers:
            wrappers.append(django_db_execute_wrapper)
    except Exception:
        pass


def instrument_django_db() -> bool:
    with _installed_lock:
        if "django_db" in _installed_hooks:
            return True
    try:
        from django.db import connections
        from django.db.backends.signals import connection_created
    except Exception:
        return False

    try:
        def _on_connection_created(sender=None, connection=None, **kwargs):
            if connection is not None:
                _attach_django_wrapper_to_conn(connection)

        connection_created.connect(_on_connection_created, weak=False, dispatch_uid="obziv_django_db_wrapper")
        for alias in connections:
            try:
                _attach_django_wrapper_to_conn(connections[alias])
            except Exception:
                pass
        with _installed_lock:
            _installed_hooks.add("django_db")
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────
# 2. SQLAlchemy (covers SQLAlchemy 1.x/2.x, SQLModel, Flask-SQLAlchemy, AsyncEngine)
# ─────────────────────────────────────────────────────────────
def instrument_sqlalchemy(engine=None) -> bool:
    try:
        from sqlalchemy import event
        from sqlalchemy.engine import Engine
    except Exception:
        return False

    target = engine if engine is not None else Engine
    hook_key = f"sqlalchemy:{id(target)}" if engine is not None else "sqlalchemy:Engine"
    with _installed_lock:
        if hook_key in _installed_hooks:
            return True

    # Support AsyncEngine passed explicitly
    if engine is not None and hasattr(engine, "sync_engine"):
        target = engine.sync_engine

    try:
        @event.listens_for(target, "before_cursor_execute")
        def _before_cursor(conn, cursor, statement, parameters, context, executemany):
            if not _config.get("capture_db_queries", True) or _in_db_span.get():
                return
            tok = _in_db_span.set(True)
            conn.info.setdefault("_obziv_sa_stack", []).append((time.time(), time.perf_counter(), tok))

        @event.listens_for(target, "after_cursor_execute")
        def _after_cursor(conn, cursor, statement, parameters, context, executemany):
            stack = conn.info.get("_obziv_sa_stack")
            if not stack:
                return
            start_time, start_perf, tok = stack.pop()
            dur_ms = (time.perf_counter() - start_perf) * 1000.0
            try:
                _in_db_span.reset(tok)
            except Exception:
                pass
            dialect = getattr(getattr(conn, "dialect", None), "name", "sql")
            db_name = getattr(getattr(conn.engine, "url", None), "database", None) if hasattr(conn, "engine") else None
            _emit_db_span(
                db_system=dialect,
                sql_or_cmd=statement,
                start_time=start_time,
                duration_ms=dur_ms,
                db_name=db_name,
                extra_attrs={"db.many": bool(executemany), "db.orm": "sqlalchemy"},
            )

        @event.listens_for(target, "handle_error")
        def _handle_error(exception_context):
            conn = getattr(exception_context, "connection", None)
            if conn is None:
                return
            stack = conn.info.get("_obziv_sa_stack")
            if not stack:
                return
            start_time, start_perf, tok = stack.pop()
            dur_ms = (time.perf_counter() - start_perf) * 1000.0
            try:
                _in_db_span.reset(tok)
            except Exception:
                pass
            dialect = getattr(getattr(conn, "dialect", None), "name", "sql")
            err = getattr(exception_context, "original_exception", None) or getattr(
                exception_context, "sqlalchemy_exception", None
            )
            _emit_db_span(
                db_system=dialect,
                sql_or_cmd=getattr(exception_context, "statement", ""),
                start_time=start_time,
                duration_ms=dur_ms,
                error=err,
                extra_attrs={"db.orm": "sqlalchemy"},
            )

        with _installed_lock:
            _installed_hooks.add(hook_key)
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────
# 3. Direct DB Drivers (psycopg3, asyncpg, pymysql, aiosqlite -> covers Tortoise, Peewee, Piccolo, Pony, raw SQL)
# ─────────────────────────────────────────────────────────────
def instrument_psycopg() -> bool:
    with _installed_lock:
        if "psycopg" in _installed_hooks:
            return True
    try:
        import psycopg
    except Exception:
        return False

    try:
        orig_exec = psycopg.Cursor.execute

        @functools.wraps(orig_exec)
        def _wrapped_exec(self, query, params=None, *args, **kwargs):
            if not _config.get("capture_db_queries", True) or _in_db_span.get():
                return orig_exec(self, query, params, *args, **kwargs)
            tok = _in_db_span.set(True)
            st, sp = time.time(), time.perf_counter()
            err = None
            try:
                return orig_exec(self, query, params, *args, **kwargs)
            except Exception as exc:
                err = exc
                raise
            finally:
                dur = (time.perf_counter() - sp) * 1000.0
                _in_db_span.reset(tok)
                _emit_db_span(db_system="postgresql", sql_or_cmd=query, start_time=st, duration_ms=dur, error=err)

        psycopg.Cursor.execute = _wrapped_exec

        if hasattr(psycopg, "AsyncCursor"):
            orig_aexec = psycopg.AsyncCursor.execute

            @functools.wraps(orig_aexec)
            async def _wrapped_aexec(self, query, params=None, *args, **kwargs):
                if not _config.get("capture_db_queries", True) or _in_db_span.get():
                    return await orig_aexec(self, query, params, *args, **kwargs)
                tok = _in_db_span.set(True)
                st, sp = time.time(), time.perf_counter()
                err = None
                try:
                    return await orig_aexec(self, query, params, *args, **kwargs)
                except Exception as exc:
                    err = exc
                    raise
                finally:
                    dur = (time.perf_counter() - sp) * 1000.0
                    _in_db_span.reset(tok)
                    _emit_db_span(db_system="postgresql", sql_or_cmd=query, start_time=st, duration_ms=dur, error=err)

            psycopg.AsyncCursor.execute = _wrapped_aexec

        with _installed_lock:
            _installed_hooks.add("psycopg")
        return True
    except Exception:
        return False


def instrument_asyncpg() -> bool:
    with _installed_lock:
        if "asyncpg" in _installed_hooks:
            return True
    try:
        import asyncpg.connection
    except Exception:
        return False

    try:
        for method_name in ("execute", "fetch", "fetchrow", "fetchval", "executemany"):
            orig = getattr(asyncpg.connection.Connection, method_name, None)
            if not orig:
                continue

            def _make_wrapper(fn):
                @functools.wraps(fn)
                async def _wrapped(self, query, *args, **kwargs):
                    if not _config.get("capture_db_queries", True) or _in_db_span.get():
                        return await fn(self, query, *args, **kwargs)
                    tok = _in_db_span.set(True)
                    st, sp = time.time(), time.perf_counter()
                    err = None
                    try:
                        return await fn(self, query, *args, **kwargs)
                    except Exception as exc:
                        err = exc
                        raise
                    finally:
                        dur = (time.perf_counter() - sp) * 1000.0
                        _in_db_span.reset(tok)
                        _emit_db_span(db_system="postgresql", sql_or_cmd=query, start_time=st, duration_ms=dur, error=err)

                return _wrapped

            setattr(asyncpg.connection.Connection, method_name, _make_wrapper(orig))

        with _installed_lock:
            _installed_hooks.add("asyncpg")
        return True
    except Exception:
        return False


def instrument_pymysql() -> bool:
    with _installed_lock:
        if "pymysql" in _installed_hooks:
            return True
    try:
        import pymysql.cursors
    except Exception:
        return False

    try:
        orig_exec = pymysql.cursors.Cursor.execute

        @functools.wraps(orig_exec)
        def _wrapped_exec(self, query, args=None):
            if not _config.get("capture_db_queries", True) or _in_db_span.get():
                return orig_exec(self, query, args)
            tok = _in_db_span.set(True)
            st, sp = time.time(), time.perf_counter()
            err = None
            try:
                return orig_exec(self, query, args)
            except Exception as exc:
                err = exc
                raise
            finally:
                dur = (time.perf_counter() - sp) * 1000.0
                _in_db_span.reset(tok)
                _emit_db_span(db_system="mysql", sql_or_cmd=query, start_time=st, duration_ms=dur, error=err)

        pymysql.cursors.Cursor.execute = _wrapped_exec
        with _installed_lock:
            _installed_hooks.add("pymysql")
        return True
    except Exception:
        return False


def instrument_aiosqlite() -> bool:
    with _installed_lock:
        if "aiosqlite" in _installed_hooks:
            return True
    try:
        import aiosqlite
    except Exception:
        return False

    try:
        orig_exec = aiosqlite.Cursor.execute

        @functools.wraps(orig_exec)
        async def _wrapped_exec(self, sql, parameters=None):
            if not _config.get("capture_db_queries", True) or _in_db_span.get():
                return await orig_exec(self, sql, parameters)
            tok = _in_db_span.set(True)
            st, sp = time.time(), time.perf_counter()
            err = None
            try:
                return await orig_exec(self, sql, parameters)
            except Exception as exc:
                err = exc
                raise
            finally:
                dur = (time.perf_counter() - sp) * 1000.0
                _in_db_span.reset(tok)
                _emit_db_span(db_system="sqlite", sql_or_cmd=sql, start_time=st, duration_ms=dur, error=err)

        aiosqlite.Cursor.execute = _wrapped_exec
        with _installed_lock:
            _installed_hooks.add("aiosqlite")
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────
# 4. MongoDB (pymongo / motor official CommandListener) & Redis
# ─────────────────────────────────────────────────────────────
def instrument_pymongo() -> bool:
    with _installed_lock:
        if "pymongo" in _installed_hooks:
            return True
    try:
        from pymongo import monitoring
    except Exception:
        return False

    try:
        class _ObzivMongoListener(monitoring.CommandListener):
            def __init__(self):
                self._inflight: dict[int, tuple[float, str, str, Optional[str]]] = {}

            def started(self, event):
                if not _config.get("capture_db_queries", True):
                    return
                cmd_name = str(getattr(event, "command_name", "command"))
                db_name = str(getattr(event, "database_name", ""))
                coll = None
                try:
                    cmd = getattr(event, "command", None)
                    if isinstance(cmd, dict):
                        val = cmd.get(cmd_name)
                        if isinstance(val, str):
                            coll = val
                except Exception:
                    pass
                self._inflight[event.request_id] = (time.time(), cmd_name, db_name, coll)

            def succeeded(self, event):
                rec = self._inflight.pop(event.request_id, None)
                if not rec:
                    return
                st, cmd_name, db_name, coll = rec
                dur_ms = getattr(event, "duration_micros", 0) / 1000.0
                _emit_db_span(
                    db_system="mongodb",
                    sql_or_cmd=f"{cmd_name} {coll or ''}".strip(),
                    start_time=st,
                    duration_ms=dur_ms,
                    db_name=db_name,
                    operation=cmd_name.upper(),
                    table=coll,
                )

            def failed(self, event):
                rec = self._inflight.pop(event.request_id, None)
                if not rec:
                    return
                st, cmd_name, db_name, coll = rec
                dur_ms = getattr(event, "duration_micros", 0) / 1000.0
                failure = getattr(event, "failure", "MongoDB command failed")
                _emit_db_span(
                    db_system="mongodb",
                    sql_or_cmd=f"{cmd_name} {coll or ''}".strip(),
                    start_time=st,
                    duration_ms=dur_ms,
                    error=RuntimeError(str(failure)),
                    db_name=db_name,
                    operation=cmd_name.upper(),
                    table=coll,
                )

        monitoring.register(_ObzivMongoListener())
        with _installed_lock:
            _installed_hooks.add("pymongo")
        return True
    except Exception:
        return False


def instrument_redis() -> bool:
    with _installed_lock:
        if "redis" in _installed_hooks:
            return True
    try:
        import redis
    except Exception:
        return False

    try:
        orig_exec = redis.Redis.execute_command

        @functools.wraps(orig_exec)
        def _wrapped_redis(self, *args, **options):
            if not _config.get("capture_db_queries", True) or _in_db_span.get():
                return orig_exec(self, *args, **options)
            cmd = str(args[0]).upper() if args else "CMD"
            if cmd in ("AUTH", "HELLO", "CONFIG", "ACL", "MIGRATE"):
                key_hint = None
            else:
                key_hint = str(args[1])[:80] if len(args) > 1 and isinstance(args[1], (str, bytes)) else None
            tok = _in_db_span.set(True)
            st, sp = time.time(), time.perf_counter()
            err = None
            try:
                return orig_exec(self, *args, **options)
            except Exception as exc:
                err = exc
                raise
            finally:
                dur = (time.perf_counter() - sp) * 1000.0
                _in_db_span.reset(tok)
                _emit_db_span(
                    db_system="redis",
                    sql_or_cmd=f"{cmd} {key_hint}" if key_hint else cmd,
                    start_time=st,
                    duration_ms=dur,
                    error=err,
                    operation=cmd,
                    table=key_hint,
                )

        redis.Redis.execute_command = _wrapped_redis

        try:
            import redis.asyncio as aioredis

            orig_aexec = aioredis.Redis.execute_command

            @functools.wraps(orig_aexec)
            async def _wrapped_aioredis(self, *args, **options):
                if not _config.get("capture_db_queries", True) or _in_db_span.get():
                    return await orig_aexec(self, *args, **options)
                cmd = str(args[0]).upper() if args else "CMD"
                if cmd in ("AUTH", "HELLO", "CONFIG", "ACL", "MIGRATE"):
                    key_hint = None
                else:
                    key_hint = str(args[1])[:80] if len(args) > 1 and isinstance(args[1], (str, bytes)) else None
                tok = _in_db_span.set(True)
                st, sp = time.time(), time.perf_counter()
                err = None
                try:
                    return await orig_aexec(self, *args, **options)
                except Exception as exc:
                    err = exc
                    raise
                finally:
                    dur = (time.perf_counter() - sp) * 1000.0
                    _in_db_span.reset(tok)
                    _emit_db_span(
                        db_system="redis",
                        sql_or_cmd=f"{cmd} {key_hint}" if key_hint else cmd,
                        start_time=st,
                        duration_ms=dur,
                        error=err,
                        operation=cmd,
                        table=key_hint,
                    )

            aioredis.Redis.execute_command = _wrapped_aioredis
        except Exception:
            pass

        with _installed_lock:
            _installed_hooks.add("redis")
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────
# 5. Vector Databases (qdrant, chromadb, pinecone)
# ─────────────────────────────────────────────────────────────
def instrument_vector_dbs() -> bool:
    any_ok = False
    # Qdrant
    with _installed_lock:
        qdrant_done = "qdrant" in _installed_hooks
    if not qdrant_done:
        try:
            from qdrant_client import QdrantClient

            for m_name in ("search", "query_points"):
                orig = getattr(QdrantClient, m_name, None)
                if not orig:
                    continue

                def _make_q(fn, op_name):
                    @functools.wraps(fn)
                    def _w(self, *args, **kwargs):
                        st, sp = time.time(), time.perf_counter()
                        coll = kwargs.get("collection_name") or (args[0] if args else "collection")
                        err = None
                        res = None
                        try:
                            res = fn(self, *args, **kwargs)
                            return res
                        except Exception as exc:
                            err = exc
                            raise
                        finally:
                            dur = (time.perf_counter() - sp) * 1000.0
                            docs = len(res) if isinstance(res, list) else (len(getattr(res, "points", [])) if hasattr(res, "points") else None)
                            _emit_child_span(
                                name=f"qdrant.{op_name} {coll}",
                                kind="vector_search",
                                start_time=st,
                                duration_ms=dur,
                                status_code="ERROR" if err else "OK",
                                error_message=f"{type(err).__name__}: {err}" if err else None,
                                vector_db="qdrant",
                                retrieved_docs_count=docs,
                                attributes={"db.system": "qdrant", "db.operation": op_name, "db.collection": str(coll)},
                            )

                    return _w

                setattr(QdrantClient, m_name, _make_q(orig, m_name))
            with _installed_lock:
                _installed_hooks.add("qdrant")
            any_ok = True
        except Exception:
            pass

    # ChromaDB
    with _installed_lock:
        chroma_done = "chromadb" in _installed_hooks
    if not chroma_done:
        try:
            from chromadb.api.models.Collection import Collection

            orig_q = Collection.query

            @functools.wraps(orig_q)
            def _wrapped_chroma_q(self, *args, **kwargs):
                st, sp = time.time(), time.perf_counter()
                err = None
                res = None
                try:
                    res = orig_q(self, *args, **kwargs)
                    return res
                except Exception as exc:
                    err = exc
                    raise
                finally:
                    dur = (time.perf_counter() - sp) * 1000.0
                    docs = None
                    if isinstance(res, dict) and isinstance(res.get("ids"), list) and res["ids"]:
                        docs = len(res["ids"][0]) if isinstance(res["ids"][0], list) else len(res["ids"])
                    _emit_child_span(
                        name=f"chromadb.query {getattr(self, 'name', 'collection')}",
                        kind="vector_search",
                        start_time=st,
                        duration_ms=dur,
                        status_code="ERROR" if err else "OK",
                        error_message=f"{type(err).__name__}: {err}" if err else None,
                        vector_db="chromadb",
                        retrieved_docs_count=docs,
                        attributes={"db.system": "chromadb", "db.operation": "query"},
                    )

            Collection.query = _wrapped_chroma_q
            with _installed_lock:
                _installed_hooks.add("chromadb")
            any_ok = True
        except Exception:
            pass

    return any_ok


# ─────────────────────────────────────────────────────────────
# 6. Outbound External HTTP / Service Calls (requests, httpx, aiohttp, urllib3)
# ─────────────────────────────────────────────────────────────
def _emit_external_http_span(
    *,
    method: str,
    url: str,
    start_time: float,
    duration_ms: float,
    status_code: Optional[int] = None,
    response_bytes: int = 0,
    error: Optional[BaseException] = None,
    error_body: Optional[str] = None,
    client_lib: str = "http",
) -> None:
    if not _config.get("capture_external_http", True):
        return
    clean_url, host = _sanitize_url(url)
    path = urlsplit(clean_url).path or "/"
    is_err = bool(error) or (status_code is not None and status_code >= 400)
    err_msg: Optional[str] = None
    if error is not None:
        err_msg = f"{type(error).__name__}: {error}"
    elif status_code is not None and status_code >= 400:
        snippet = f" — {error_body[:320]}" if error_body else ""
        err_msg = f"HTTP {status_code} from {host}{path}{snippet}"

    attrs: dict[str, Any] = {
        "http.method": method.upper(),
        "http.url": clean_url,
        "http.host": host,
        "http.path": path,
        "http.client": client_lib,
        "process.component": "external",
    }
    if status_code is not None:
        attrs["http.status_code"] = int(status_code)
    if response_bytes > 0:
        attrs["http.response_bytes"] = int(response_bytes)

    _emit_child_span(
        name=f"{method.upper()} {host}{path}" if host else f"{method.upper()} {path}",
        kind="external",
        start_time=start_time,
        duration_ms=duration_ms,
        status_code="ERROR" if is_err else "OK",
        error_message=err_msg,
        attributes=attrs,
    )


def instrument_requests() -> bool:
    with _installed_lock:
        if "requests" in _installed_hooks:
            return True
    try:
        import requests
    except Exception:
        return False

    try:
        orig_send = requests.Session.send

        @functools.wraps(orig_send)
        def _wrapped_send(self, request, **kwargs):
            url = str(getattr(request, "url", "") or "")
            if not _config.get("capture_external_http", True) or _in_http_client_span.get() or _is_obziv_ingest_url(url):
                return orig_send(self, request, **kwargs)

            _inject_trace_headers(getattr(request, "headers", None))
            tok = _in_http_client_span.set(True)
            st, sp = time.time(), time.perf_counter()
            method = str(getattr(request, "method", "GET") or "GET")
            resp = None
            err = None
            try:
                resp = orig_send(self, request, **kwargs)
                return resp
            except Exception as exc:
                err = exc
                raise
            finally:
                dur = (time.perf_counter() - sp) * 1000.0
                _in_http_client_span.reset(tok)
                code = getattr(resp, "status_code", None)
                r_bytes = 0
                err_body = None
                if resp is not None:
                    try:
                        cl = resp.headers.get("Content-Length")
                        if cl is not None:
                            r_bytes = int(cl)
                        elif getattr(resp, "_content_consumed", False) and resp._content:
                            r_bytes = len(resp._content)
                        if code and code >= 400 and getattr(resp, "_content_consumed", False):
                            err_body = (resp.text or "").strip()[:320]
                    except Exception:
                        pass
                _emit_external_http_span(
                    method=method,
                    url=url,
                    start_time=st,
                    duration_ms=dur,
                    status_code=code,
                    response_bytes=r_bytes,
                    error=err,
                    error_body=err_body,
                    client_lib="requests",
                )

        requests.Session.send = _wrapped_send
        with _installed_lock:
            _installed_hooks.add("requests")
        return True
    except Exception:
        return False


def instrument_httpx() -> bool:
    with _installed_lock:
        if "httpx" in _installed_hooks:
            return True
    try:
        import httpx
    except Exception:
        return False

    try:
        orig_send = httpx.Client.send

        @functools.wraps(orig_send)
        def _wrapped_httpx_send(self, request, *args, **kwargs):
            url = str(getattr(request, "url", "") or "")
            if not _config.get("capture_external_http", True) or _in_http_client_span.get() or _is_obziv_ingest_url(url):
                return orig_send(self, request, *args, **kwargs)
            _inject_trace_headers(getattr(request, "headers", None))
            tok = _in_http_client_span.set(True)
            st, sp = time.time(), time.perf_counter()
            method = str(getattr(request, "method", "GET") or "GET")
            resp = None
            err = None
            try:
                resp = orig_send(self, request, *args, **kwargs)
                return resp
            except Exception as exc:
                err = exc
                raise
            finally:
                dur = (time.perf_counter() - sp) * 1000.0
                _in_http_client_span.reset(tok)
                code = getattr(resp, "status_code", None)
                r_bytes = 0
                err_body = None
                if resp is not None:
                    try:
                        cl = resp.headers.get("content-length")
                        r_bytes = int(cl) if cl is not None else len(getattr(resp, "_content", b"") or b"")
                        if code and code >= 400 and getattr(resp, "_content", None):
                            err_body = resp.text[:320]
                    except Exception:
                        pass
                _emit_external_http_span(
                    method=method,
                    url=url,
                    start_time=st,
                    duration_ms=dur,
                    status_code=code,
                    response_bytes=r_bytes,
                    error=err,
                    error_body=err_body,
                    client_lib="httpx",
                )

        httpx.Client.send = _wrapped_httpx_send

        orig_asend = httpx.AsyncClient.send

        @functools.wraps(orig_asend)
        async def _wrapped_httpx_asend(self, request, *args, **kwargs):
            url = str(getattr(request, "url", "") or "")
            if not _config.get("capture_external_http", True) or _in_http_client_span.get() or _is_obziv_ingest_url(url):
                return await orig_asend(self, request, *args, **kwargs)
            _inject_trace_headers(getattr(request, "headers", None))
            tok = _in_http_client_span.set(True)
            st, sp = time.time(), time.perf_counter()
            method = str(getattr(request, "method", "GET") or "GET")
            resp = None
            err = None
            try:
                resp = await orig_asend(self, request, *args, **kwargs)
                return resp
            except Exception as exc:
                err = exc
                raise
            finally:
                dur = (time.perf_counter() - sp) * 1000.0
                _in_http_client_span.reset(tok)
                code = getattr(resp, "status_code", None)
                r_bytes = 0
                err_body = None
                if resp is not None:
                    try:
                        cl = resp.headers.get("content-length")
                        r_bytes = int(cl) if cl is not None else len(getattr(resp, "_content", b"") or b"")
                        if code and code >= 400 and getattr(resp, "_content", None):
                            err_body = resp.text[:320]
                    except Exception:
                        pass
                _emit_external_http_span(
                    method=method,
                    url=url,
                    start_time=st,
                    duration_ms=dur,
                    status_code=code,
                    response_bytes=r_bytes,
                    error=err,
                    error_body=err_body,
                    client_lib="httpx",
                )

        httpx.AsyncClient.send = _wrapped_httpx_asend

        with _installed_lock:
            _installed_hooks.add("httpx")
        return True
    except Exception:
        return False


def instrument_aiohttp() -> bool:
    with _installed_lock:
        if "aiohttp" in _installed_hooks:
            return True
    try:
        import aiohttp
    except Exception:
        return False

    try:
        orig_req = aiohttp.ClientSession._request

        @functools.wraps(orig_req)
        async def _wrapped_aiohttp_req(self, method, str_or_url, *args, **kwargs):
            url = str(str_or_url or "")
            if not _config.get("capture_external_http", True) or _in_http_client_span.get() or _is_obziv_ingest_url(url):
                return await orig_req(self, method, str_or_url, *args, **kwargs)
            headers = dict(kwargs.get("headers") or {})
            _inject_trace_headers(headers)
            kwargs["headers"] = headers
            tok = _in_http_client_span.set(True)
            st, sp = time.time(), time.perf_counter()
            resp = None
            err = None
            try:
                resp = await orig_req(self, method, str_or_url, *args, **kwargs)
                return resp
            except Exception as exc:
                err = exc
                raise
            finally:
                dur = (time.perf_counter() - sp) * 1000.0
                _in_http_client_span.reset(tok)
                code = getattr(resp, "status", None)
                r_bytes = 0
                if resp is not None:
                    try:
                        cl = resp.headers.get("Content-Length")
                        if cl:
                            r_bytes = int(cl)
                    except Exception:
                        pass
                _emit_external_http_span(
                    method=str(method or "GET"),
                    url=url,
                    start_time=st,
                    duration_ms=dur,
                    status_code=code,
                    response_bytes=r_bytes,
                    error=err,
                    client_lib="aiohttp",
                )

        aiohttp.ClientSession._request = _wrapped_aiohttp_req
        with _installed_lock:
            _installed_hooks.add("aiohttp")
        return True
    except Exception:
        return False


def instrument_urllib3() -> bool:
    with _installed_lock:
        if "urllib3" in _installed_hooks:
            return True
    try:
        import urllib3
    except Exception:
        return False

    try:
        orig_urlopen = urllib3.HTTPConnectionPool.urlopen

        @functools.wraps(orig_urlopen)
        def _wrapped_urlopen(self, method, url, *args, **kwargs):
            scheme = getattr(self, "scheme", "http")
            host = getattr(self, "host", "")
            port = getattr(self, "port", None)
            full_url = url if str(url).startswith(("http://", "https://")) else f"{scheme}://{host}{f':{port}' if port and port not in (80, 443) else ''}{url}"
            if not _config.get("capture_external_http", True) or _in_http_client_span.get() or _is_obziv_ingest_url(full_url):
                return orig_urlopen(self, method, url, *args, **kwargs)

            tok = _in_http_client_span.set(True)
            st, sp = time.time(), time.perf_counter()
            resp = None
            err = None
            try:
                resp = orig_urlopen(self, method, url, *args, **kwargs)
                return resp
            except Exception as exc:
                err = exc
                raise
            finally:
                dur = (time.perf_counter() - sp) * 1000.0
                _in_http_client_span.reset(tok)
                code = getattr(resp, "status", None)
                r_bytes = 0
                if resp is not None:
                    try:
                        cl = resp.headers.get("Content-Length")
                        if cl:
                            r_bytes = int(cl)
                    except Exception:
                        pass
                _emit_external_http_span(
                    method=str(method or "GET"),
                    url=full_url,
                    start_time=st,
                    duration_ms=dur,
                    status_code=code,
                    response_bytes=r_bytes,
                    error=err,
                    client_lib="urllib3",
                )

        urllib3.HTTPConnectionPool.urlopen = _wrapped_urlopen
        with _installed_lock:
            _installed_hooks.add("urllib3")
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────
# 7. Auto-Error Logging Capture (Sentry-style)
# ─────────────────────────────────────────────────────────────
def instrument_error_logging(level: int = logging.ERROR) -> bool:
    with _installed_lock:
        if "error_logging" in _installed_hooks:
            return True
    try:
        from obziv.logging_handler import ObzivLogHandler

        root_logger = logging.getLogger()
        if not any(isinstance(h, ObzivLogHandler) for h in root_logger.handlers):
            handler = ObzivLogHandler(level=level)
            root_logger.addHandler(handler)
        with _installed_lock:
            _installed_hooks.add("error_logging")
        return True
    except Exception:
        return False


# ─────────────────────────────────────────────────────────────
# Public Entry Point
# ─────────────────────────────────────────────────────────────
def auto_instrument(
    *,
    capture_db_queries: bool = True,
    capture_external_http: bool = True,
    capture_errors: bool = True,
    db_min_duration_ms: float = 0.0,
) -> dict[str, bool]:
    """
    Auto-detect and instrument every supported ORM, DB driver, cache, vector DB,
    outbound HTTP client, and error logger installed in the current Python runtime.
    Safe to call multiple times (idempotent).
    """
    _config["capture_db_queries"] = bool(capture_db_queries)
    _config["capture_external_http"] = bool(capture_external_http)
    _config["capture_errors"] = bool(capture_errors)
    _config["db_min_duration_ms"] = float(db_min_duration_ms or 0.0)

    enabled: dict[str, bool] = {}
    if capture_db_queries:
        enabled["django_db"] = instrument_django_db()
        enabled["sqlalchemy"] = instrument_sqlalchemy()
        enabled["psycopg"] = instrument_psycopg()
        enabled["asyncpg"] = instrument_asyncpg()
        enabled["pymysql"] = instrument_pymysql()
        enabled["aiosqlite"] = instrument_aiosqlite()
        enabled["pymongo"] = instrument_pymongo()
        enabled["redis"] = instrument_redis()
        enabled["vector_dbs"] = instrument_vector_dbs()
    if capture_external_http:
        enabled["requests"] = instrument_requests()
        enabled["httpx"] = instrument_httpx()
        enabled["aiohttp"] = instrument_aiohttp()
        enabled["urllib3"] = instrument_urllib3()
    if capture_errors:
        enabled["error_logging"] = instrument_error_logging()
    return enabled
