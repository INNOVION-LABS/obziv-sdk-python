from .client import ObzivClient
from .decorators import observe
from .openai_patcher import wrap_openai
from .anthropic_patcher import wrap_anthropic
from .gemini_patcher import wrap_gemini
from .logging_handler import ObzivLogHandler

from .contrib.litellm import ObzivLiteLLMLogger, instrument_litellm
from .contrib.llamaindex import ObzivLlamaIndexHandler
from .contrib.bedrock import wrap_bedrock
from .contrib.agents import (
    ObzivOpenAIAgentsProcessor,
    obziv_crewai_step_callback,
    obziv_crewai_task_callback,
    wrap_pydantic_ai,
)

try:
    from .contrib.langchain import ObzivCallbackHandler
except ImportError:
    ObzivCallbackHandler = None


from .auto_instrument import (
    auto_instrument as enable_auto_instrumentation,
    instrument_aiohttp,
    instrument_aiosqlite,
    instrument_asyncpg,
    instrument_django_db,
    instrument_error_logging,
    instrument_httpx,
    instrument_psycopg,
    instrument_pymongo,
    instrument_pymysql,
    instrument_redis,
    instrument_requests,
    instrument_sqlalchemy,
    instrument_urllib3,
    instrument_vector_dbs,
)


def init(
    api_key: str = None,
    base_url: str = None,
    service_name: str = None,
    environment: str = None,
    auto_instrument: bool = True,
    capture_db_queries: bool = True,
    capture_external_http: bool = True,
    capture_errors: bool = True,
    db_min_duration_ms: float = 0.0,
):
    """
    Initialize the Obziv telemetry client.
    By default, automatically instruments installed ORMs, DB drivers (Django ORM,
    SQLAlchemy, SQLModel, psycopg, asyncpg, pymysql, aiosqlite, pymongo, redis),
    vector databases (Qdrant, ChromaDB), outbound HTTP clients (requests, httpx,
    aiohttp, urllib3), and ERROR+ Python logs with zero extra configuration.
    """
    client = ObzivClient(
        api_key=api_key,
        base_url=base_url,
        service_name=service_name,
        environment=environment,
    )
    ObzivClient.set_instance(client)
    if auto_instrument:
        enable_auto_instrumentation(
            capture_db_queries=capture_db_queries,
            capture_external_http=capture_external_http,
            capture_errors=capture_errors,
            db_min_duration_ms=db_min_duration_ms,
        )
    return client


def flush():
    """Flush pending telemetry spans."""
    client = ObzivClient.get_instance()
    if client:
        client.flush()


def record_log(level: str, message: str, **kwargs):
    """Ship a structured log entry to Obziv."""
    client = ObzivClient.get_instance()
    if client:
        client.record_log(level=level, message=message, **kwargs)


def record_metric(name: str, value: float, unit: str = "", metric_type: str = "gauge", attributes=None):
    """Ship a numeric metric sample to Obziv."""
    client = ObzivClient.get_instance()
    if client:
        client.record_metric(name=name, value=value, unit=unit, metric_type=metric_type, attributes=attributes)


try:
    from .contrib.django import ObzivMiddleware as ObzivDjangoMiddleware
except ImportError:
    ObzivDjangoMiddleware = None

try:
    from .contrib.fastapi import ObzivASGIMiddleware, ObzivFastAPIMiddleware
except ImportError:
    ObzivFastAPIMiddleware = None
    ObzivASGIMiddleware = None

try:
    from .contrib.flask import ObzivFlaskMiddleware
except ImportError:
    ObzivFlaskMiddleware = None

try:
    from .contrib.wsgi import ObzivWSGIMiddleware
except ImportError:
    ObzivWSGIMiddleware = None

try:
    from .contrib.celery import init_celery
except ImportError:
    init_celery = None

# Default generic middleware alias
ObzivMiddleware = ObzivFastAPIMiddleware or ObzivDjangoMiddleware or ObzivFlaskMiddleware

__all__ = [
    "init",
    "observe",
    "wrap_openai",
    "wrap_anthropic",
    "wrap_gemini",
    "wrap_bedrock",
    "wrap_pydantic_ai",
    "instrument_litellm",
    "ObzivLiteLLMLogger",
    "ObzivLlamaIndexHandler",
    "ObzivOpenAIAgentsProcessor",
    "obziv_crewai_step_callback",
    "obziv_crewai_task_callback",
    "ObzivLogHandler",
    "record_log",
    "record_metric",
    "ObzivCallbackHandler",
    "flush",
    "ObzivClient",
    "ObzivMiddleware",
    "ObzivASGIMiddleware",
    "ObzivFastAPIMiddleware",
    "ObzivFlaskMiddleware",
    "ObzivWSGIMiddleware",
    "ObzivDjangoMiddleware",
    "init_celery",
]
