<p align="center">
  <a href="https://obziv.com">
    <img src="https://raw.githubusercontent.com/INNOVION-LABS/obziv-sdk-python/main/.github/assets/banner.svg" alt="Obziv Python SDK" width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://github.com/INNOVION-LABS/obziv-sdk-python/releases"><img src="https://img.shields.io/github/v/release/INNOVION-LABS/obziv-sdk-python?style=flat-square&color=D8CBB3&labelColor=1E1E1C" alt="Release" /></a>
  <a href="https://github.com/INNOVION-LABS/obziv-sdk-python/actions/workflows/publish.yml"><img src="https://img.shields.io/github/actions/workflow/status/INNOVION-LABS/obziv-sdk-python/publish.yml?style=flat-square&label=CI&labelColor=1E1E1C" alt="CI" /></a>
  <a href="https://docs.obziv.com/sdks/python"><img src="https://img.shields.io/badge/docs-docs.obziv.com-D8CBB3?style=flat-square&labelColor=1E1E1C" alt="Docs" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-48C78E?style=flat-square&labelColor=1E1E1C" alt="MIT License" /></a>
</p>

Official zero-dependency Python SDK for [Obziv](https://obziv.com): distributed tracing, FastAPI / Django / Flask / Celery instrumentation, SQL / Redis / HTTP auto-instrumentation, LLM telemetry (OpenAI, Anthropic, Gemini, LiteLLM, LangChain, Bedrock), structured logging, and source-correlated error tracking.

## Features

- **Distributed Tracing & W3C `traceparent`**: Automatic end-to-end trace propagation across HTTP servers, outbound requests, and background workers.
- **Exact Source Attribution**: Captures caller `file_path:line_number` and local source context (`+/-5` lines) on database, HTTP, and error spans so issues jump straight to the offending line.
- **Automatic PII & Secret Redaction**: Strips passwords, API keys, bearer tokens, cookies, and sensitive query parameters before leaving your service.
- **Non-Blocking Async Batching**: Bounded in-memory queue with background flushing and graceful shutdown so telemetry never slows down user requests.
- **Zero-Config Production Defaults**: Defaults to `https://ingest.obziv.com` and reads `OBZIV_API_KEY`, `OBZIV_SERVICE_NAME`, and `OBZIV_ENVIRONMENT` from environment variables.

## Prerequisites: Get Your API Key

Before installing, you need an Obziv project API key (`OBZIV_API_KEY`):

1. Create a free account at [obziv.com/register](https://obziv.com/register) (or sign in at [obziv.com/login](https://obziv.com/login)).
2. Create a project inside your workspace.
3. Open **Project -> API Keys & Ingestion** and generate an API key (`obz_live_...`).
4. Set `OBZIV_API_KEY` in your environment before starting your app.

## Installation

```bash
# PyPI
pip install obziv

# Or install directly from GitHub v0.1.2 release
pip install "git+https://github.com/INNOVION-LABS/obziv-sdk-python.git@v0.1.2"
```

## Quickstart (FastAPI)

```python
import os
from fastapi import FastAPI
from obziv import ObzivClient, enable_auto_instrumentation, observe
from obziv.contrib.fastapi import ObzivFastAPIMiddleware

obziv = ObzivClient(
    api_key=os.environ["OBZIV_API_KEY"],
    service_name="billing-api",
    environment=os.getenv("OBZIV_ENVIRONMENT", "production"),
)

# Auto-instrument SQLAlchemy, psycopg, sqlite3, asyncpg, Redis, requests, httpx, aiohttp
enable_auto_instrumentation(obziv)

app = FastAPI()
app.add_middleware(ObzivFastAPIMiddleware, client=obziv)


@app.get("/orders/{order_id}")
@observe(name="fetch-order")
async def get_order(order_id: str):
    return {"order_id": order_id, "status": "paid"}
```

## Django, Flask & Celery

```python
# Django (settings.py)
MIDDLEWARE = [
    "obziv.contrib.django.ObzivDjangoMiddleware",
    # ...
]

# Flask
from obziv.contrib.flask import init_flask
init_flask(app, obziv)

# Celery
from obziv.contrib.celery import init_celery
init_celery(obziv)
```

## LLM & AI Agent Telemetry

```python
from openai import OpenAI
from obziv import wrap_openai

client = wrap_openai(OpenAI(), obziv)
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Summarize checkout errors."}],
)
```

Also supports `wrap_anthropic`, `wrap_gemini`, `wrap_bedrock`, `instrument_litellm`, `ObzivCallbackHandler` (LangChain), `ObzivLlamaIndexHandler`, and `ObzivOpenAIAgentsProcessor`.

## Configuration

| Environment Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `OBZIV_API_KEY` | Yes | - | Project API key (`obz_live_...`) from your Obziv dashboard |
| `OBZIV_SERVICE_NAME` | No | App default | Logical service name displayed in Obziv |
| `OBZIV_ENVIRONMENT` | No | `production` | Environment name (`production`, `staging`, `development`) |
| `OBZIV_INGEST_URL` | No | `https://ingest.obziv.com` | Collector endpoint URL |

## Documentation & Support

- Full SDK reference: [docs.obziv.com/sdks/python](https://docs.obziv.com/sdks/python)
- Issues & feature requests: [GitHub Issues](https://github.com/INNOVION-LABS/obziv-sdk-python/issues)
- Security disclosures: `security@obziv.com`

## License

MIT License. See [LICENSE](LICENSE) for details.
