import json
import time
import uuid
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from logging_config import setup_logging
from models import QueryRequest, QueryResponse, SearchResult
from agent.graph import agent_graph
from agent.cache import result_cache
from agent.nodes.embed_node import embed_node
from config import get_settings

# ── Logging — must be first, before any logger is used ───────────────────────
_s = get_settings()
setup_logging(log_format=_s.log_format, log_level=_s.log_level)

logger = logging.getLogger(__name__)

# ── Rate limiter ──────────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)
_RATE_LIMIT = f"{_s.rate_limit_per_minute}/minute"


# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    await result_cache.connect()
    asyncio.create_task(embed_node._get_model())
    logger.info("startup | cache mode=%s | embed model warm-up scheduled", result_cache.mode)
    yield
    await result_cache.close()
    logger.info("shutdown | complete")


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Nexus — Web Search AI Agent",
    description="AI agent that searches the web and synthesizes answers using GPT-4o-mini + Tavily",
    version="2.0.0",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
app.mount("/static", StaticFiles(directory="frontend"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request logging middleware ────────────────────────────────────────────────

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    Assigns a unique request_id to every request and logs:
      - Incoming:  method, path, client IP
      - Outgoing:  status code, latency in ms

    The request_id is returned in the X-Request-Id response header so it can
    be correlated with client-side error reports.
    """
    request_id = str(uuid.uuid4())[:8]          # short 8-char ID is enough
    start      = time.perf_counter()

    logger.info(
        "request start | id=%s | %s %s | ip=%s",
        request_id,
        request.method,
        request.url.path,
        request.client.host if request.client else "unknown",
    )

    response = await call_next(request)

    latency_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "request end | id=%s | status=%d | latency=%.1fms",
        request_id,
        response.status_code,
        latency_ms,
    )

    response.headers["X-Request-Id"] = request_id
    return response


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"status": "ok", "version": "2.0.0"}


@app.get("/health")
async def health():
    s = get_settings()
    cache_info = {"mode": result_cache.mode}
    if result_cache.mode == "memory":
        cache_info["size"] = result_cache.size
    return {
        "status":            "healthy",
        "embed_model_ready": embed_node.is_ready,
        "openai_model":      s.openai_model,
        "cache":             cache_info,
        "rate_limit":        f"{s.rate_limit_per_minute}/minute",
    }


@app.post("/search", response_model=QueryResponse)
@limiter.limit(_RATE_LIMIT)
async def search(request: Request, body: QueryRequest):
    """Full response — waits for complete answer before returning."""
    start = time.perf_counter()
    state = await agent_graph.run(body.query, body.max_results)
    elapsed = (time.perf_counter() - start) * 1000

    if state.has_error:
        logger.error("search | FAILED | query=%r | error=%s", body.query, state.error)
        raise HTTPException(status_code=500, detail=state.error)

    logger.info(
        "search | OK | query=%r | sources=%d | latency=%.1fms",
        body.query, len(state.reranked_results), elapsed,
    )
    return QueryResponse(
        query=state.query,
        answer=state.answer,
        sources=[SearchResult(**r) for r in state.reranked_results],
        search_queries=state.search_queries,
    )


@app.post("/search/stream")
@limiter.limit(_RATE_LIMIT)
async def search_stream(request: Request, body: QueryRequest):
    """Streaming response — sends sources + answer tokens via SSE."""
    start = time.perf_counter()

    async def event_generator():
        try:
            async for chunk in agent_graph.stream(body.query, body.max_results):
                yield f"data: {json.dumps(chunk)}\n\n"
                await asyncio.sleep(0)
        except Exception as e:
            logger.error("search_stream | unhandled error | query=%r | error=%s", body.query, e)
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            logger.info("search_stream | done | query=%r | latency=%.1fms", body.query, elapsed)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
