"""
Dual-mode result cache
─────────────────────
• Redis mode  — when REDIS_URL is set in .env
                Shared across all workers, survives restarts.
                TTL enforced by Redis SETEX.

• Memory mode — when REDIS_URL is not set (default for local dev)
                Per-process TTLCache from cachetools.
                Zero extra infrastructure needed.

Callers only use:  get / set / connect / close / size / mode
They never need to know which backend is active.
"""

import asyncio
import hashlib
import json
import logging

from cachetools import TTLCache
from config import get_settings

logger = logging.getLogger(__name__)

# ── Serialisation helpers ─────────────────────────────────────────────────────
# AgentState fields are all plain Python types so JSON is portable and readable.

def _to_json(state) -> str:
    return json.dumps({
        "query":            state.query,
        "max_results":      state.max_results,
        "search_results":   state.search_results,
        "reranked_results": state.reranked_results,
        "answer":           state.answer,
        "search_queries":   state.search_queries,
        "error":            state.error,
    })


def _from_json(raw: str):
    from agent.state import AgentState
    d = json.loads(raw)
    return AgentState(
        query            = d["query"],
        max_results      = d["max_results"],
        search_results   = d["search_results"],
        reranked_results = d["reranked_results"],
        answer           = d["answer"],
        search_queries   = d["search_queries"],
        error            = d["error"],
    )


# ── Cache class ───────────────────────────────────────────────────────────────

class ResultCache:
    """
    Unified cache interface.  Backend is chosen at startup based on whether
    REDIS_URL is configured.  Call `await connect()` in your app lifespan
    before first use.
    """

    def __init__(self) -> None:
        s = get_settings()
        self._ttl       = s.cache_ttl
        self._redis_url = s.redis_url

        # Memory backend (always initialised as safe fallback)
        self._memory: TTLCache = TTLCache(maxsize=s.cache_max_size, ttl=s.cache_ttl)
        self._lock = asyncio.Lock()

        # Redis client — populated in connect() when redis_url is set
        self._redis = None

    # ── Lifecycle ─────────────────────────────────────────────────

    async def connect(self) -> None:
        """
        Open Redis connection if REDIS_URL is configured.
        Call once during app startup (lifespan).
        """
        if not self._redis_url:
            logger.info(
                "cache | mode=memory | ttl=%ds | maxsize=%d",
                self._ttl, self._memory.maxsize,
            )
            return

        try:
            import redis.asyncio as aioredis
            self._redis = aioredis.from_url(self._redis_url, decode_responses=True)
            await self._redis.ping()
            logger.info("cache | mode=redis | url=%s | ttl=%ds", self._redis_url, self._ttl)
        except Exception as e:
            logger.error(
                "cache | Redis connection failed: %s — falling back to memory cache", e
            )
            self._redis = None

    async def close(self) -> None:
        """Close Redis connection on app shutdown."""
        if self._redis:
            await self._redis.aclose()
            logger.info("cache | Redis connection closed")

    # ── Key ───────────────────────────────────────────────────────

    def _key(self, query: str, max_results: int) -> str:
        digest = hashlib.md5(
            f"{query.lower().strip()}:{max_results}".encode()
        ).hexdigest()
        return f"nexus:cache:{digest}"

    # ── Public API ────────────────────────────────────────────────

    async def get(self, query: str, max_results: int):
        """Return cached AgentState or None on miss / expiry."""
        key = self._key(query, max_results)
        try:
            if self._redis:
                raw = await self._redis.get(key)
                if raw:
                    logger.info("cache | HIT (redis) | query=%r", query)
                    return _from_json(raw)
            else:
                entry = self._memory.get(key)
                if entry is not None:
                    logger.info("cache | HIT (memory) | query=%r", query)
                    return entry
        except Exception as e:
            logger.warning("cache.get | error: %s — treating as miss", e)
        return None

    async def set(self, query: str, max_results: int, state) -> None:
        """Store a completed AgentState.  No-op when state carries an error."""
        if state.has_error:
            return
        key = self._key(query, max_results)
        try:
            if self._redis:
                await self._redis.setex(key, self._ttl, _to_json(state))
                logger.info("cache | SET (redis) | query=%r", query)
            else:
                async with self._lock:
                    self._memory[key] = state
                    logger.info(
                        "cache | SET (memory) | query=%r | size=%d",
                        query, len(self._memory),
                    )
        except Exception as e:
            logger.warning("cache.set | error: %s — result not cached", e)

    # ── Introspection ─────────────────────────────────────────────

    @property
    def mode(self) -> str:
        return "redis" if self._redis else "memory"

    @property
    def size(self) -> int:
        """Entry count — only meaningful in memory mode (-1 for Redis)."""
        return len(self._memory) if not self._redis else -1


# Singleton
result_cache = ResultCache()
