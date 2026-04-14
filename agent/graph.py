import asyncio
import logging
import time
from typing import AsyncGenerator

from agent.state import AgentState
from agent.cache import result_cache
from agent.nodes.query_node import query_node
from agent.nodes.search_node import search_node
from agent.nodes.rerank_node import rerank_node
from agent.nodes.embed_node import embed_node
from agent.nodes.answer_node import answer_node
from config import get_settings

logger = logging.getLogger(__name__)

# Retry search if fewer than this many results survive reranking
_MIN_RESULTS_FOR_RETRY = 2


class AgentGraph:
    """
    Full pipeline:
        query_node → search_node → rerank_node
                   → [retry with original query if < 2 results]
                   → embed_node → answer_node

    Cache: completed states are stored in an in-memory TTL cache.
    Streaming replays a cached result without hitting any external API.

    Timeouts:
    - Overall run() pipeline: settings.request_timeout (default 60 s)
    - Per-node timeouts applied individually in each node
    """

    # ── Shared pipeline ──────────────────────────────────────────

    async def _pipeline(self, state: AgentState) -> AgentState:
        """Run all nodes sequentially, short-circuiting on error."""

        def _t() -> float:
            return time.perf_counter()

        # Step 0: expand query
        t0 = _t()
        state = await query_node.run(state)
        logger.info("node | query_expand | %.0fms | query=%r → %r",
                    (_t() - t0) * 1000, state.query,
                    state.search_queries[-1] if state.search_queries else "")
        if state.has_error:
            return state

        # Step 1: search
        t0 = _t()
        state = await search_node(state)
        logger.info("node | search | %.0fms | results=%d",
                    (_t() - t0) * 1000, len(state.search_results))
        if state.has_error:
            return state

        # Step 2: rerank
        t0 = _t()
        state = await rerank_node(state)
        logger.info("node | rerank | %.0fms | kept=%d",
                    (_t() - t0) * 1000, len(state.reranked_results))
        if state.has_error:
            return state

        # Step 2b: iterative retry — if only 1 result survived, broaden search
        if len(state.reranked_results) < _MIN_RESULTS_FOR_RETRY:
            logger.info("graph | only %d result(s) — retrying with original query",
                        len(state.reranked_results))
            state.search_queries.append(state.query)
            t0 = _t()
            state = await search_node(state)
            logger.info("node | search (retry) | %.0fms | pool=%d",
                        (_t() - t0) * 1000, len(state.search_results))
            if not state.has_error:
                t0 = _t()
                state = await rerank_node(state)
                logger.info("node | rerank (retry) | %.0fms | kept=%d",
                            (_t() - t0) * 1000, len(state.reranked_results))
                if state.has_error:
                    logger.warning("graph | retry rerank failed: %s — continuing with prior results",
                                   state.error)
                    state.error = ""

        if state.has_error:
            return state

        # Step 3: embed
        t0 = _t()
        state = await embed_node.run(state)
        logger.info("node | embed | %.0fms | sources=%d",
                    (_t() - t0) * 1000, len(state.reranked_results))
        if state.has_error:
            return state

        # Step 4: generate answer
        t0 = _t()
        state = await answer_node.run(state)
        logger.info("node | answer | %.0fms | tokens=%d",
                    (_t() - t0) * 1000, len(state.answer.split()))
        return state

    # ── Non-streaming ────────────────────────────────────────────

    async def run(self, query: str, max_results: int = 5) -> AgentState:
        """Return a completed AgentState, served from cache when available."""
        cached = await result_cache.get(query, max_results)
        if cached is not None:
            logger.info("graph.run | cache hit for query=%r", query)
            return cached

        state = AgentState(query=query, max_results=max_results)
        timeout = get_settings().request_timeout

        try:
            state = await asyncio.wait_for(self._pipeline(state), timeout=timeout)
        except asyncio.TimeoutError:
            state.error = f"Request timed out after {timeout}s. Please try again."
            logger.error("graph.run | pipeline timed out | query=%r", query)

        if not state.has_error:
            await result_cache.set(query, max_results, state)

        return state

    # ── Streaming ────────────────────────────────────────────────

    async def stream(
        self, query: str, max_results: int = 5
    ) -> AsyncGenerator[dict, None]:
        """
        Yield SSE-ready dicts. Serves from cache (fast replay) when available.

        Event types: status | sources | answer_chunk | done | error
        """

        # ── Cache hit: replay without calling any external API ───
        cached = await result_cache.get(query, max_results)
        if cached is not None:
            logger.info("graph.stream | cache hit — replaying | query=%r", query)
            yield {"type": "status",  "content": "Searching the web..."}
            yield {"type": "sources", "content": cached.reranked_results}
            yield {"type": "status",  "content": "Generating answer..."}
            for word in cached.answer.split(" "):
                yield {"type": "answer_chunk", "content": word + " "}
                await asyncio.sleep(0)
            yield {"type": "done", "content": ""}
            return

        # ── Live pipeline ────────────────────────────────────────
        state   = AgentState(query=query, max_results=max_results)
        settings = get_settings()

        # Step 0: query expansion
        yield {"type": "status", "content": "Optimizing query..."}
        try:
            state = await asyncio.wait_for(
                query_node.run(state),
                timeout=settings.query_expansion_timeout,
            )
        except asyncio.TimeoutError:
            state.search_queries = [query]
            logger.warning("graph.stream | query expansion timed out — using original")

        if state.has_error:
            yield {"type": "error", "content": state.error}
            return

        # Step 1: search
        yield {"type": "status", "content": "Searching the web..."}
        state = await search_node(state)
        if state.has_error:
            yield {"type": "error", "content": state.error}
            return

        # Step 2: rerank
        state = await rerank_node(state)
        if state.has_error:
            yield {"type": "error", "content": state.error}
            return

        # Step 2b: iterative retry
        if len(state.reranked_results) < _MIN_RESULTS_FOR_RETRY:
            logger.info(
                "graph.stream | only %d result(s) — broadening search",
                len(state.reranked_results),
            )
            yield {"type": "status", "content": "Broadening search..."}
            saved_results = list(state.reranked_results)
            state.search_queries.append(query)
            state = await search_node(state)
            if not state.has_error:
                retry_state = await rerank_node(state)
                if retry_state.has_error:
                    # Retry didn't help; restore what we had
                    logger.warning("graph.stream | retry rerank failed — restoring prior results")
                    state.error        = ""
                    state.reranked_results = saved_results
                else:
                    state = retry_state
            else:
                # Search itself failed; clear error and use what we have
                state.error        = ""
                state.reranked_results = saved_results

        if state.has_error:
            yield {"type": "error", "content": state.error}
            return

        # Step 3: embed
        state = await embed_node.run(state)
        if state.has_error:
            yield {"type": "error", "content": state.error}
            return

        # Emit sources now so the UI can render cards before the answer arrives
        yield {"type": "sources", "content": state.reranked_results}

        # Step 4: stream answer
        yield {"type": "status", "content": "Generating answer..."}
        full_answer = ""

        try:
            async for token in answer_node.stream(state):
                if token.startswith("__ERROR__:"):
                    yield {"type": "error", "content": token.replace("__ERROR__:", "").strip()}
                    return
                full_answer += token
                yield {"type": "answer_chunk", "content": token}
        except Exception as e:
            logger.error("graph.stream | answer_node error: %s", e)
            yield {"type": "error", "content": f"Answer generation failed: {e}"}
            return

        if full_answer:
            state.answer = full_answer
            await result_cache.set(query, max_results, state)
            yield {"type": "done", "content": ""}
        else:
            yield {"type": "error", "content": "Answer stream completed but no tokens received."}


# Singleton
agent_graph = AgentGraph()
