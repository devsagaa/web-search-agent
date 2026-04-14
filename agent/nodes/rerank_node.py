from urllib.parse import urlparse
from agent.state import AgentState
import logging

logger = logging.getLogger(__name__)

MIN_SCORE = 0.3
MIN_CONTENT_LENGTH = 50
MAX_RESULTS = 5


def _get_domain(url: str) -> str:
    """Safely extract domain from a URL."""
    try:
        return urlparse(url).netloc
    except Exception:
        return url


def _filter_low_quality(results: list[dict]) -> list[dict]:
    """Remove results with low relevance score or near-empty content."""
    return [
        r for r in results
        if r.get("score", 0) >= MIN_SCORE
        and len(r.get("content", "")) >= MIN_CONTENT_LENGTH
    ]


def _deduplicate_by_domain(results: list[dict]) -> list[dict]:
    """Keep only the highest-scoring result per domain."""
    seen: dict[str, dict] = {}
    for r in results:
        domain = _get_domain(r["url"])
        if domain not in seen or r["score"] > seen[domain]["score"]:
            seen[domain] = r
    return list(seen.values())


def _sort_by_score(results: list[dict]) -> list[dict]:
    """Sort results by relevance score descending."""
    return sorted(results, key=lambda x: x["score"], reverse=True)


async def rerank_node(state: AgentState) -> AgentState:
    """
    Node 2: Cleans up raw search results before passing to answer_node.

    Pipeline:
        filter low quality → deduplicate by domain → sort → cap at MAX_RESULTS
    """
    if state.has_error:
        return state

    logger.debug("rerank_node | raw results=%d", len(state.search_results))

    results = _filter_low_quality(state.search_results)
    results = _deduplicate_by_domain(results)
    results = _sort_by_score(results)
    results = results[:MAX_RESULTS]

    logger.debug("rerank_node | after rerank=%d", len(results))

    if not results:
        state.error = "All search results were filtered as low quality."
        return state

    state.reranked_results = results
    return state
