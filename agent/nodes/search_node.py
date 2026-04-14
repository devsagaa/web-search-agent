import asyncio
import logging
from agent.state import AgentState
from tools.tavily_tool import tavily_tool
from config import get_settings

logger = logging.getLogger(__name__)


async def search_node(state: AgentState) -> AgentState:
    """
    Node 1: Runs a Tavily web search using the last query in state.search_queries
    and merges new results into state.search_results (dedup by URL so iterative
    calls accumulate without duplicates).
    """
    if state.has_error:
        return state

    search_query = state.search_queries[-1] if state.search_queries else state.query
    timeout = get_settings().search_timeout

    logger.info(
        "search_node | query=%r | max_results=%d",
        search_query, state.max_results,
    )

    try:
        results = await asyncio.wait_for(
            tavily_tool.search(search_query, state.max_results),
            timeout=timeout,
        )

        # Merge: skip URLs already present from a prior search round
        existing_urls = {r["url"] for r in state.search_results}
        new_results = [r for r in results if r["url"] not in existing_urls]
        state.search_results.extend(new_results)

        logger.info(
            "search_node | returned=%d | new=%d | total_pool=%d",
            len(results), len(new_results), len(state.search_results),
        )

        if not state.search_results:
            state.error = "No search results found for this query."

    except asyncio.TimeoutError:
        state.error = f"Search timed out after {timeout}s. Please try again."
    except Exception as e:
        state.error = f"Search failed: {e}"

    return state
