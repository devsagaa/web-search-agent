import asyncio
import logging
from openai import AsyncOpenAI
from agent.state import AgentState
from config import get_settings

logger = logging.getLogger(__name__)

_SYSTEM = (
    "You are a search query optimizer. Convert the user's question into the "
    "most effective web search query. Return ONLY the search query — "
    "no explanation, no quotes, no trailing punctuation."
)

_EXAMPLES = (
    "Examples:\n"
    "Q: What are the latest AI breakthroughs in 2025? → AI breakthroughs 2025\n"
    "Q: How does Python's GIL affect multithreading? → Python GIL multithreading impact\n"
    "Q: Best practices for securing a FastAPI app? → FastAPI security best practices"
)


class QueryNode:
    """
    Node 0: Rewrites the raw user question into a tighter web search query
    using GPT-4o-mini. Falls back to the original query on any failure so the
    pipeline always continues.
    """

    def __init__(self) -> None:
        s = get_settings()
        self._client = AsyncOpenAI(api_key=s.openai_api_key)
        self._timeout = s.query_expansion_timeout

    async def run(self, state: AgentState) -> AgentState:
        if state.has_error:
            return state

        try:
            response = await asyncio.wait_for(
                self._client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": f"{_SYSTEM}\n\n{_EXAMPLES}"},
                        {"role": "user",   "content": f"Q: {state.query}"},
                    ],
                    temperature=0.0,
                    max_completion_tokens=60,
                ),
                timeout=self._timeout,
            )
            expanded = (
                response.choices[0].message.content
                .strip().strip('"').strip("'")
            )
            if expanded:
                state.search_queries = [expanded]
                logger.info(
                    "query_node | original=%r → expanded=%r",
                    state.query, expanded,
                )
                return state

        except asyncio.TimeoutError:
            logger.warning("query_node | timed out after %.1fs — using original", self._timeout)
        except Exception as e:
            logger.warning("query_node | expansion failed: %s — using original", e)

        # Fallback: use raw query as-is
        state.search_queries = [state.query]
        return state


# Singleton
query_node = QueryNode()
