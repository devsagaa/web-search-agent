from tavily import AsyncTavilyClient
from config import get_settings


class TavilyTool:
    """
    Thin wrapper around the Tavily async client.
    Only responsible for making the search call and
    returning clean, normalized results.
    """

    def __init__(self):
        self._client = AsyncTavilyClient(api_key=get_settings().tavily_api_key)

    async def search(self, query: str, max_results: int) -> list[dict]:
        response = await self._client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            include_answer=False,
            include_raw_content=False,
        )
        return [
            {
                "title":   r.get("title", ""),
                "url":     r.get("url", ""),
                "content": r.get("content", ""),
                "score":   r.get("score", 0.0),
            }
            for r in response.get("results", [])
        ]


# Singleton instance
tavily_tool = TavilyTool()
