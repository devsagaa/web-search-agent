from dataclasses import dataclass, field


@dataclass
class AgentState:
    """
    Single shared object that flows through every node in the agent graph.
    Each node reads from it and writes back to it.
    """
    # --- Inputs ---
    query: str = ""
    max_results: int = 5

    # --- Intermediate ---
    search_results: list[dict] = field(default_factory=list)
    reranked_results: list[dict] = field(default_factory=list)

    # --- Outputs ---
    answer: str = ""
    search_queries: list[str] = field(default_factory=list)
    error: str = ""

    @property
    def has_error(self) -> bool:
        return bool(self.error)

    @property
    def has_results(self) -> bool:
        return len(self.reranked_results) > 0
