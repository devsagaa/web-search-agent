from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=10)


class SearchResult(BaseModel):
    title: str
    url: str
    content: str
    score: float = 0.0


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources: list[SearchResult]
    search_queries: list[str]


class StreamEvent(BaseModel):
    type: str   # "status" | "sources" | "answer_chunk" | "done" | "error"
    content: str | list = ""
