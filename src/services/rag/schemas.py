from pydantic import BaseModel


class Source(BaseModel):
    document: str
    page_number: int
    chunk_index: int
    reranker_score: float | None = None
    relative_score: float | None = None
    chunk: str

class QueryResponse(BaseModel):
    request_id: str
    answer: str
    sources: list[Source]
    