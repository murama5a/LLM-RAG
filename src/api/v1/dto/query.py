from pydantic import BaseModel, ConfigDict, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    prompt: str | None = None
    reasoning: bool | None = None

    model_config = ConfigDict(extra="forbid")


class Source(BaseModel):
    document: str
    page_number: str
    chunk_index: int
    reranker_score: float | None = None
    relative_score: float | None = None
    chunk: str


class QueryResponse(BaseModel):
    request_id: str
    generated_at: str
    answer: str
    sources: list[Source]
