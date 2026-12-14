from pydantic import BaseModel, ConfigDict, Field

from src.core.enums import ChunkRelevancyIndex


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


class TimingBreakdown(BaseModel):
    retrieval_ms: int = Field(ge=0, default=0)
    reranking_ms: int = Field(ge=0, default=0)
    prompt_ms: int = Field(ge=0, default=0)
    generation_ms: int = Field(ge=0, default=0)
    total_ms: int = Field(ge=0, default=0)


class QueryResponse(BaseModel):
    request_id: str
    answer: str
    generated_at: str
    timings: TimingBreakdown
    chunks_relevancy: ChunkRelevancyIndex
    sources: list[Source]
