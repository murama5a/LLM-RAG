from pydantic import BaseModel


class IndexRebuildRequest(BaseModel):
    batch_size: int | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None


class IndexRebuildResponse(BaseModel):
    status: str
    total_chunks: int
    total_pages_loaded: int
    loaded_sources: dict[str, int] | None = None
    skipped_sources: dict[str, str] | None = None
