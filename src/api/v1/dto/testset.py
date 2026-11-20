from pydantic import BaseModel


class TestsetGenerateRequest(BaseModel):
    testset_name: str
    batch_size: int | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    chunks_range: int | None = None
    testset_size: int | None = None


class TestsetGenerateResponse(BaseModel):
    status: str
    created_at: str
