from pydantic import BaseModel


class TestsetGenerateRequest(BaseModel):
    testset_name: str
    chunks_range: int | None = None
    testset_size: int | None = None


class TestsetGenerateResponse(BaseModel):
    status: str
    created_at: str
    testset_name: str
