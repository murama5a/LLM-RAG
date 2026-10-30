from pydantic import BaseModel


class IndexRebuildResponse(BaseModel):
    status: str
    total_chunks: int
    