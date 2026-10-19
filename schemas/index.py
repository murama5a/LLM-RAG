from pydantic import BaseModel, Field

class IndexRebuildResponse(BaseModel):
    status: str
    total_chunks: int