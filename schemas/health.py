from pydantic import BaseModel

class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    documents: int
    index_chunks: int