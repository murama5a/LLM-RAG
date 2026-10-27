from pydantic import BaseModel

class ErrorResponse(BaseModel):
    detail: str
    code: str | None = None
    request_id: str | None = None