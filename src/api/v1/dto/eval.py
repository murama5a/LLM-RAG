from pydantic import BaseModel


class EvalRequest(BaseModel):
    request_id: str
    metrics: list[str] | None = None
