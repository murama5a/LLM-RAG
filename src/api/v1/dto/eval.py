from pydantic import BaseModel, ConfigDict


class EvalRequest(BaseModel):
    request_id: str
    metrics: list[str] | None = None

    model_config = ConfigDict(extra="forbid")
