from pydantic import BaseModel, ConfigDict, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    prompt: str | None = None

    model_config = ConfigDict(extra="forbid")
