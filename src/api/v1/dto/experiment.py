from enum import Enum

from pydantic import BaseModel


class RunStatus(str, Enum):
    OK = "running"
    FAIL = "not running"

class ExperimentRequest(BaseModel):
    dataset: str | None
    prompt: str | None = None
    metrics: list[str] | None = None

class ExperimentResponse(BaseModel):
    status: RunStatus
    run_name: str | None
