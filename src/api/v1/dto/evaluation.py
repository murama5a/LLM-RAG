from pydantic import BaseModel, ConfigDict


class EvalRequest(BaseModel):
    request_id: str
    metrics: list[str] | None = None

    model_config = ConfigDict(extra="forbid")


class EvalMetrics(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    llm_context_precision_with_reference: float | None = None
    context_recall: float | None = None


class EvalResponse(BaseModel):
    request_id: str
    judge_model: str
    evaluated_at: str
    metrics: EvalMetrics
