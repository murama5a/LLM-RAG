from datetime import datetime

from pydantic import BaseModel, model_serializer

class EvalMetrics(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    llm_context_precision_with_reference: float | None = None
    context_recall: float | None = None

    @model_serializer
    def ser_model(self) -> dict[str, float]:
        return {k: v for k, v in self.__dict__.items() if v is not None}

class EvalResponse(BaseModel):
    request_id: str
    judge_model: str
    evaluated_at: datetime 
    metrics: EvalMetrics
    