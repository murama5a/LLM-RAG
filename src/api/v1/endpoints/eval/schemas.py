from datetime import datetime

from pydantic import BaseModel


class EvalRequest(BaseModel):
    request_id: str

class EvalMetrics(BaseModel):
    faithfulness: float
    answer_relevancy: float
    llm_context_precision_with_reference: float
    context_recall: float

class EvalResponse(BaseModel):
    request_id: str
    judge_model: str
    evaluated_at: datetime 
    metrics: EvalMetrics
    