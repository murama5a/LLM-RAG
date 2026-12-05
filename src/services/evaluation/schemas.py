from dataclasses import dataclass


@dataclass
class EvaluationData:
    scores: dict[str, float]
    trace_id: str
