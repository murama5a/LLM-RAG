from dataclasses import dataclass


@dataclass
class EvalData:
    scores: dict[str, float]
    trace_id: str
