from src.api.v1.dto.evaluation import EvalMetrics


def build_metrics(scores: dict[str, float]) -> EvalMetrics:
    metrics = EvalMetrics()

    for key, value in scores.items():
        if hasattr(metrics, key):
            setattr(metrics, key, round(value, 4))

    return metrics
