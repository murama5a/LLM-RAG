from fastapi import Request

from src.services.eval.experiment.service import ExperimentService
from src.services.eval.run.service import EvalService
from src.services.rag.service import RagService


def get_eval_buffer(request: Request) -> dict[str, dict] | None:
    return request.app.state.eval_buffer

def get_eval_service(request: Request) -> EvalService | None:
    return request.app.state.eval_service

def get_experiment_service(request: Request) -> ExperimentService | None:
    return request.app.state.experiment_service

def get_rag_service(request: Request) -> RagService | None:
    return request.app.state.rag_service
