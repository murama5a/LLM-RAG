from typing import Optional

from fastapi import Request

from src.services.eval.service import EvalService
from src.services.rag.service import RagService


def get_eval_buffer(request: Request) -> Optional[dict[str, dict]]:
    return request.app.state.eval_buffer

def get_eval_service(request: Request) -> Optional[EvalService]:
    return request.app.state.eval_service

def get_rag_service(request: Request) -> Optional[RagService]:
    return request.app.state.rag_service
