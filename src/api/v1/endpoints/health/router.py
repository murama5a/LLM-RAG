from fastapi import APIRouter, Request

from src.api.v1.endpoints.health.checks import (
    check_evaluation_embeddings,
    check_observer,
    check_ollama_model,
    compute_overall_status, 
    check_rag_service,
    check_reranker,
    check_vectorstore,
)
from src.api.v1.endpoints.health.schemas import (
    HealthResponse, 
)
from src.core.settings import settings

router = APIRouter(tags=["health"])


@router.get(
    "/health", 
    response_model=HealthResponse, 
    response_model_exclude_none=True,
)
def health(request: Request):
    services={
        "rag": check_rag_service(request),
        "vectorstore" : check_vectorstore(request),
        "observer": check_observer(),
        "generation_llm": check_ollama_model(settings.gen.model),
        "evaluation_llm": check_ollama_model(settings.eval.model),
        "generation_embeddings": check_ollama_model(
            settings.gen.embedding_model
        ),
        "evaluation_embeddings": check_evaluation_embeddings(request),
        "cross_encoder": check_reranker(request),
    }

    return HealthResponse(
        status=compute_overall_status(services),
        version="1.0.0",
        environment="dev",
        services=services,
    ) 
