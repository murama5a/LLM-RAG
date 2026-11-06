from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from fastapi import APIRouter, Depends

from src.api.v1.endpoints.health.checks import (
    check_evaluation_embeddings,
    check_evaluation_llm,
    check_generation_embeddings,
    check_generation_llm,
    check_observer,
    check_rag_service,
    check_reranker,
    check_vectorstore,
    compute_overall_status, 
)
from src.api.v1.endpoints.health.schemas import (
    HealthResponse, 
)
from src.core.dependencies import (
    get_eval_embeddings,
    get_eval_llm,
    get_gen_embeddings,
    get_rag_service,
)
from src.services.rag_service import RagService

router = APIRouter(tags=["health"])


@router.get(
    "/health", 
    response_model=HealthResponse, 
    response_model_exclude_none=True,
)
def health(
    rag_service: RagService = Depends(get_rag_service),
    eval_llm: ChatOllama = Depends(get_eval_llm),
    eval_embeddings: HuggingFaceEmbeddings = Depends(get_eval_embeddings),
    gen_embeddings: OllamaEmbeddings = Depends(get_gen_embeddings),
):
    services={
        "rag": check_rag_service(rag_service),
        "vectorstore" : check_vectorstore(rag_service),
        "observer": check_observer(),
        "generation_llm": check_generation_llm(rag_service),
        "evaluation_llm": check_evaluation_llm(eval_llm),
        "generation_embeddings": check_generation_embeddings(
            gen_embeddings,
        ),
        "evaluation_embeddings": check_evaluation_embeddings(eval_embeddings),
        "cross_encoder": check_reranker(rag_service),
    }

    return HealthResponse(
        status=compute_overall_status(services),
        version="1.0.0",
        environment="dev",
        services=services,
    ) 
