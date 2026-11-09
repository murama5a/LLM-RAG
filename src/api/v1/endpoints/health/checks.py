from importlib.metadata import version
from typing import Optional

import langfuse

from src.api.v1.endpoints.health.schemas import ServiceCheck, ServiceStatus
from src.core.settings import settings 
from src.models.llm_client import get_ollama_model_info
from src.rag.ingestion import get_sources
from src.services.eval_service import EvalService
from src.services.rag_service import RagService


def compute_overall_status(
    services: dict[str, ServiceCheck],
) -> ServiceStatus:
    statuses = {s.status for s in services.values()}
    if ServiceStatus.FAIL in statuses:
        return ServiceStatus.FAIL
    if ServiceStatus.DEGRADED in statuses:
        return ServiceStatus.DEGRADED
    return ServiceStatus.OK

def check_rag_service(service: Optional[RagService]):
    check_result = ServiceCheck(
        type="RagService",
        version="1.0.0",
        status=ServiceStatus.OK,
    )
    
    if service is None:
        check_result.status = ServiceStatus.FAIL
        check_result.description=(
            "error: rag service is not initialized "
            "(LLM/embeddings are unavailable)"
        )
    
    return check_result

def check_vectorstore(rag_service: Optional[RagService]) -> ServiceCheck:
    try:
        faiss_version = version("faiss-cpu")
    except Exception:
        faiss_version = "unknown"
    
    check_result = ServiceCheck(
        type="FAISS",
        version=faiss_version,
        status=ServiceStatus.DEFAULT,
    )

    if rag_service is None:
        check_result.status = ServiceStatus.FAIL
        check_result.description = (
            "error: unable to check index state, "
            "rag service is not initialized" 
        )   
    else:
        index = rag_service.index
        sources_provided = len(get_sources(settings.data_dir))

        if index is None:
            check_result.status = ServiceStatus.FAIL
            check_result.description = (
                "error: index not loaded, "
                "sources required to rebuild the index" 
                if sources_provided == 0
                else "error: index not loaded, rebuild required"
            )   
        elif(sources_provided == 0):
            check_result.status = ServiceStatus.DEGRADED
            check_result.description = "warning: index loaded, " \
                "but sources not found, index rebuild is not available"
        else:
            check_result.status = ServiceStatus.OK
        
        check_result.details = {
            "sources_provided": sources_provided,
            "index_chunks": index.index.ntotal if index is not None else 0
        }
    
    return check_result

def check_observer() -> ServiceCheck:
    observer = langfuse.get_client()

    return ServiceCheck(
        type=type(observer).__name__,
        version=langfuse._version.__version__,
        status=(
            ServiceStatus.OK 
            if observer.auth_check() 
            else ServiceStatus.FAIL
        ),
    )

def check_ollama_model(
    model: str,
) -> ServiceCheck:
    check_result = ServiceCheck(
        type="unknown",
        version="unknown",
        status=ServiceStatus.DEFAULT,
    )

    try:
        response = get_ollama_model_info(model)

        check_result.version = model

        if response is None:
            check_result.description = (
                "warning: model is available, but details are missing"
            )
            check_result.status = ServiceStatus.DEGRADED
        else:
            check_result.type = response["family"]
            check_result.details = response
            check_result.status = ServiceStatus.OK
    except Exception as e:
        check_result.status = ServiceStatus.FAIL
        check_result.description = str(e)

    return check_result

def check_generation_llm(
    rag_service: Optional[RagService],
) -> ServiceCheck:
    if rag_service is None:
        return ServiceCheck(
            type="unknown",
            version="unknown",
            status=ServiceStatus.FAIL,
            description=(
                "error: unable to get generation LLM status, "
                "rag service is not initialized"
            ),
        )
    return check_ollama_model(settings.gen.model)

def check_evaluation_llm(
    eval_service: Optional[EvalService],
) -> ServiceCheck:
    if eval_service is None:
        return ServiceCheck(
            type="unknown",
            version="unknown",
            status=ServiceStatus.FAIL,
            description="error: evaluation LLM is not initialized",
        )
    return check_ollama_model(settings.eval.model)

def check_generation_embeddings(
    rag_service: Optional[RagService],
) -> ServiceCheck:
    if rag_service is None:
        return ServiceCheck(
            type="unknown",
            version="unknown",
            status=ServiceStatus.FAIL,
            description="error: generation embeddings are not initialized",
        )
    return check_ollama_model(settings.gen.embedding_model)

def check_evaluation_embeddings(
    eval_service: Optional[EvalService],
) -> ServiceCheck:
    check_result = ServiceCheck(
        type="unknown",
        version=settings.eval.embedding_model,
        status=ServiceStatus.DEFAULT,
    )

    if eval_service is None:
        check_result.status = ServiceStatus.FAIL
        check_result.description = (
            "error: evaluation embeddings are not initialized"
        )
    else:    
        try:
            model_info = eval_service.eval_embeddings._client

            check_result.type = model_info.__class__.__name__
            check_result.status = ServiceStatus.OK
            check_result.details={
                "embedding_dimension": 
                model_info.get_embedding_dimension(),
                "max_seq_length": model_info.max_seq_length,
                "device": str(model_info.device),
            }
        except Exception as e:
            check_result.status = ServiceStatus.DEGRADED
            check_result.description = (
                f"warning: model is loaded but details are unavailable: {e}"
            )

    return check_result

def check_reranker(rag_service: Optional[RagService]) -> ServiceCheck:
    check_result = ServiceCheck(
        type="unknown",
        version="unknown",
        status=ServiceStatus.DEFAULT,
    )

    if rag_service is None:
        check_result.status = ServiceStatus.FAIL
        check_result.description = "error: rag service is not initialized"
    else:
        check_result.version = settings.rerank.model

        model = rag_service.reranker

        try:
            check_result.type = model.__class__.__name__
            check_result.status = ServiceStatus.OK
            check_result.details={
                "num_labels": model.num_labels,
                "max_length": model.max_seq_length,
                "device": str(model.device),
                "activation_fn": 
                    model.activation_fn.__class__.__name__ 
                    if model.activation_fn 
                    else "None",
                "modalities": (
                    getattr(model, "modalities", None) or ["text"]
                ) 
            }
        except Exception as e:
            check_result.status = ServiceStatus.DEGRADED
            check_result.description = (
                f"warning: model is loaded but details are unavailable: {e}"
            )

    return check_result
