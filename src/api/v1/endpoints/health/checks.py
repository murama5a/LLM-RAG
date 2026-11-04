from importlib.metadata import version

import langfuse
from fastapi import Request

from src.api.v1.endpoints.health.schemas import ServiceCheck, ServiceStatus
from src.core.settings import settings 
from src.llm.client import get_ollama_model_info
from src.rag.ingestion import get_sources


def compute_overall_status(
    services: dict[str, ServiceCheck],
) -> ServiceStatus:
    statuses = {s.status for s in services.values()}
    if ServiceStatus.FAIL in statuses:
        return ServiceStatus.FAIL
    if ServiceStatus.DEGRADED in statuses:
        return ServiceStatus.DEGRADED
    return ServiceStatus.OK

def check_rag_service(request):
    service = request.app.state.rag_service

    return ServiceCheck(
        type="RagService",
        version="1.0.0",
        status=ServiceStatus.OK 
        if service is not None 
        else ServiceStatus.FAIL,
        description=None 
        if service 
        else "RagService not initialized (LLM/embeddings unavailable)",
    )

def check_vectorstore(request: Request) -> ServiceCheck:
    rag_service = request.app.state.rag_service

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
            "Error: unable to check index state, RagService is unavailable" 
    )   
    else:
        index = rag_service.index
        sources_provided = len(get_sources(settings.data_dir))

        if index is None:
            check_result.status = ServiceStatus.FAIL
            check_result.description = (
                "Error: index not loaded, "
                "sources required to rebuild the index" 
                if sources_provided == 0
                else "Error: index not loaded, rebuild required"
            )   
        elif(sources_provided == 0):
            check_result.status = ServiceStatus.DEGRADED
            check_result.description = "Warning: index loaded, " \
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

def check_ollama_model(model: str) -> ServiceCheck:
    check_result = ServiceCheck(
        type="unknown",
        version=model,
        status=ServiceStatus.DEFAULT,
    )
    
    try:
        response = get_ollama_model_info(model)

        if response:
            check_result.type = response["family"]
            check_result.details = response
            check_result.status = ServiceStatus.OK
        else:
            check_result.description = "Model is available, but details are missing"
            check_result.status = ServiceStatus.DEGRADED
        
    except Exception as e:
        check_result.status = ServiceStatus.FAIL
        check_result.description = str(e)

    return check_result

def check_evaluation_embeddings(request: Request) -> ServiceCheck:
    check_result = ServiceCheck(
        type="unknown",
        version=settings.eval.embedding_model,
        status=ServiceStatus.DEFAULT,
    )

    model = request.app.state.eval_embeddings

    if model:
        model_info = model._client

        check_result.type = model_info.__class__.__name__
        check_result.status = ServiceStatus.OK
        check_result.details={
            "embedding_dimension": 
            model_info.get_sentence_embedding_dimension(),
            "max_seq_length": model_info.max_seq_length,
            "device": str(model_info.device),
        }
    else:
        check_result.status = ServiceStatus.FAIL
        check_result.description = "error: model not initialized"
    return check_result

def check_reranker(request: Request) -> ServiceCheck:
    check_result = ServiceCheck(
        type="unknown",
        version=settings.rerank.model,
        status=ServiceStatus.DEFAULT,
    )
    
    model = request.app.state.reranker

    if model:
        try:
            check_result.type = model.__class__.__name__
            check_result.status = ServiceStatus.OK
            check_result.details={
                "num_labels": model.num_labels,
                "max_length": model.max_length,
                "device": str(model.device),
                "activation_fn": 
                    model.activation_fn.__class__.__name__ 
                    if model.activation_fn 
                    else "None",
                "modalities": (
                    getattr(model, "modalities", None) or ["text"],
                ) 
            }
        except Exception as e:
            check_result.status = ServiceStatus.DEGRADED
            check_result.description = (
                f"Model loaded but details unavailable: {e}"
            )
    else:
        check_result.status = ServiceStatus.FAIL
        check_result.description = "error: cross-encoder not initialized"
    return check_result
