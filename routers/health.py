from importlib.metadata import version

import langfuse
from fastapi import APIRouter, Request

from schemas.health import HealthResponse, ServiceCheck, ServiceStatus 

router = APIRouter(
    tags=["health"]
)


def check_vectorstore(request: Request) -> ServiceCheck:
    index = getattr(request.app.state, "index", None)
    documents = getattr(request.app.state, "documents", [])

    try:
        faiss_version = version("faiss-cpu")
    except Exception:
        faiss_version = "unknown"
    
    index_chunks = index.index.ntotal if index is not None else 0

    return ServiceCheck(
        type=type(index).__name__,
        version=faiss_version,
        status=(
            ServiceStatus.OK 
            if index is not None 
            else ServiceStatus.FAIL
        ),
        details={
            "pages_loaded": len(documents),
            "index_chunks": index_chunks
        }
    )

def check_observer() -> ServiceCheck:
    observer = langfuse.get_client()

    return ServiceCheck(
        type=type(observer).__name__,
        version=langfuse._version.__version__,
        status=(
            ServiceStatus.OK 
            if observer.auth_check() 
            else ServiceStatus.FAIL
        )
    )

@router.get("/health", response_model=HealthResponse, response_model_exclude_none=True)
def health(request: Request):
    return HealthResponse(
        status=ServiceStatus.OK,
        version="1.0.0",
        environment="dev",
        services={
            "vectorstore" : check_vectorstore(request),
            "observer": check_observer()
        }
    ) 