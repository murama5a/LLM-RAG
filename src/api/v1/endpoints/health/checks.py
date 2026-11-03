from importlib.metadata import version

import langfuse
from fastapi import Request

from src.api.v1.endpoints.health.schemas import ServiceCheck, ServiceStatus
from src.core.settings import settings 
from src.rag.ingestion import get_sources


def check_vectorstore(request: Request) -> ServiceCheck:
    index = request.app.state.rag_service.index
    sources_provided = len(get_sources(settings.data_dir))

    try:
        faiss_version = version("faiss-cpu")
    except Exception:
        faiss_version = "unknown"

    check_result = ServiceCheck(
        type="FAISS",
        version=faiss_version,
        status=ServiceStatus.DEFAULT,
    )

    if(index is None):
        check_result.status = ServiceStatus.FAIL
        check_result.description = (
            "Error: index not loaded, sources required to rebuild the index" 
            if(sources_provided == 0)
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
