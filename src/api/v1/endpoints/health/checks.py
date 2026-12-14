from dataclasses import asdict

import langfuse

from src.api.v1.dto.health import ServiceCheck
from src.core.enums import ServiceStatus
from src.services.ingestion.service import IngestionService
from src.services.model_registry.service import ModelRegistryService
from src.services.vectorstore.service import VectorstoreService


def compute_overall_status(
    services: dict[str, ServiceCheck],
) -> ServiceStatus:
    statuses = {s.status for s in services.values()}

    if ServiceStatus.FAIL in statuses:
        return ServiceStatus.FAIL
    if ServiceStatus.DEGRADED in statuses:
        return ServiceStatus.DEGRADED

    return ServiceStatus.OK


def check_ingestion_service(service: IngestionService):
    service_info = service.info()

    return ServiceCheck(
        type="service",
        version="1.0.0",
        status=ServiceStatus.OK,
        details={
            k: v for k, v
            in asdict(service_info).items()
            if v is not None
        }
    )


def check_model_registry_service(service: ModelRegistryService):
    check_result = ServiceCheck(
        type="service",
        version="1.0.0",
        status=ServiceStatus.OK,
    )

    service_info = service.info()
    check_result.details = {}
    error_message = "unable to fetch data"

    for model_type, model_info in asdict(service_info).items():
        if model_info is None:
            check_result.details[model_type] = error_message
        else:
            check_result.details[model_type] = model_info

    if error_message in check_result.details.values():
        check_result.status = ServiceStatus.DEGRADED

    return check_result


def check_vectorstore(
    vectorstore_service: VectorstoreService,
    ingestion_service: IngestionService,
) -> ServiceCheck:
    service_info = vectorstore_service.info()

    check_result = ServiceCheck(
        type=service_info.type,
        version=service_info.version,
        status=ServiceStatus.FAIL,
    )

    if not service_info.index_exists:
        check_result.description = (
            "unable to check index state, index not exists"
        )
    else:
        sources_provided = ingestion_service.info().total_available

        if not service_info.index_is_loaded:
            check_result.description = (
                "index not loaded, "
                "sources required to rebuild the index"
                if sources_provided == 0
                else "index not loaded, rebuild required"
            )
        elif sources_provided == 0:
            check_result.status = ServiceStatus.DEGRADED
            check_result.description = (
                "warning: index loaded, "
                "but sources not found, index rebuild is not available"
            )
        else:
            check_result.status = ServiceStatus.OK

        check_result.details = {
            "index_chunks": service_info.total_chunks
        }

    return check_result


def check_observer() -> ServiceCheck:
    observer = langfuse.get_client()

    try:
        is_healthy = observer.auth_check()
    except Exception:
        is_healthy = False

    return ServiceCheck(
        type=type(observer).__name__,
        version=langfuse._version.__version__,
        status=(
            ServiceStatus.OK
            if is_healthy
            else ServiceStatus.FAIL
        ),
    )
