from src.api.v1.endpoints.health.schemas import ServiceStatus, ServiceCheck


UNHEALTHY_SERVICE = ServiceCheck(
    type="unhealthy_service", 
    version="unhealthy_version", 
    status=ServiceStatus.FAIL,
)

DEGRADED_SERVICE = ServiceCheck(
    type="degraded_service", 
    version="degraded_version", 
    status=ServiceStatus.DEGRADED,
)

HEALTHY_SERVICE = ServiceCheck(
    type="healthy_service", 
    version="healthy_version", 
    status=ServiceStatus.OK,
)

PARAMS_OVERALL_STATUS = [
    ({"a": UNHEALTHY_SERVICE}, ServiceStatus.FAIL),
    ({"a": DEGRADED_SERVICE}, ServiceStatus.DEGRADED),
    ({"a": HEALTHY_SERVICE}, ServiceStatus.OK),
    ({"a": HEALTHY_SERVICE, "b": DEGRADED_SERVICE}, ServiceStatus.DEGRADED),
    ({"a": HEALTHY_SERVICE, "b": UNHEALTHY_SERVICE}, ServiceStatus.FAIL),
    ({"a": DEGRADED_SERVICE, "b": UNHEALTHY_SERVICE}, ServiceStatus.FAIL),
]

IDS_OVERALL_STATUS = [
    "single_unhealthy",
    "single_degraded",
    "single_healthy",
    "healthy_and_degraded",
    "healthy_and_unhealthy",
    "degraded_and_unhealthy",
]

PARAMS_VECTORSTORE_INDEX_IS_NOT_LOADED = [
    (
        [(1,2), (3,4)], 
        ServiceStatus.FAIL, 
        "error: index not loaded, rebuild required",
    ),
    (
        [], 
        ServiceStatus.FAIL,
        (
            "error: index not loaded, "
            "sources required to rebuild the index"
        ),
    ),
]

PARAMS_VECTORSTORE_INDEX_IS_LOADED = [
    (
        [(1,2), (3,4)], 
        ServiceStatus.OK, 
        None,
    ),
    (
        [], 
        ServiceStatus.DEGRADED,
        (
            "warning: index loaded, but sources not found, "
            "index rebuild is not available"
        ),
    ),
]

PARAMS_CHECK_OLLAMA_MODEL = [
    (
        None, 
        ServiceStatus.DEGRADED, 
        "warning: model is available, but details are missing",
    ),
    (
        {"family": "some_value"}, 
        ServiceStatus.OK,
        None,
    ),
]