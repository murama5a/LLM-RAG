from enum import Enum


class ServiceStatus(str, Enum):
    OK = "healthy"
    DEGRADED = "degraded"
    FAIL = "unhealthy"


class ChunkRelevancyIndex(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
