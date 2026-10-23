from enum import Enum
from typing import Any, Optional 

from pydantic import BaseModel


class ServiceStatus(str, Enum):
    OK = "healthy"
    FAIL = "unhealthy"

class ServiceCheck(BaseModel):
    type: str
    version: str
    status: ServiceStatus
    details: Optional[dict[str, Any]] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    status: ServiceStatus
    version: str
    environment: str
    services: dict[str, ServiceCheck]