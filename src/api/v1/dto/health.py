from typing import Any

from pydantic import BaseModel

from src.core.enums import ServiceStatus


class ServiceCheck(BaseModel):
    type: str
    version: str
    status: ServiceStatus
    details: dict[str, Any] | None = None
    description: str | None = None


class ModelCheck(BaseModel):
    model: str
    family: str
    status: ServiceStatus
    details: dict[str, Any] | None = None
    description: str | None = None


class HealthResponse(BaseModel):
    status: ServiceStatus
    version: str
    environment: str
    services: dict[str, ServiceCheck]
