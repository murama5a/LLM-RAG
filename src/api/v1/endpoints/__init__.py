from fastapi import APIRouter

from src.api.v1.endpoints.evaluation import evaluation_router
from src.api.v1.endpoints.experiment import experiment_router
from src.api.v1.endpoints.health import health_router
from src.api.v1.endpoints.index import index_router
from src.api.v1.endpoints.testset import testset_router
from src.api.v1.endpoints.query import query_router

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(evaluation_router)
api_router.include_router(experiment_router)
api_router.include_router(health_router)
api_router.include_router(index_router)
api_router.include_router(testset_router)
api_router.include_router(query_router)
