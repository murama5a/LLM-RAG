from fastapi import APIRouter

from .eval import eval_router
from .health import health_router
from .index import index_router
from .query import query_router

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(eval_router)
api_router.include_router(health_router)
api_router.include_router(index_router)
api_router.include_router(query_router)
