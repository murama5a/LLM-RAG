import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.api.v1.dto.error import ErrorResponse
from src.api.v1.endpoints import api_router
from src.core.exceptions import ServiceError
from src.lifespan import lifespan
from src.middleware import register_middlewares

app = FastAPI(lifespan=lifespan)
app.include_router(api_router)

register_middlewares(app=app)

logger = structlog.get_logger(__name__)


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, error: ServiceError):
    logger.warning(
        "service_error",
        code=error.code,
        detail=error.detail,
        status_code=error.status_code,
        path=request.url.path,
        method=request.method,
    )

    return JSONResponse(
        status_code=error.status_code,
        content=ErrorResponse(
            detail=error.detail,
            code=error.code,
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, error: Exception):
    logger.exception(
        "unhandled_exception",
        path=request.url.path,
        method=request.method,
    )

    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            detail="Internal server error",
            code="INTERNAL_SERVER_ERROR",
        ).model_dump(),
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
