import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from src.api.v1.endpoints import api_router
from src.api.v1.endpoints.schemas import ErrorResponse
from src.core.exceptions import ServiceError
from src.lifespan import lifespan

app = FastAPI(lifespan=lifespan)

app.include_router(api_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, exc: ServiceError):
    logging.getLogger(__name__).exception(
        msg="An error occurred: ",
        exc_info=exc,
    )

    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            detail=exc.detail, 
            code=exc.code,
        ).model_dump(),
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logging.getLogger(__name__).exception(
        msg="An error occurred: ",
        exc_info=exc,
    )
    
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            detail="Internal server error",
            code="INTERNAL_SERVER_ERROR",
        ).model_dump(),
    )
