import logging

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from lifespan import lifespan
from routers import eval, health, index, query
from schemas.error import ErrorResponse

app = FastAPI(lifespan=lifespan)

app.include_router(eval.router)
app.include_router(health.router)
app.include_router(index.router)
app.include_router(query.router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logging.getLogger(__name__).exception(
        msg="An error occurred: ",
        exc_info=exc)

    response = ErrorResponse(
        detail=str(exc),
        code="INTERNAL_ERROR"
    ).model_dump(),
    
    return JSONResponse(
        status_code=500,
        content=jsonable_encoder(response, exclude_none=True)
    )