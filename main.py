from fastapi import FastAPI

from lifespan import lifespan
from routers import eval, health, index, query

app = FastAPI(lifespan=lifespan)

app.include_router(eval.router)
app.include_router(health.router)
app.include_router(index.router)
app.include_router(query.router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)