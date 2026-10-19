from contextlib import asynccontextmanager
from collections.abc import AsyncGenerator
from fastapi import FastAPI
from pathlib import Path
from llm.client import create_gen_llm, create_eval_llm
from rag import (
    load_documents, 
    get_gen_embeddings, 
    get_eval_embeddings,
    get_reranker, 
    prepare_index,
    get_or_generate_testset
)

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "documents"

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    app.state.gen_llm = create_gen_llm()
    app.state.eva_llm = create_eval_llm()

    app.state.gen_embeddings = get_gen_embeddings()
    app.state.eval_embeddings = get_eval_embeddings()

    app.state.documents = load_documents(DOCS_DIR)

    chunks, index = prepare_index(
        app.state.documents, 
        app.state.gen_embeddings
    )
    app.state.chunks = chunks
    app.state.index = index

    app.state.testset = get_or_generate_testset(
        app.state.gen_llm, 
        app.state.gen_embeddings, 
        app.state.chunks
    )

    app.state.reranker = get_reranker()
    print("Ресурсы успешно инициализированы")

    yield