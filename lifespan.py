import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from llm.client import create_eval_llm, create_gen_llm
from rag import (
    get_eval_embeddings,
    get_gen_embeddings, 
    get_or_generate_testset,
    get_reranker, 
    load_documents, 
    prepare_index
)

DOCS_DIR = Path(__file__).resolve().parent / "documents"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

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
    logger.info("Ресурсы успешно инициализированы")

    yield