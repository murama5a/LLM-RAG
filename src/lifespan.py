import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langfuse import Langfuse

from src.core.exceptions import ServiceError
from src.core.settings import settings
from src.llm.client import create_eval_llm, create_gen_llm
from src.rag.embeddings import get_eval_embeddings, get_gen_embeddings
from src.rag.evaluation import get_or_generate_reference_map
from src.rag.reranking import get_reranker
from src.services.rag_service import RagService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    try:
        Langfuse(
            public_key=settings.langfuse_public_key.get_secret_value(),
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
            timeout=settings.langfuse_timeout,
        )
    except Exception as e:
        logger.error("Failed to initialize Langfuse: %s", e)

    app.state.gen_llm = create_gen_llm()
    app.state.eva_llm = create_eval_llm()

    app.state.gen_embeddings = get_gen_embeddings()
    app.state.eval_embeddings = get_eval_embeddings()

    app.state.reranker = get_reranker()

    app.state.eval_buffer = {}

    app.state.rag_service = RagService(
        app.state.reranker,
        app.state.gen_llm
    )

    chunks = []

    try:
        chunks = (
            app.state.rag_service.prepare_index_and_get_chunks(
                app.state.gen_embeddings
            )
        )
    except ServiceError as error:
        logger.warning("Failed to prepare index: %s", error.detail)

    app.state.reference_map = get_or_generate_reference_map(
        app.state.gen_llm, 
        app.state.gen_embeddings, 
        chunks,
    )

    yield
    