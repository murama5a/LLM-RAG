import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langfuse import Langfuse

from src.core.exceptions import ServiceError
from src.core.settings import settings
from src.evaluation.testset import load_reference_map
from src.models.embeddings import (
    create_eval_embeddings,
    create_gen_embeddings,
)
from src.models.llm_client import create_eval_llm, create_gen_llm
from src.models.reranker import get_reranker
from src.services.eval.experiment.service import ExperimentService
from src.services.eval.run.service import EvalService
from src.services.rag.service import RagService
from src.services.testset.service import TestsetService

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

    gen_llm = create_gen_llm()
    eval_llm = create_eval_llm()

    gen_embeddings = create_gen_embeddings()
    eval_embeddings = create_eval_embeddings()

    reranker = get_reranker()

    app.state.rag_service = None
    app.state.eval_service = None
    app.state.experiment_service = None

    app.state.eval_buffer = None

    if (
        gen_llm is None
        or eval_llm is None
        or gen_embeddings is None
        or eval_embeddings is None
        or reranker is None
    ):
        logger.error("Failed to initialize core dependencies")
    else:
        app.state.rag_service = RagService(
            reranker=reranker,
            gen_llm=gen_llm,
            gen_embeddings=gen_embeddings,
        )

        app.state.eval_service = EvalService(
            eval_llm=eval_llm,
            eval_embeddings=eval_embeddings,
        )

        app.state.experiment_service = ExperimentService(
            rag_service=app.state.rag_service,
            eval_service=app.state.eval_service,
        )

        app.state.eval_buffer = {}

        try:
            app.state.rag_service.prepare_index(
                chunk_size=settings.chunking.chunk_size,
                chunk_overlap=settings.chunking.chunk_overlap,
            )
        except ServiceError as error:
            logger.warning("Failed to prepare index: %s", error.detail)
        except Exception as e:
            logger.warning("Failed to prepare index: %s", e)

        app.state.testset_service = TestsetService(
            gen_llm=gen_llm,
            gen_embeddings=gen_embeddings,
            chunks=app.state.rag_service.chunks
        )

        try:
            app.state.rag_service.reference_map = load_reference_map(
                path=settings.active_testset,
            )
        except Exception as e:
            logger.error("Failed to initialize reference map: %s", e)

    yield
