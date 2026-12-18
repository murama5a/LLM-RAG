from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from langfuse import Langfuse, get_client

from src.core.exceptions import ServiceError
from src.core.settings import settings
from src.pipelines.rag.service import RagPipeline
from src.services.evaluation.service import EvaluationService
from src.services.evaluation_buffer.service import EvaluationBufferService
from src.services.experiment.service import ExperimentService
from src.services.generator.service import GeneratorService
from src.services.ingestion.service import IngestionService
from src.services.model_registry.service import ModelRegistryService
from src.services.retrieval.service import RetrievalService
from src.services.testset.service import TestsetService
from src.services.vectorstore.service import VectorstoreService

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    try:
        Langfuse(
            public_key=settings.langfuse_public_key.get_secret_value(),
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
            timeout=settings.langfuse_timeout,
        )

        logger.info("langfuse.initialized", outcome="success")
    except Exception:
        logger.exception(
            "langfuse.initialized",
            outcome="failure",
            reason="exception",
        )

    app.state.evaluation_buffer_service = EvaluationBufferService()
    app.state.model_registry_service = ModelRegistryService()
    app.state.ingestion_service = IngestionService()

    app.state.generator_service = GeneratorService(
        model_registry_service=app.state.model_registry_service,
    )

    app.state.vectorstore_service = VectorstoreService(
        ingestion_service=app.state.ingestion_service,
        model_registry_service=app.state.model_registry_service,
    )

    app.state.testset_service = TestsetService(
        model_registry_service=app.state.model_registry_service,
        vectorstore_service=app.state.vectorstore_service,
    )

    app.state.retrieval_service = RetrievalService(
        vectorstore_service=app.state.vectorstore_service,
        model_registry_service=app.state.model_registry_service,
    )

    app.state.evaluation_service = EvaluationService(
        model_registry_service=app.state.model_registry_service,
    )

    app.state.rag_pipeline = RagPipeline(
        retrieval_service=app.state.retrieval_service,
        generator_service=app.state.generator_service,
        evaluation_service=app.state.evaluation_service,
    )

    app.state.experiment_service = ExperimentService(
        rag_pipeline=app.state.rag_pipeline,
        evaluation_service=app.state.evaluation_service,
        model_registry_service=app.state.model_registry_service,
    )

    try:
        app.state.vectorstore_service.load_index()
    except ServiceError as error:
        logger.warning(
            "index.loaded",
            outcome="failure",
            reason=error.detail,
        )
    except Exception:
        logger.exception(
            "index.loaded",
            outcome="failure",
            reason="exception",
        )

    yield

    app.state.evaluation_buffer_service.clear()

    try:
        get_client().shutdown()
    except Exception:
        logger.exception(
            "langfuse.shutdown",
            outcome="failure",
            reason="exception",
        )
