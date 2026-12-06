import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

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
        logger.warning("Failed to prepare index: %s", error.detail)
    except Exception as error:
        logger.warning("Failed to prepare index: %s", error)

    yield

    app.state.evaluation_buffer_service.clear()
    get_client().shutdown()
