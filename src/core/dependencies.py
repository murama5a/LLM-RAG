from typing import Annotated

from fastapi import Depends, Request

from src.services.evaluation_buffer.service import EvaluationBufferService
from src.services.experiment.service import ExperimentService
from src.services.ingestion.service import IngestionService
from src.services.model_registry.service import ModelRegistryService
from src.pipelines.rag.service import RagPipeline
from src.services.testset.service import TestsetService
from src.services.vectorstore.service import VectorstoreService


def get_evaluation_buffer_service(
    request: Request,
) -> EvaluationBufferService:
    return request.app.state.evaluation_buffer_service


def get_experiment_service(request: Request) -> ExperimentService | None:
    return request.app.state.experiment_service


def get_ingestion_service(request: Request) -> IngestionService:
    return request.app.state.ingestion_service


def get_model_registry_service(request: Request) -> ModelRegistryService:
    return request.app.state.model_registry_service


def get_rag_pipeline(request: Request) -> RagPipeline | None:
    return request.app.state.rag_pipeline


def get_testset_service(request: Request) -> TestsetService | None:
    return request.app.state.testset_service


def get_vectorstore_service(request: Request) -> VectorstoreService:
    return request.app.state.vectorstore_service


EvaluationBufferServiceDep = Annotated[
    EvaluationBufferService, Depends(get_evaluation_buffer_service)
]

ExperimentServiceDep = Annotated[
    ExperimentService | None, Depends(get_experiment_service)
]

IngestionServiceDep = Annotated[
    IngestionService, Depends(get_ingestion_service)
]

ModelRegistryServiceDep = Annotated[
    ModelRegistryService, Depends(get_model_registry_service)
]

RagPipelineDep = Annotated[
    RagPipeline | None, Depends(get_rag_pipeline)
]

TestsetServiceDep = Annotated[
    TestsetService, Depends(get_testset_service)
]

VectorstoreServiceDep = Annotated[
    VectorstoreService, Depends(get_vectorstore_service)
]
