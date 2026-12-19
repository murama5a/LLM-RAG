from datetime import datetime, timezone

import structlog
from fastapi import APIRouter, BackgroundTasks

from src.api.v1.dto.error import ErrorResponse
from src.api.v1.dto.experiment import (
    ExperimentRequest,
    ExperimentResponse,
)
from src.core.dependencies import ExperimentServiceDep
from src.core.exceptions import ServiceError
from src.core.locks import operation_lock
from src.core.settings import settings
from src.utils.formatter import format_datetime

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/eval", tags=["eval"])


@router.post(
    "/experiment",
    responses={
        200: {"model": ExperimentResponse},
        404: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    }
)
def run_experiment(
    background_tasks: BackgroundTasks,
    body: ExperimentRequest,
    experiment_service: ExperimentServiceDep,
):
    if experiment_service is None:
        raise ServiceError(
            503,
            (
                "Experiment service is not ready: "
                "core services are not initialized"
            ),
            "EXPERIMENT_SERVICE_NOT_READY",
        )

    dataset_name = body.dataset or settings.active_testset

    with operation_lock:
        try:
            experiment_data = experiment_service.prepare_experiment_data(
                dataset_name=dataset_name,
                requested_metrics=body.metrics,
                prompt=body.prompt,
                reasoning=body.reasoning,
            )
        except ServiceError:
            raise

    run_name = experiment_data.run_name

    logger.info(
        "experiment.started",
        dataset_name=dataset_name,
        run_name=run_name,
    )

    background_tasks.add_task(
        experiment_service.run_experiment_async,
        dataset=experiment_data.dataset,
        name=dataset_name,
        run_name=run_name,
        task=experiment_data.task,
        evaluators=experiment_data.evaluators,
    )

    return ExperimentResponse(
        status="running",
        started_at=format_datetime(datetime.now(timezone.utc)),
        run_name=experiment_data.run_name,
    )
