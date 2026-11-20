from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, Depends

from src.api.v1.dto.error import ErrorResponse
from src.api.v1.dto.eval import (
    ExperimentRequest,
    ExperimentResponse,
    RunStatus,
)
from src.core.dependencies import get_experiment_service
from src.core.exceptions import ServiceError
from src.core.settings import settings
from src.models.llm_client import create_gen_llm
from src.services.eval.experiment.service import ExperimentService
from src.utils.formatting import format_datetime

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
    experiment_service: ExperimentService = Depends(get_experiment_service),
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

    try:
        experiment_data = experiment_service.prepare_experiment_data(
            dataset_name=dataset_name,
            requested_metrics=body.metrics,
            prompt=body.prompt,
            reasoning=body.reasoning,
        )
    except ServiceError:
        raise

    background_tasks.add_task(
        experiment_data.dataset.run_experiment,
        name=dataset_name,
        run_name=experiment_data.run_name,
        task=experiment_data.task,
        evaluators=experiment_data.evaluators,
    )
    return ExperimentResponse(
        status=RunStatus.OK,
        started_at=format_datetime(datetime.now(timezone.utc)),
        run_name=experiment_data.run_name,
    )
