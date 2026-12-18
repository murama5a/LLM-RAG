from typing import Any

import structlog
from pandas import DataFrame, read_csv

from src.core.exceptions import NotFoundError
from src.core.paths import paths

logger = structlog.get_logger(__name__)


def build_reference_map(testset: DataFrame) -> dict[Any, Any]:
    return dict(zip(testset["user_input"], testset["reference"]))


def load_reference_map(file_name: str) -> dict[Any, Any]:
    testset_path = (paths.data.test_data / file_name).with_suffix('.csv')

    if not testset_path.exists():
        raise NotFoundError(
            detail=f"testset not found: {file_name}",
            code="TESTSET_NOT_FOUND"
        )

    logger.info("testset.loaded", file_name=file_name, outcome="success")

    testset = read_csv(testset_path, on_bad_lines='skip')

    return build_reference_map(testset=testset)
