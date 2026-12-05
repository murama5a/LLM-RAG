import logging
from typing import Any

from pandas import DataFrame, read_csv

from src.core.exceptions import NotFoundError
from src.core.paths import paths

logger = logging.getLogger(__name__)


def build_reference_map(testset: DataFrame) -> dict[Any, Any]:
    return dict(zip(testset["user_input"], testset["reference"]))


def load_reference_map(path: str) -> dict[Any, Any]:
    testset_path = (paths.data.test_data / path).with_suffix('.csv')

    if not testset_path.exists():
        raise NotFoundError(
            detail=f"testset not found: {path}",
            code="TESTSET_NOT_FOUND"
        )

    logger.info("Loading testset from '%s'", testset_path)
    testset = read_csv(testset_path, on_bad_lines='skip')

    return build_reference_map(testset=testset)
