import pytest

from pandas import DataFrame

from src.core.exceptions import NotFoundError
from src.core.paths import paths
from src.services.testset.utils import build_reference_map, load_reference_map


def test_build_reference_map_returns_reference_map():
    testset = DataFrame(
        {
            "user_input": ["first_input", "second_input"],
            "reference": ["first_reference", "second_reference"],
        }
    )

    reference_map = build_reference_map(testset=testset)

    assert reference_map == {
        "first_input": "first_reference",
        "second_input": "second_reference",
    }


def test_load_reference_map_testset_not_found_raises_service_error(
    mocker,
    tmp_path,
):
    mocker.patch.object(paths.data, "test_data", tmp_path)

    testset_name = "definitely_not_existing_testset_xyz"

    with pytest.raises(NotFoundError) as error:
        load_reference_map(file_name=testset_name)

    assert error.value.status_code == 404
    assert error.value.detail == f"testset not found: {testset_name}"
    assert error.value.code == "TESTSET_NOT_FOUND"


def test_load_reference_map_returns_reference_map(mocker, tmp_path):
    mocker.patch.object(paths.data, "test_data", tmp_path)

    user_input = "test_input"
    user_reference = "test_reference"
    testset_name = "definitely_existing_testset_xyz.csv"

    (tmp_path / testset_name).write_text(
        f"user_input,reference\n{user_input},{user_reference}",
        encoding="utf-8",
    )

    reference_map = load_reference_map(testset_name)

    assert reference_map.get(user_input) == user_reference
