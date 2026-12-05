import pytest


@pytest.fixture(autouse=True)
def mock_load_reference_map(mocker):
    mocker.patch(
        "src.services.testset.service.load_reference_map",
        return_value={},
    )
