from unittest.mock import Mock

from src.core.dependencies import get_testset_service
from src.services.model_registry.service import ModelRegistryService
from src.services.testset.service import TestsetService
from src.services.vectorstore.service import VectorstoreService


def test_generate_testset_returns_200(unit_client, mocker):
    mocker.patch(
        "src.services.testset.service.load_reference_map",
        return_value={}
    )

    generate_reference_map_mocker = mocker.patch.object(
        TestsetService,
        "generate_reference_map",
        return_value={"question": "reference"}
    )

    service = TestsetService(
        model_registry_service=Mock(spec=ModelRegistryService),
        vectorstore_service=Mock(spec=VectorstoreService),
    )

    unit_client.app.dependency_overrides[
        get_testset_service
    ] = lambda: service

    testset_name = "definitely_existing_testset_xyz"
    chunks_range = 200
    testset_size = 10

    response = unit_client.post(
        url="/api/v1/testset/generate",
        json={
            "testset_name": testset_name,
            "chunks_range": chunks_range,
            "testset_size": testset_size,
        },
    )

    generate_reference_map_mocker.assert_called_with(
        path=testset_name,
        chunks_range=chunks_range,
        testset_size=testset_size,
    )

    assert response.status_code == 200
    assert response.json()["status"] == "created"
