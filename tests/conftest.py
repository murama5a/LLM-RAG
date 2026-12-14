import pytest
from fastapi.testclient import TestClient

from src.main import app


def pytest_collection_modifyitems(items):
    for item in items:
        parts = item.path.parts

        adjacent = set(zip(parts, parts[1:]))

        if ("tests", "unit") in adjacent:
            item.add_marker(pytest.mark.unit)
        elif ("tests", "e2e") in adjacent:
            item.add_marker(pytest.mark.e2e)
            item.add_marker(pytest.mark.slow)
        elif ("tests", "integration") in adjacent:
            item.add_marker(pytest.mark.integration)


@pytest.fixture
def integration_client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def unit_client():
    client = TestClient(app)
    yield client


@pytest.fixture(autouse=True)
def clear_overrides():
    app.dependency_overrides.clear()
    yield
    app.dependency_overrides.clear()
