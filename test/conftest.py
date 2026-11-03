import pytest
from fastapi.testclient import TestClient

from src.core.dependencies import get_eval_buffer, get_reference_map
from src.main import app  


def pytest_collection_modifyitems(items):
    for item in items:
        parts = item.path.parts
        
        adjacent = set(zip(parts, parts[1:]))
        
        if ("test", "unit") in adjacent:
            item.add_marker(pytest.mark.unit)
        elif ("test", "contract") in adjacent:
            item.add_marker(pytest.mark.contract)
        elif ("test", "e2e") in adjacent:
            item.add_marker(pytest.mark.e2e)
            item.add_marker(pytest.mark.slow)
        elif ("test", "integration") in adjacent:
            item.add_marker(pytest.mark.integration)

@pytest.fixture
def integration_client():
    with TestClient(app) as c:
        yield c

@pytest.fixture
def unit_client():
    app.dependency_overrides[get_eval_buffer] = lambda: {}
    app.dependency_overrides[get_reference_map] = lambda: {}

    client = TestClient(app)

    yield client
    
    app.dependency_overrides.clear()