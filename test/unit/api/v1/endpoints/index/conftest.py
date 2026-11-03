from unittest.mock import Mock

import pytest

from src.core.dependencies import get_rag_service


@pytest.fixture
def make_index_mocks(unit_client):
    def _make(service_side_effect=None):
        mock_service = Mock()
        mock_embeddings = Mock()
        
        if service_side_effect:
            mock_service.prepare_index_and_get_chunks.side_effect = (
                service_side_effect
            )
        
        unit_client.app.state.gen_embeddings = mock_embeddings
        unit_client.app.state.rag_service = mock_service
        unit_client.app.dependency_overrides[
            get_rag_service
        ] = lambda: mock_service
        
        return mock_service
    
    yield _make
