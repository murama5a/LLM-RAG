from typing import Optional
from unittest.mock import Mock

import pytest
from langchain_ollama import OllamaEmbeddings

from src.core.dependencies import (
    get_gen_embeddings,
    get_rag_service,
    get_reference_map,
)


@pytest.fixture
def make_index_mocks(unit_client):
    def _make(
        mock_service: Optional[Mock], 
        service_side_effect: Optional[Exception] = None,
    ):
        mock_embeddings = Mock(spec=OllamaEmbeddings)

        if mock_service is not None and service_side_effect is not None:
            mock_service.prepare_index_and_get_chunks.side_effect = (
                service_side_effect
            )

        unit_client.app.dependency_overrides[
            get_gen_embeddings
        ] = lambda: mock_embeddings

        unit_client.app.dependency_overrides[
            get_rag_service
        ] = lambda: mock_service

        unit_client.app.dependency_overrides[
            get_reference_map
        ] = lambda: {}
        
        return mock_service
    
    yield _make
