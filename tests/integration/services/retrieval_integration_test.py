import numpy
import pytest

from langchain_classic.embeddings.fake import FakeEmbeddings
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from src.core.paths import paths
from src.services.ingestion.schemas import IngestionData
from src.services.ingestion.service import IngestionService
from src.services.model_registry.service import ModelRegistryService
from src.services.retrieval.service import RetrievalService
from src.services.vectorstore.service import VectorstoreService


def test_retrieve_top_k_reranked_chunks_returns_reranked_chunks(
    tmp_path,
    mocker,
):
    def fake_predict(pairs):
        scores = {"content_a": 0.2, "content_b": 0.1, "content_c": 0.5}
        return numpy.array([scores[content] for _, content in pairs])

    mocker.patch.object(paths.service, "vectorstore", tmp_path)

    mocker.patch.object(
        ModelRegistryService,
        "_get_available_ollama_models",
        return_value=[],
    )

    mocker.patch.object(
        ModelRegistryService,
        "generation_embeddings",
        new_callable=mocker.PropertyMock,
        return_value=FakeEmbeddings(size=128),
    )

    max_score = 0.5
    next_max_score = 0.2

    mocker.patch.object(
        CrossEncoder,
        "predict",
        side_effect=fake_predict
    )

    ingestion_data = IngestionData(
        chunks=[
            Document(page_content="content_a"),
            Document(page_content="content_b"),
            Document(page_content="content_c"),
        ],
        sources_info={"file1.pdf": 10},
        failed_sources_info={},
        total_pages=10,
    )

    mocker.patch.object(
        IngestionService,
        "load_and_chunk_sources",
        return_value=ingestion_data,
    )

    model_registry = ModelRegistryService()

    vectorstore = VectorstoreService(
        ingestion_service=IngestionService(),
        model_registry_service=model_registry,
    )

    vectorstore.build_index(chunk_size=1000, chunk_overlap=200)

    service = RetrievalService(
        vectorstore_service=vectorstore,
        model_registry_service=model_registry,
    )

    query = "question"
    k_retrieved = 3
    top_k_reranked = 2

    retrieval_data = service.retrieve_top_k_reranked_chunks(
        query=query,
        k_retrieved=k_retrieved,
        top_k_reranked=top_k_reranked,
    )

    assert isinstance(retrieval_data.retrieval_ms, int)
    assert retrieval_data.retrieval_ms >= 0

    assert isinstance(retrieval_data.reranking_ms, int)
    assert retrieval_data.reranking_ms >= 0

    assert isinstance(retrieval_data.total_ms, int)
    assert retrieval_data.total_ms == (
        retrieval_data.retrieval_ms + retrieval_data.reranking_ms
    )

    docs = retrieval_data.docs

    assert len(docs) == top_k_reranked
    assert [c.page_content for c in docs] == ["content_c", "content_a"]

    assert docs[0].metadata.get("reranker_score") == pytest.approx(
        max_score
    )
    assert docs[0].metadata.get("relative_score") == pytest.approx(1.0)

    assert docs[1].metadata.get("reranker_score") == pytest.approx(
        next_max_score
    )
    assert docs[1].metadata.get("relative_score") == pytest.approx(
        next_max_score / max_score
    )
