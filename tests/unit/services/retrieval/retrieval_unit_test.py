import pytest
import numpy
from unittest.mock import Mock

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores.base import VectorStoreRetriever
from langfuse import Langfuse
from sentence_transformers import CrossEncoder

from src.services.model_registry.service import ModelRegistryService
from src.services.retrieval.service import RetrievalService
from src.services.vectorstore.service import VectorstoreService


def test_retrieve_top_k_results_retrieves_chunks(mocker):
    langfuse_mock = Mock(spec=Langfuse)

    mocker.patch(
        "src.services.retrieval.service.get_client",
        return_value=langfuse_mock
    )

    chunks = [
        Document(page_content="content_a"),
        Document(page_content="content_b"),
    ]

    retriever_mock = Mock(spec=VectorStoreRetriever)
    retriever_mock.invoke.return_value = chunks

    index_mock = Mock(spec=FAISS)
    index_mock.as_retriever.return_value = retriever_mock

    vectorstore_mock = Mock(spec=VectorstoreService)
    vectorstore_mock.index = index_mock

    service = RetrievalService(
        vectorstore_service=vectorstore_mock,
        model_registry_service=Mock(spec=ModelRegistryService),
    )

    result = service._retrieve_top_k_results(
        query="question",
        k_retrieved=len(chunks),
    )

    assert result is chunks


@pytest.mark.parametrize(
    "scores, sorted_content, max_reranker_score, max_relative_score",
    [
        ([0.1, 0.5, 0.2], ["content_b", "content_c"], 0.5, 1.0),
        ([0.0, 0.0, 0.0], ["content_a", "content_b"], 0.0, float("nan")),
    ],
    ids=[
        "scores_greater_than_zero",
        "zero_scores",
    ]
)
def test_rerank_chunks_returns_chunks_with_scores(
    scores,
    sorted_content,
    max_reranker_score,
    max_relative_score,
):
    reranker_mock = Mock(spec=CrossEncoder)
    reranker_mock.predict.return_value = numpy.array(scores)

    model_registry_mock = Mock(spec=ModelRegistryService)
    model_registry_mock.reranker = reranker_mock

    service = RetrievalService(
        vectorstore_service=Mock(spec=VectorstoreService),
        model_registry_service=model_registry_mock,
    )

    top_k = 2

    result = service._rerank_chunks(
        query="query",
        chunks=[
            Document(page_content="content_a"),
            Document(page_content="content_b"),
            Document(page_content="content_c"),
        ],
        top_k_reranked=top_k,
    )

    assert len(result) == top_k
    assert [chunk.page_content for chunk in result] == sorted_content

    assert result[0].metadata.get("reranker_score") == pytest.approx(
        max_reranker_score
    )
    assert result[0].metadata.get("relative_score") == pytest.approx(
        max_relative_score, nan_ok=True
    )
