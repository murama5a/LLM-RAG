from langchain_classic.embeddings.fake import FakeEmbeddings
from langchain_classic.llms.fake import FakeListLLM
from langchain_core.documents import Document
from ragas import SingleTurnSample
from ragas.testset import Testset, TestsetSample

from src.core.paths import paths
from src.services.ingestion.schemas import IngestionData
from src.services.ingestion.service import IngestionService
from src.services.model_registry.service import ModelRegistryService
from src.services.testset.service import TestsetService
from src.services.vectorstore.service import VectorstoreService


def test_generate_testset(mocker, tmp_path):
    mocker.patch.object(paths.service, "vectorstore", tmp_path / "faiss")
    mocker.patch.object(paths.cache, "ragas", tmp_path / "ragas_cache")
    mocker.patch.object(paths.data, "test_data", tmp_path)

    mocker.patch.object(
        ModelRegistryService,
        "_get_available_ollama_models",
        return_value=[]
    )

    mocker.patch.object(
        ModelRegistryService,
        "generation_llm",
        new_callable=mocker.PropertyMock,
        return_value=FakeListLLM(responses=["answer"])
    )

    mocker.patch.object(
        ModelRegistryService,
        "generation_embeddings",
        new_callable=mocker.PropertyMock,
        return_value=FakeEmbeddings(size=128)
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
        return_value=ingestion_data
    )

    model_registry = ModelRegistryService()

    vectorstore = VectorstoreService(
        ingestion_service=IngestionService(),
        model_registry_service=model_registry,
    )

    vectorstore.build_index(chunk_size=1000, chunk_overlap=200)

    sample = SingleTurnSample(
        user_input="question",
        response="answer",
        reference="reference",
    )

    testset = Testset(samples=[
        TestsetSample(
            eval_sample=sample,
            synthesizer_name="manual",
        )
    ])

    mocker.patch.object(
        TestsetService,
        "_run_generator",
        return_value=testset
    )

    service = TestsetService(
        model_registry_service=model_registry,
        vectorstore_service=vectorstore,
    )

    testset_name = "integration_testset_xyz.csv"

    service.generate_reference_map(
        path=testset_name,
        chunks_range=2,
        testset_size=3,
    )

    assert service.reference_map == {sample.user_input: sample.reference}
    assert (tmp_path / testset_name).exists()
