import logging
from pathlib import Path
from typing import Any, cast

import pandas
from langchain_core.documents import Document
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_ollama import ChatOllama
from pandas import DataFrame
from ragas.cache import DiskCacheBackend
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator, Testset

from src.core.exceptions import BadRequestError, NotFoundError
from src.core.paths import paths

logger = logging.getLogger(__name__)


def _build_reference_map(testset: DataFrame) -> dict[Any, Any]:
    return dict(
        zip(testset["user_input"], testset["reference"])
        if testset is not None
        else {}
    )


def _check_testset_path(path: str, exists: bool):
    testset_path = (paths.data.test_data / path).with_suffix('.csv')

    if testset_path.exists() != exists:
        if exists:
            raise NotFoundError(
                detail=f"testset not found: {path}",
                code="TESTSET_NOT_FOUND"
            )
        else:
            raise BadRequestError(
                detail=f"testset already exists: {path}",
                code="TESTSET_NOT_CREATED",
            )
    else:
        return testset_path


def _build_ragas_generator(
    generator_llm: ChatOllama,
    generator_embeddings: CacheBackedEmbeddings,
):
    cache = DiskCacheBackend(cache_dir=str(paths.cache.ragas))

    wrapped_llm = LangchainLLMWrapper(generator_llm, cache=cache)
    wrapped_embedding_model = LangchainEmbeddingsWrapper(
        generator_embeddings,
        cache=cache,
    )

    return TestsetGenerator(
        llm=wrapped_llm,
        embedding_model=wrapped_embedding_model,
    )


def _run_generator(
    generator: TestsetGenerator,
    chunks: list[Document],
    testset_size: int,
) -> Testset:
    try:
        logger.info("Generating testset...")

        testset = cast(
            Testset,
            generator.generate_with_chunks(
                chunks=chunks,
                testset_size=testset_size,
            )
        )
    except Exception as error:
        logger.warning("Failed to generate testset: %s", str(error))

        raise BadRequestError(
            detail="Testset not created, try with another parameters",
            code="TESTSET_NOT_CREATED"
        )

    return testset


def _save_testset(testset: Testset, path: Path) -> dict[Any, Any]:
    dataframe = testset.to_pandas()
    dataframe.to_csv(path_or_buf=path, index=False)

    return _build_reference_map(testset=dataframe)


def load_reference_map(path: str) -> dict[Any, Any]:
    testset_path = _check_testset_path(path=path, exists=True)

    logger.info("Loading testset from '%s'", testset_path)
    testset = pandas.read_csv(testset_path, on_bad_lines='skip')

    return _build_reference_map(testset=testset)


def generate_reference_map(
    generator_llm: ChatOllama,
    generator_embeddings: CacheBackedEmbeddings,
    path: str,
    chunks: list[Document],
    chunks_range: int | None,
    testset_size: int | None,
) -> dict[Any, Any]:
    if not chunks:
        logger.warning("No chunks available, skipping testset generation")
        return {}

    testset_path = _check_testset_path(path=path, exists=False)

    generator = _build_ragas_generator(
        generator_llm=generator_llm,
        generator_embeddings=generator_embeddings,
    )

    testset = _run_generator(
        generator=generator,
        chunks=(
            chunks
            if chunks_range is None
            else chunks[:chunks_range]
        ),
        testset_size=(
            testset_size
            if testset_size is not None
            else 10
        ),
    )

    return _save_testset(testset=testset, path=testset_path)
