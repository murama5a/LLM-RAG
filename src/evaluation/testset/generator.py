import logging
from pathlib import Path
from typing import Any, cast

import pandas
from langchain_core.documents import Document
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pandas import DataFrame
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.testset import TestsetGenerator, Testset

from src.core.paths import paths
from src.core.settings import settings

logger = logging.getLogger(__name__)


def load_existing_testset(path: str | Path) -> DataFrame | None:
    testset = None
    
    if Path(path).exists():
        logger.info("Loading testset from '%s'", path)
        testset = pandas.read_csv(path, on_bad_lines='skip')

    return testset

def generate_testset(
    generator_llm: ChatOllama, 
    generator_embeddings: OllamaEmbeddings, 
    chunks: list[Document],
    path: str | Path,
) -> DataFrame | None:
    if not chunks:
        logger.warning("No chunks available, skipping testset generation")
        return None

    logger.info("Generating testset...")

    generator = TestsetGenerator(
        llm=LangchainLLMWrapper(generator_llm), 
        embedding_model=LangchainEmbeddingsWrapper(
            generator_embeddings,
        )
    )
        
    testset = cast(
        Testset, 
        generator.generate_with_chunks(chunks=chunks, testset_size=10)
    )

    df = testset.to_pandas()
    df.to_csv(path, index=False)
    
    return df

def get_or_generate_reference_map(
    generator_llm: ChatOllama, 
    generator_embeddings: OllamaEmbeddings, 
    chunks: list[Document],
    path: str = settings.active_testset,
) -> dict[Any, Any]:
    testset_path = paths.data.test_data / path
    
    testset = load_existing_testset(path=testset_path)
    
    if testset is None:
        try:    
            testset = generate_testset(
                generator_llm=generator_llm,
                generator_embeddings=generator_embeddings,
                chunks=chunks,
                path=testset_path,
            )
        except ConnectionError as error:
            logger.warning("Failed to generate testset: %s", str(error))
                
    return dict(
        zip(testset["user_input"], testset["reference"])
        if testset is not None
        else {}
    )
