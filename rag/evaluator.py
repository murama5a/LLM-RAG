from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import pandas
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from pandas import DataFrame
from ragas import (
    evaluate,
    EvaluationDataset,
    RunConfig,
    SingleTurnSample
)
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.evaluation import EvaluationResult
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy
)
from ragas.testset import TestsetGenerator, Testset

logger = logging.getLogger(__name__)


def generate_testset(
        generator_llm: ChatOllama, 
        generator_embeddings: OllamaEmbeddings, 
        chunks: list[Document]
) -> Testset:
    generator = TestsetGenerator(
        llm=LangchainLLMWrapper(generator_llm), 
        embedding_model=LangchainEmbeddingsWrapper(
            generator_embeddings
        )
    )
    
    return cast(
        Testset, 
        generator.generate_with_chunks(chunks, testset_size=10)
    )

def get_or_generate_testset(
        generator_llm: ChatOllama, 
        generator_embeddings: OllamaEmbeddings, 
        docs: list[Document], 
        path: str | Path = "testset.csv"
) -> DataFrame:
    if Path(path).exists():
        logger.info("Загружаю тестовый набор из %s", path)
        return pandas.read_csv(path, on_bad_lines='skip')

    logger.info("Генерирую тестовый набор...")

    testset = generate_testset(
        generator_llm, 
        generator_embeddings, 
        docs
    )

    df = testset.to_pandas()
    df.to_csv(path, index=False)
    return df

def evaluate_answer(
        evaluator_llm: ChatOllama, 
        evaluator_embeddings: HuggingFaceEmbeddings, 
        eval_data: list[SingleTurnSample]
) -> None:
    dataset = EvaluationDataset(samples=list(eval_data))

    metrics = [
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(
            llm=evaluator_llm, 
            embeddings=evaluator_embeddings
        ),
        LLMContextPrecisionWithReference(llm=evaluator_llm),
        LLMContextRecall(llm=evaluator_llm),
    ]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        run_config=RunConfig(
            timeout=600,
            max_workers=2
        )
    )
    
    scores = cast(EvaluationResult, result).to_pandas()
    scores.to_csv("ragas_report.csv", index=False)
    
    print(scores.mean(numeric_only=True))