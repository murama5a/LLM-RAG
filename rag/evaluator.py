from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import pandas
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langfuse import get_client, observe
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
        chunks: list[Document], 
        path: str | Path = "testset.csv"
) -> DataFrame:
    if Path(path).exists():
        logger.info("Загружаю тестовый набор из %s", path)
        return pandas.read_csv(path, on_bad_lines='skip')

    logger.info("Генерирую тестовый набор...")

    testset = generate_testset(
        generator_llm, 
        generator_embeddings, 
        chunks
    )

    df = testset.to_pandas()
    df.to_csv(path, index=False)
    
    return df

@observe(
    as_type="evaluator", 
    capture_input=False, 
    capture_output=False
)
def evaluate_answer(
        evaluator_llm: ChatOllama, 
        evaluator_embeddings: HuggingFaceEmbeddings, 
        eval_data: list[SingleTurnSample]
) -> DataFrame:
    input_data = [
        {
            "judge": evaluator_llm.model,
            "embeddings": evaluator_embeddings.model_name,
            "question": data.user_input,
            "answer": data.response,
            "reference": data.reference
        }
        for data in eval_data
    ]
    
    observer = get_client()
    observer.update_current_span(input=input_data)
    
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

    observer.update_current_span(output={
        "faithfulness": scores["faithfulness"].item(),
        "answer_relevancy":scores["answer_relevancy"].item(),
        "llm_context_precision_with_reference":scores["llm_context_precision_with_reference"].item(),
        "context_recall":scores["context_recall"].item(),
    })

    return scores