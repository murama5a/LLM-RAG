from pathlib import Path

from ragas import evaluate
from ragas import EvaluationDataset
from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)
from ragas.testset import TestsetGenerator
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas import RunConfig

import pandas

def generate_testset(generator_llm, generator_embeddings, chunks):
    generator = TestsetGenerator(
        llm=LangchainLLMWrapper(generator_llm), 
        embedding_model=LangchainEmbeddingsWrapper(generator_embeddings)
    )
    
    return generator.generate_with_chunks(chunks, testset_size=10)

def get_or_generate_testset(generator_llm, generator_embeddings, docs, path="testset.csv"):
    if Path(path).exists():
        print(f"Загружаю тестовый набор из {path}")
        return pandas.read_csv(path, on_bad_lines='skip')
    
    print("Генерирую тестовый набор...")
    testset = generate_testset(generator_llm, generator_embeddings, docs)
    df = testset.to_pandas()
    df.to_csv(path, index=False)
    return df

def evaluate_answer(evaluator_llm, evaluator_embeddings, eval_data):
    dataset = EvaluationDataset.from_list(eval_data)

    metrics = [
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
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

    scores = result.to_pandas()
    scores.to_csv("ragas_report.csv", index=False)
    print(scores.mean(numeric_only=True))