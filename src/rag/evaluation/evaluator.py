from typing import cast

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langfuse import get_client, observe
from pandas import DataFrame
from ragas import (
    evaluate,
    EvaluationDataset,
    RunConfig,
    SingleTurnSample,
)
from ragas.evaluation import EvaluationResult
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
    ResponseRelevancy,
)


@observe(
    as_type="evaluator", 
    capture_input=False, 
    capture_output=False,
)
def evaluate_answer(
    evaluator_llm: ChatOllama, 
    evaluator_embeddings: HuggingFaceEmbeddings, 
    eval_data: list[SingleTurnSample],
) -> DataFrame:
    input_data = [
        {
            "judge": evaluator_llm.model,
            "embeddings": evaluator_embeddings.model_name,
            "question": data.user_input,
            "answer": data.response,
            "reference": data.reference,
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
            embeddings=evaluator_embeddings,
        ),
        LLMContextPrecisionWithReference(llm=evaluator_llm),
        LLMContextRecall(llm=evaluator_llm),
    ]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        run_config=RunConfig(
            timeout=600,
            max_workers=2,
        ),
    )

    scores = cast(EvaluationResult, result).to_pandas()
    scores.to_csv("ragas_report.csv", index=False)

    observer.update_current_span(output={
        "faithfulness": scores["faithfulness"].item(),
        "answer_relevancy": scores["answer_relevancy"].item(),
        "llm_context_precision_with_reference": scores[
            "llm_context_precision_with_reference"
        ].item(),
        "context_recall": scores["context_recall"].item(),
    })

    return scores
