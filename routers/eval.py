from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langfuse import get_client
from ragas import SingleTurnSample

from config.settings import settings
from deps import get_eval_buffer, get_eval_embeddings, get_eval_llm
from rag import evaluate_answer
from schemas.eval import EvalMetrics, EvalRequest, EvalResponse

router = APIRouter(
    prefix="/eval", 
    tags=["eval"]
)

metric_names = [
    "faithfulness",
    "answer_relevancy",
    "llm_context_precision_with_reference",
    "context_recall",
]


@router.post("/run")
def run_eval(
    body: EvalRequest,
    eval_llm: ChatOllama = Depends(get_eval_llm), 
    eval_embeddings: HuggingFaceEmbeddings = Depends(get_eval_embeddings),
    eval_buffer: dict[str, dict] = Depends(get_eval_buffer)
):
    observer = get_client()

    evaluated_data = eval_buffer.get(body.request_id)
    if not evaluated_data:
        return {"error": "request_id not found"}
    else:
        eval_data: list[SingleTurnSample] = []

        eval_data.append(SingleTurnSample(
            user_input=evaluated_data["question"],
            response=evaluated_data["response"],
            retrieved_contexts=evaluated_data["contexts"],
            reference=evaluated_data["reference"]
        ))
        
        scores = evaluate_answer(eval_llm, eval_embeddings, eval_data)

        for metric_name in metric_names:
            if metric_name in scores:
                value = scores[metric_name]
                    
                observer.create_score(
                    name=metric_name,
                    value=float(value.item()),
                    trace_id=evaluated_data["trace_id"],
                    data_type="NUMERIC",
                )

        return EvalResponse(
            request_id=body.request_id,
            judge_model=settings.eval.model,
            evaluated_at=(
                datetime
                .now(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            ),
            metrics=EvalMetrics(
                faithfulness=scores["faithfulness"].item(),
                answer_relevancy=scores["answer_relevancy"].item(),
                llm_context_precision_with_reference=
                    scores["llm_context_precision_with_reference"].item(),
                context_recall=scores["context_recall"].item()
            )
        ) 

    