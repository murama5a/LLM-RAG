from pathlib import Path
from llm.client import create_gen_llm, create_eval_llm
from ragas import SingleTurnSample 
from rag import (
    load_documents, 
    get_gen_embeddings, 
    get_eval_embeddings, 
    prepare_index, 
    retrieve_contexts, 
    generate_answer, 
    get_or_generate_testset, 
    evaluate_answer
)

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "documents"

gen_llm = create_gen_llm()
eva_llm = create_eval_llm()

gen_embeddings = get_gen_embeddings()
eval_embeddings = get_eval_embeddings()

documents = load_documents(DOCS_DIR)
chunks, index = prepare_index(documents, gen_embeddings)
testset = get_or_generate_testset(gen_llm, gen_embeddings, chunks)

eval_data: list[SingleTurnSample] = []

for _, row in testset.iterrows():
    user_input = row["user_input"]
    print(user_input)
    
    sorted_results, retrieved_contexts = retrieve_contexts(index, user_input)
    tokens = []

    for token in generate_answer(gen_llm, user_input, sorted_results):
        print(token, end="", flush=True)
        tokens.append(token)
    print()
    
    response = "".join(tokens)

    eval_data.append(SingleTurnSample(
        user_input=user_input, 
        response=response, 
        retrieved_contexts=retrieved_contexts, 
        reference=row["reference"]
    ))

evaluate_answer(eva_llm, eval_embeddings, eval_data)