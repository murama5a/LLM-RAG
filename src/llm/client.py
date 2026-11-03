from langchain_ollama import ChatOllama

from src.core.settings import settings


def create_gen_llm() -> ChatOllama:
    return ChatOllama(
        model=settings.gen.model,
        temperature=settings.gen.temperature,
        top_p=settings.gen.top_p,
        top_k=settings.gen.top_k,
        keep_alive=settings.gen.keep_alive,
        base_url=settings.ollama_base_url,
    )

def create_eval_llm() -> ChatOllama:
    return ChatOllama(
        model=settings.eval.model, 
        temperature=settings.eval.temperature, 
        num_ctx=settings.eval.num_ctx, 
        keep_alive=settings.eval.keep_alive,
        base_url=settings.ollama_base_url,
    )
