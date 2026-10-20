from langchain_ollama import ChatOllama
from config.settings import settings

def create_gen_llm() -> ChatOllama:
    return ChatOllama(
        model=settings.model_name,
        temperature=settings.temperature,
        top_p=settings.top_p,
        top_k=settings.top_k,
        keep_alive=settings.keep_alive,
        base_url=settings.ollama_base_url
    )

def create_eval_llm(model: str = "qwen2.5:14b") -> ChatOllama:
    return ChatOllama(
        model=model, 
        temperature=0.0, 
        num_ctx=8192, 
        keep_alive=0,
        base_url=settings.ollama_base_url
    )