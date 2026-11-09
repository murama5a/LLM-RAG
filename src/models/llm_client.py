import logging
from typing import Any, Optional

import ollama
from langchain_ollama import ChatOllama

from src.core.settings import settings

logger = logging.getLogger(__name__)


def is_model_available(model_name: str):
    try:
        local_models = ollama.list()['models']
        downloaded_names = [m['model'] for m in local_models]

        model = model_name.split('/')[-1].lower()
        
        if (model in downloaded_names 
            or f"{model}:latest" in downloaded_names
        ):
            logger.info(f"Model '{model}' is available locally")
            return True
        else:
            logger.info(f"Model '{model}' not found")
            return False
            
    except Exception as e:
        logger.error("%s: %s", model_name, e)
        return False

def get_ollama_model_info(model_name: str) -> Optional[dict[str, Any]]:
    response = ollama.show(model_name)

    if response.details is None:
        logger.warning(
            "Model '%s' has no details in ollama.show()", 
            model_name,
        )
        return {}
    else:
        return response.details.model_dump()

def create_gen_llm() -> Optional[ChatOllama]:
    model = settings.gen.model
    
    if is_model_available(model):
        return ChatOllama(
            model=model,
            temperature=settings.gen.temperature,
            top_p=settings.gen.top_p,
            top_k=settings.gen.top_k,
            keep_alive=settings.gen.keep_alive,
            base_url=settings.ollama_base_url,
        )
    else:
        return None

def create_eval_llm() -> Optional[ChatOllama]:
    model = settings.eval.model
        
    if is_model_available(model):
        return ChatOllama(
            model=settings.eval.model, 
            temperature=settings.eval.temperature, 
            num_ctx=settings.eval.num_ctx, 
            keep_alive=settings.eval.keep_alive,
            base_url=settings.ollama_base_url,
        )
    else:
        return None
