from typing import Optional

from fastapi import Request
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from src.services.rag_service import RagService


def get_eval_llm(request: Request) -> Optional[ChatOllama]:
    return request.app.state.eval_llm

def get_eval_embeddings(request: Request) -> Optional[HuggingFaceEmbeddings]:
    return request.app.state.eval_embeddings

def get_rag_service(request: Request) -> Optional[RagService]:
    return request.app.state.rag_service

def get_eval_buffer(request: Request) -> Optional[dict[str, dict]]:
    return request.app.state.eval_buffer
