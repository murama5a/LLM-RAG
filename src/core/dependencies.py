from typing import Optional

from fastapi import Request
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder

from src.rag.embeddings import NomicOllamaEmbeddings
from src.services.rag_service import RagService


def get_eval_llm(request: Request) -> Optional[ChatOllama]:
    return request.app.state.eval_llm

def get_gen_embeddings(request: Request) -> Optional[NomicOllamaEmbeddings]:
    return request.app.state.gen_embeddings

def get_eval_embeddings(request: Request) -> Optional[HuggingFaceEmbeddings]:
    return request.app.state.eval_embeddings

def get_reranker(request: Request) -> Optional[CrossEncoder]:
    return request.app.state.reranker

def get_rag_service(request: Request) -> Optional[RagService]:
    return request.app.state.rag_service

def get_eval_buffer(request: Request) -> Optional[dict[str, dict]]:
    return request.app.state.eval_buffer

def get_reference_map(request: Request) -> dict[str, str]:
    return request.app.state.reference_map
