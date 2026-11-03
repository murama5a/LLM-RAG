from fastapi import Request
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder

from src.rag.embeddings import NomicOllamaEmbeddings
from src.services.rag_service import RagService


def get_eval_buffer(request: Request) -> dict[str, dict]:
    return request.app.state.eval_buffer

def get_gen_llm(request: Request) -> ChatOllama:
    return request.app.state.gen_llm

def get_eval_llm(request: Request) -> ChatOllama:
    return request.app.state.eva_llm

def get_gen_embeddings(request: Request) -> NomicOllamaEmbeddings:
    return request.app.state.gen_embeddings

def get_eval_embeddings(request: Request) -> HuggingFaceEmbeddings:
    return request.app.state.eval_embeddings

def get_reference_map(request: Request) -> dict[str, str]:
    return request.app.state.reference_map

def get_reranker(request: Request) -> CrossEncoder:
    return request.app.state.reranker

def get_rag_service(request: Request) -> RagService:
    return request.app.state.rag_service
