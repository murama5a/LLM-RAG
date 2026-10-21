from fastapi import Request
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from sentence_transformers import CrossEncoder


def get_index(request: Request) -> FAISS:
    return request.app.state.index

def get_reranker(request: Request) -> CrossEncoder:
    return request.app.state.reranker

def get_gen_llm(request: Request) -> ChatOllama:
    return request.app.state.gen_llm