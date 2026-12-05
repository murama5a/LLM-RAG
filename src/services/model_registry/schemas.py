from dataclasses import dataclass
from typing import Any


@dataclass
class HuggingfaceInfo:
    model: str
    family: str
    embedding_dimension: int | None
    max_seq_length: int | None
    device: str


@dataclass
class OllamaInfo:
    model: str
    family: str
    parameter_size: str
    quantization_level: str


@dataclass
class RerankerInfo:
    model: str
    details: dict[str, Any]


@dataclass
class ModelRegistryInfo:
    generation_llm: OllamaInfo | None
    evaluation_llm: OllamaInfo | None
    generation_embeddings: OllamaInfo | None
    evaluation_embeddings: HuggingfaceInfo | None
    reranker: RerankerInfo | None
