from dataclasses import dataclass

from langchain_community.vectorstores import FAISS

from src.services.ingestion.schemas import IngestionData


@dataclass
class VectorstoreInfo:
    type: str
    version: str
    index_exists: bool
    index_is_loaded: bool
    total_chunks: int


@dataclass
class VectorstoreData:
    index: FAISS
    ingestion_data: IngestionData
