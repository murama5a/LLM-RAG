from dataclasses import dataclass

from langchain_core.documents import Document

from src.api.v1.dto.query import TimingBreakdown
from src.core.enums import ChunkRelevancyIndex


@dataclass
class RagData:
    request_id: str
    answer: str
    contexts: list[str]
    docs: list[Document]
    timings: TimingBreakdown
    chunks_relevancy: ChunkRelevancyIndex
