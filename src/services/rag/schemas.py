from dataclasses import dataclass

from langchain_core.documents import Document


@dataclass
class RagData:
    request_id: str
    answer: str
    contexts: list[str]
    docs: list[Document]
