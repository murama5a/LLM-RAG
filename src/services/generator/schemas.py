from dataclasses import dataclass

from langchain_core.messages import AIMessage


@dataclass
class GenerationData:
    response: AIMessage
    prompt_ms: int
    generation_ms: int
    total_ms: int
