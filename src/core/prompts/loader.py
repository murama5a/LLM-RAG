import logging
import yaml

from langchain_core.prompts import ChatPromptTemplate

from src.core.exceptions import NotFoundError
from src.core.paths import paths

logger = logging.getLogger(__name__)


def load_prompt(prompt: str) -> ChatPromptTemplate:
    prompt_path = (paths.data.prompts / prompt).with_suffix('.yaml')

    if not prompt_path.exists():
        raise NotFoundError(
            detail=f"Prompt not found: {prompt}",
            code="PROMPT_NOT_FOUND",
        )

    with open(prompt_path, "r", encoding="utf-8") as f:
        prompts = yaml.safe_load(f)

    return ChatPromptTemplate.from_messages(messages=[
        (msg["role"], msg["content"])
        for msg in prompts["messages"]
    ])
