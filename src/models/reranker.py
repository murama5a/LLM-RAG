import logging
from typing import Optional

from sentence_transformers import CrossEncoder

from src.core.settings import settings

logger = logging.getLogger(__name__)


def get_reranker() -> Optional[CrossEncoder]:
    try:
        return CrossEncoder(
            model_name_or_path=settings.rerank.model,
            token=settings.hf_token.get_secret_value(),
        )
    except Exception as e:
        logger.error("Failed to initialize cross-encoder: {e}", e)
        return None
