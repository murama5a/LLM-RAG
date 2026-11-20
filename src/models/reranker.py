import logging

from sentence_transformers import CrossEncoder

from src.core.paths import paths
from src.core.settings import settings

logger = logging.getLogger(__name__)


def get_reranker() -> CrossEncoder | None:
    try:
        return CrossEncoder(
            model_name_or_path=settings.reranking.model,
            cache_folder=str(paths.cache.reranker),
            token=settings.hf_token.get_secret_value(),
        )
    except Exception as e:
        logger.error("Failed to initialize cross-encoder: {e}", e)
        return None
