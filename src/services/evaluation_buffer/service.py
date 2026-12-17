from cachetools import TTLCache
from collections.abc import Callable
import threading
import time
from typing import Any, Optional


class EvaluationBufferService:

    def __init__(
        self,
        maxsize: int = 1000,
        ttl: int = 3600,
        timer: Callable[[], float] = time.monotonic,
    ):
        self._cache: TTLCache = TTLCache(
            maxsize=maxsize, 
            ttl=ttl, 
            timer=timer,
        )
        self._lock = threading.RLock()

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            return self._cache.get(key)

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._cache[key] = value

    def delete(self, key: str) -> None:
        with self._lock:
            self._cache.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
