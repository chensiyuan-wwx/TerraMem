from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseVLMRouter(ABC):
    def __init__(self, config: dict[str, Any]):
        self.config = config

    @abstractmethod
    def generate(
        self,
        question: str,
        memory_text: str = '',
        image_paths: list[str] | None = None,
        options=None,
        memory_blocks: list[dict[str, Any]] | None = None,
    ) -> str:
        raise NotImplementedError
