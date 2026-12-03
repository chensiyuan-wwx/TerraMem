from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class MemoryContext:
    blocks: list[dict[str, Any]] = field(default_factory=list)
    text: str = ""
    images: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


from .memory_methods import (  # noqa: E402
    FullContextMultimodalMethod,
    HybridRAGMethod,
    DualMemMethod,
    MMAMethod,
    Mem0Method,
)

from .memory_methods.caption_baselines import FullContextTextMethod, SemanticRAGMethod

_METHODS = {
    "full_context_text": FullContextTextMethod,
    "semantic_rag_text": SemanticRAGMethod,
    "semantic_rag_multimodal": SemanticRAGMethod,
    "mma_inspired": MMAMethod,
    "full_context_multimodal": FullContextMultimodalMethod,
    "hybrid_rag": HybridRAGMethod,
    "dualmem": DualMemMethod,
    "mem0": Mem0Method,
}


# Kept out of _METHODS: run_suite.py preflight requires exactly the eight baselines there.
_EXTRA_METHODS = {"geomem": ("memory_methods.geomem", "GeoMemMethod"),
                  # analysis only: perfect-retrieval upper bound, and GeoMem with another backbone's image records
                  "oracle_clues": ("memory_methods.oracle_clues", "OracleCluesMethod"),
                  "geomem_foreign_records": ("memory_methods.geomem_foreign_records", "GeoMemForeignRecordsMethod"),
                  "no_memory": ("memory_methods.no_memory", "NoMemoryMethod"),
                  "oracle_structured": ("memory_methods.oracle_structured", "OracleStructuredMethod")}


def build_method(config: dict[str, Any]):
    method_type = str(config.get("type") or config.get("name") or "").strip()
    if method_type in _EXTRA_METHODS:
        import importlib
        module, cls = _EXTRA_METHODS[method_type]
        return getattr(importlib.import_module("." + module, __package__), cls)(config=config)
    if method_type not in _METHODS:
        raise KeyError(f"Unknown memory method: {method_type}. Available: {sorted(_METHODS)}")
    return _METHODS[method_type](config=config)
