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
    QuestionOnlyMethod,
    FullContextMultimodalMethod,
    HybridRAGMethod,
    DualMemMethod,
    VMemMethod,
    SimpleMemVMethod,
    MMAMethod,
    Mem0Method,
    GraphitiMethod,
    HippoRAG2Method,
    FullContextTextMethod,
    SemanticRAGMethod,
)

_METHODS = {
    "full_context_text": FullContextTextMethod,
    "semantic_rag_text": SemanticRAGMethod,
    "semantic_rag_multimodal": SemanticRAGMethod,
    "question_only": QuestionOnlyMethod,
    "full_context_multimodal": FullContextMultimodalMethod,
    "hybrid_rag": HybridRAGMethod,
    "dualmem": DualMemMethod,
    "vmem": VMemMethod,
    "simplemem_v": SimpleMemVMethod,
    "mma": MMAMethod,
    "mma_inspired": MMAMethod,
    "mem0": Mem0Method,
    "graphiti": GraphitiMethod,
    "hipporag2": HippoRAG2Method,
}


# Kept out of _METHODS: run_suite.py preflight requires exactly the eight baselines there.
_EXTRA_METHODS = {"geomem": ("memory_methods.geomem", "GeoMemMethod")}


def build_method(config: dict[str, Any]):
    method_type = str(config.get("type") or config.get("name") or "").strip()
    if method_type in _EXTRA_METHODS:
        import importlib
        module, cls = _EXTRA_METHODS[method_type]
        return getattr(importlib.import_module("." + module, __package__), cls)(config=config)
    if method_type not in _METHODS:
        raise KeyError(f"Unknown memory method: {method_type}. Available: {sorted(_METHODS)}")
    from .memory_methods.persistent_retrieval import enable_persistent_store
    return enable_persistent_store(_METHODS[method_type](config=config))
