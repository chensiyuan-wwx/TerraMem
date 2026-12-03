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


# GeoMem (ours) is kept out of _METHODS so the eight baseline registrations stay untouched.
_EXTRA_METHODS = {"geomem": ("memory_methods.geomem", "GeoMemMethod")}


_EXTRA_METHODS.update({"place_profile": ("memory_methods.place_baselines", "PlaceProfileMethod"),
                       "temporal_graph": ("memory_methods.place_baselines", "TemporalGraphMethod"),
                       "retrieve_verify": ("memory_methods.place_baselines", "RetrieveVerifyMethod")})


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
