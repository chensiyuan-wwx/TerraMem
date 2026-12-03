"""Bounded worker-local reuse of immutable retrieval encoder weights.

Only constructors used by the five non-Mem0 retrieval methods are wrapped.
History embeddings, retrieval results and Mem0 state never enter this pool.
"""
from collections import OrderedDict
from contextlib import contextmanager


class EncoderPool:
    def __init__(self, max_entries=4):
        if max_entries < 1:
            raise ValueError('Encoder pool must have a positive capacity')
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.loads = self.hits = 0

    def get(self, factory, model, device):
        # Keep None/auto/cpu distinct: the original constructors choose devices.
        key = (factory, model, device)
        if key in self.entries:
            self.hits += 1
            value = self.entries.pop(key)
            self.entries[key] = value
            return value
        value = factory(model, device=device)
        self.loads += 1
        self.entries[key] = value
        while len(self.entries) > self.max_entries:
            self.entries.popitem(last=False)
        return value

    def clear(self):
        self.entries.clear()


@contextmanager
def pooled_encoders(enabled=True):
    pool = EncoderPool()
    originals = []
    if enabled:
        from .memory_methods import common, caption_baselines, hybrid_rag, dualmem, mma

        def text(model_name, device=None):
            return pool.get(common.TextEncoder, model_name, device)

        def visual(model_name_or_path, device='auto'):
            return pool.get(common.SigLIPEncoder, model_name_or_path, device)

        for module in (caption_baselines, hybrid_rag, dualmem, mma):
            for name, wrapper in (('TextEncoder', text), ('SigLIPEncoder', visual)):
                if hasattr(module, name):
                    originals.append((module, name, getattr(module, name)))
                    setattr(module, name, wrapper)
    try:
        yield pool
    finally:
        for module, name, original in originals:
            setattr(module, name, original)
        pool.clear()
