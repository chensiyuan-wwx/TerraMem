"""SDPA compatibility for V100: expanded KV heads and FP32 BF16 attention.

Weights and KV cache keep their original dtype. Only this attention operation
uses FP32 when pre-Ampere CUDA cannot run the BF16 memory-efficient kernel.
"""
from types import SimpleNamespace


def expanded_sdpa(module, query, key, value, attention_mask, **kwargs):
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    from transformers.integrations.sdpa_attention import repeat_kv, sdpa_attention_forward

    groups = query.shape[1] // key.shape[1]
    if key.shape[1] * groups != query.shape[1]:
        raise ValueError("Query heads must be divisible by KV heads")
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    output_dtype = query.dtype
    if query.is_cuda and query.dtype == torch.bfloat16 and torch.cuda.get_device_capability(query.device)[0] < 8:
        query, key, value = query.float(), key.float(), value.float()
    if attention_mask is not None and attention_mask.dtype != torch.bool:
        attention_mask = attention_mask.to(query.dtype)
    # HF's SDPA helper would otherwise turn on native GQA again. Its remaining
    # causal/mask/scale handling is reused unmodified with already expanded KV.
    proxy = SimpleNamespace(num_key_value_groups=1, is_causal=getattr(module, "is_causal", True))
    if query.is_cuda:
        # Fail explicitly instead of silently allocating a quadratic math matrix.
        with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.FLASH_ATTENTION]):
            out, weights = sdpa_attention_forward(proxy, query, key, value, attention_mask, **kwargs)
    else:
        out, weights = sdpa_attention_forward(proxy, query, key, value, attention_mask, **kwargs)
    return out.to(output_dtype), weights


def register_expanded_sdpa():
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, ALL_MASK_ATTENTION_FUNCTIONS
    AttentionInterface.register("sdpa_expanded", expanded_sdpa)
    AttentionMaskInterface.register("sdpa_expanded", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
