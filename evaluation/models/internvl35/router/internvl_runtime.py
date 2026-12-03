"""Execution-only GPU settings; never mutate experiment/cache identity configs."""
from __future__ import annotations

import os


def resolve_runtime(config, free_gib, total_gib, environ=None):
    env = os.environ if environ is None else environ
    profile = env.get('INTERNVL_RUNTIME_PROFILE', 'auto')
    if profile not in ('legacy', 'gpu-resident', 'auto', 'b200', 'rtx96'):
        raise ValueError('Unknown INTERNVL_RUNTIME_PROFILE')
    fraction = float(env.get('INTERNVL_GPU_MEMORY_FRACTION',
                            {'rtx96':'0.90'}.get(profile,'1')))
    if not 0 < fraction <= 1:
        raise ValueError('INTERNVL_GPU_MEMORY_FRACTION must be in (0, 1]')
    budget_gib = total_gib * fraction
    free_gib = min(free_gib, budget_gib)
    if profile == 'b200' and total_gib < 160:
        raise RuntimeError('The b200 profile requires a GPU with at least 160 GiB physical VRAM')
    if profile == 'rtx96' and total_gib < 80:
        raise RuntimeError('The rtx96 profile requires at least 80 GiB physical VRAM')
    resident = profile in ('gpu-resident', 'b200', 'rtx96') or (profile == 'auto' and free_gib >= 48)
    if resident and free_gib < 48:
        raise RuntimeError(f'gpu-resident needs at least 48 GiB FREE before model loading; found {free_gib:.1f}')
    values = dict(
        requested_profile=profile, gpu_resident=resident,
        free_gib_before_load=round(free_gib, 2), total_gib=round(total_gib, 2),
        allocator_fraction=fraction, allocator_budget_gib=round(budget_gib, 2),
        attention_query_chunk_size=int(config.get('attention_query_chunk_size', 128)),
        mlp_token_chunk_size=int(config.get('mlp_token_chunk_size', 256)),
        cuda_cleanup_every=int(config.get('cuda_cleanup_every', 1)),
        vision_cache_mib=512, vision_cache_device='cpu', fused_prefill=False, native_prefix_cache=False, fused_gqa=False,
    )
    if resident:
        # Bounded fallback chunks, with ample space left for full-length KV.
        values.update(attention_query_chunk_size=1024 if free_gib < 100 else 2048,
                      mlp_token_chunk_size=2048 if free_gib < 100 else 4096,
                      cuda_cleanup_every=64,
                      vision_cache_mib=2048 if free_gib < 100 else 4096,
                      vision_cache_device='cuda', fused_prefill=True, fused_gqa=True)
    if profile == 'b200':
        values.update(attention_query_chunk_size=2048, mlp_token_chunk_size=4096,
                      vision_cache_mib=4096, cuda_cleanup_every=128, native_prefix_cache=True)
    if profile == 'rtx96':
        values.update(attention_query_chunk_size=2048, mlp_token_chunk_size=4096,
                      vision_cache_mib=4096, cuda_cleanup_every=64, native_prefix_cache=True)
    if 'INTERNVL_PREFIX_CACHE' in env:
        if env['INTERNVL_PREFIX_CACHE'] not in ('0','1'):
            raise ValueError('INTERNVL_PREFIX_CACHE must be 0 or 1')
        values['native_prefix_cache'] = env['INTERNVL_PREFIX_CACHE'] == '1'
    if 'INTERNVL_FUSED_GQA' in env:
        if env['INTERNVL_FUSED_GQA'] not in ('0','1'):
            raise ValueError('INTERNVL_FUSED_GQA must be 0 or 1')
        values['fused_gqa'] = env['INTERNVL_FUSED_GQA'] == '1'
    for suffix, key in [('ATTENTION_CHUNK', 'attention_query_chunk_size'),
                        ('MLP_CHUNK', 'mlp_token_chunk_size'),
                        ('CLEANUP_EVERY', 'cuda_cleanup_every'),
                        ('VISION_CACHE_MIB', 'vision_cache_mib')]:
        if 'INTERNVL_' + suffix in env:
            values[key] = int(env['INTERNVL_' + suffix])
        if values[key] < (1 if suffix in ('ATTENTION_CHUNK', 'MLP_CHUNK') else 0):
            raise ValueError(f'Invalid INTERNVL_{suffix}')
    return values
