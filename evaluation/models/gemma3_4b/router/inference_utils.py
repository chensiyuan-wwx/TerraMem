import gc
import types


def assert_cuda_resident(model):
    """Reject CPU/disk/meta weights and Accelerate offload hooks."""
    bad = [n for n, p in model.named_parameters() if p.device.type != 'cuda']
    for name, module in model.named_modules():
        hook = getattr(module, '_hf_hook', None)
        hooks = [hook] + list(getattr(hook, 'hooks', []))
        if any(getattr(h, 'offload', False) for h in hooks):
            bad.append(name + ':offload_hook')
    for name, device in getattr(model, 'hf_device_map', {}).items():
        if str(device) not in ('0', 'cuda', 'cuda:0'):
            bad.append(name + ':' + str(device))
    if bad:
        raise RuntimeError('CPU/disk offload is forbidden: ' + ', '.join(bad[:12]))

def _chunked_mlp(module, hidden_states):
    """Token-independent MLP, bounded intermediate activation allocation."""
    size = module._memory_mlp_chunk_size
    if hidden_states.shape[-2] <= size:
        return module._memory_original_forward(hidden_states)
    if module.training or __import__('torch').is_grad_enabled():
        raise RuntimeError('Chunked MLP is inference-only')
    import torch
    result = torch.empty_like(hidden_states)
    for start in range(0, hidden_states.shape[-2], size):
        end = min(start + size, hidden_states.shape[-2])
        result[..., start:end, :] = module._memory_original_forward(hidden_states[..., start:end, :])
    return result

def check_gpu_headroom(config):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('The production profile requires CUDA')
    free, total = torch.cuda.mem_get_info(0)
    required = float(config.get('minimum_free_gpu_gib', 29))
    if free / 2**30 < required:
        raise RuntimeError(f'GPU has {free/2**30:.2f}/{total/2**30:.2f} GiB free; '
            f'need at least {required:.1f} GiB before loading LLaVA. '
            'Wait for the other GPU inference process to finish; do not run concurrently.')

def _single_request_mask(**kwargs):
    """Causality is applied per query chunk, avoiding a quadratic full mask."""
    mask = kwargs.get('attention_mask')
    if mask is not None and (mask.ndim != 2 or not bool(mask.all())):
        raise ValueError('LLaVA chunked attention supports one unpadded request only')
    return None

def _chunked_attention(module, query, key, value, attention_mask, dropout=0.0,
                       scaling=None, **kwargs):
    import torch
    from transformers.integrations.sdpa_attention import repeat_kv
    if query.shape[0] != 1 or attention_mask is not None or dropout:
        raise ValueError('Only single unpadded inference requests are supported')
    groups = query.shape[1] // key.shape[1]
    qlen, klen = query.shape[-2], key.shape[-2]
    if getattr(module.config,'memory_fused_sdpa',False) and (qlen==klen or qlen==1):
        # Native GQA avoids allocating repeated K/V heads. SDPA chooses a supported kernel.
        output=torch.nn.functional.scaled_dot_product_attention(query,key,value,
            attn_mask=None,dropout_p=0.0,is_causal=qlen==klen and qlen>1,
            scale=scaling,enable_gqa=groups>1)
        return output.transpose(1,2).contiguous(),None
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    size = int(getattr(module.config, 'memory_query_chunk_size', 128))
    out = []
    kpos = torch.arange(klen, device=query.device)
    for start in range(0, qlen, size):
        end = min(start + size, qlen)
        qpos = torch.arange(klen - qlen + start, klen - qlen + end, device=query.device)
        mask = (qpos[:, None] >= kpos[None, :])[None, None, :, :]
        out.append(torch.nn.functional.scaled_dot_product_attention(
            query[:, :, start:end], key, value, attn_mask=mask,
            dropout_p=0.0, is_causal=False, scale=scaling))
    return torch.cat(out, dim=2).transpose(1, 2).contiguous(), None

class InferenceMixin:

    def _prepare_prefix(self, ids, image_identity):
            """Discard stale caches before allocating image features or embeddings."""
            current = ids.detach().cpu()
            common = 0
            if self._prefix_cache is not None and self._prefix_images == image_identity:
                n = min(current.shape[1], self._prefix_ids.shape[1])
                differences = (current[0, :n] != self._prefix_ids[0, :n]).nonzero()
                common = int(differences[0]) if len(differences) else n
                common = min(common, current.shape[1] - 1)
            if common:
                self._prefix_cache.crop(common)
            else:
                self._prefix_cache = self._prefix_ids = self._prefix_images = None
            return common

    def _check_request_budget(self, tokens, new_tokens, common):
            import torch
            if not self.config.get('runtime_reserve_gib'):
                return
            cfg = self._model.config.text_config
            # FP16 KV, all layers; conservative 2x incremental KV allowance for cat.
            bytes_per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads) * 2
            incremental_kv = max(0, tokens + new_tokens - common) * bytes_per_token
            embeds = tokens * cfg.hidden_size * 2
            needed = 2 * incremental_kv + 3 * embeds + float(self.config['runtime_reserve_gib']) * 2**30
            free, _ = torch.cuda.mem_get_info(0)
            if needed > free:
                # mem_get_info excludes our allocator's reusable reserved blocks.
                # Release only unused blocks on admission failure, then remeasure;
                # never count all reserved-minus-allocated as safely allocatable.
                before = free
                torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info(0)
                print(f'GPU budget recheck: free {before/2**30:.2f} -> {free/2**30:.2f} GiB; '
                      f'allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB, '
                      f'reserved={torch.cuda.memory_reserved()/2**30:.2f} GiB', flush=True)
            if needed > free:
                raise RuntimeError(f'Unsafe GPU budget: input={tokens}, output={new_tokens}, '
                    f'reused={common}; need ~{needed/2**30:.2f} GiB free, have {free/2**30:.2f}. '
                    f'allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB, '
                    f'reserved={torch.cuda.memory_reserved()/2**30:.2f} GiB after cache release. '
                    'No CPU offload or context truncation was attempted. '
                    'Check allocator settings and GPU processes; competing jobs are not the only possible cause.')

    def _generate_cached(self, lm, ids, embeds, max_new_tokens, eos, image_identity, embedding_start=0):
            """Single-request greedy decoding; crop all prior question/answer suffixes.
    
            Exact token-prefix matching plus ordered image identity guards reuse.
            Retain only one mutable cache, avoiding a second full GPU KV allocation.
            """
            import torch
            current = ids.detach().cpu()
            common = 0
            if self._prefix_cache is not None and self._prefix_images == image_identity:
                n = min(current.shape[1], self._prefix_ids.shape[1])
                differences = (current[0, :n] != self._prefix_ids[0, :n]).nonzero()
                common = int(differences[0]) if len(differences) else n
                common = min(common, current.shape[1] - 1)
            cache = self._prefix_cache if common else None
            if cache is not None:
                cache.crop(common)
            self._prefix_cache = None
            self._prefix_ids = None
            try:
                if not 0 <= embedding_start <= common or embeds.shape[1] != ids.shape[1] - embedding_start:
                    raise ValueError('Suffix embeddings do not match the reusable input prefix')
                chunk = int(getattr(self,'runtime_config',self.config).get('prefill_chunk_size', 1024))
                for start in range(common, ids.shape[1], chunk):
                    end = min(start + chunk, ids.shape[1])
                    result = lm(inputs_embeds=embeds[:, start-embedding_start:end-embedding_start], past_key_values=cache,
                        attention_mask=torch.ones_like(ids[:, :end]), use_cache=True, logits_to_keep=1)
                    cache = result.past_key_values
                    if end < ids.shape[1]:
                        del result
                generated = []
                for step in range(max_new_tokens):
                    token = result.logits[:, -1].argmax(dim=-1, keepdim=True)
                    generated.append(token)
                    if int(token.item()) == eos or step + 1 == max_new_tokens:
                        break
                    del result
                    result = lm(input_ids=token, past_key_values=cache,
                        attention_mask=torch.ones((1, ids.shape[1] + step + 1), dtype=ids.dtype, device=ids.device),
                        use_cache=True, logits_to_keep=1)
                    cache = result.past_key_values
                # Never retain generated answers as reusable history.
                cache.crop(ids.shape[1])
                self._prefix_cache, self._prefix_ids = cache, current
                self._prefix_images = image_identity
                print(f'Prefix KV: reused {common}/{ids.shape[1]} input tokens', flush=True)
                return torch.cat(generated, dim=1)
            except Exception:
                self._prefix_cache = self._prefix_ids = self._prefix_images = None
                raise
