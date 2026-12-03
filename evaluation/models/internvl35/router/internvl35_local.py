"""InternVL3.5 adapter: ordered multi-image memory, auxiliary calls, no truncation."""
from __future__ import annotations

import gc
import importlib
import json
import os
import types
from collections import OrderedDict
from pathlib import Path
from typing import Any

from .base import BaseVLMRouter
from .internvl_runtime import resolve_runtime


def _chunked_mlp(module, hidden_states):
    """Token-independent MLP, bounded intermediate activation allocation."""
    size = module._internvl_mlp_chunk_size
    if hidden_states.shape[-2] <= size:
        return module._internvl_original_forward(hidden_states)
    if module.training or __import__('torch').is_grad_enabled():
        raise RuntimeError('Chunked MLP is inference-only')
    import torch
    result = torch.empty_like(hidden_states)
    for start in range(0, hidden_states.shape[-2], size):
        end = min(start + size, hidden_states.shape[-2])
        result[..., start:end, :] = module._internvl_original_forward(hidden_states[..., start:end, :])
    return result


def check_gpu_headroom(config):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('The production profile requires CUDA')
    free, total = torch.cuda.mem_get_info(0)
    required = float(config.get('minimum_free_gpu_gib', 29))
    if free / 2**30 < required:
        raise RuntimeError(f'GPU has {free/2**30:.2f}/{total/2**30:.2f} GiB free; '
            f'need at least {required:.1f} GiB before loading InternVL. '
            'Wait for the other GPU inference process to finish; do not run concurrently.')


def _single_request_mask(**kwargs):
    """Causality is applied per query chunk, avoiding a quadratic full mask."""
    mask = kwargs.get('attention_mask')
    if mask is not None and (mask.ndim != 2 or not bool(mask.all())):
        raise ValueError('InternVL chunked attention supports one unpadded request only')
    return None


def _chunked_attention(module, query, key, value, attention_mask, dropout=0.0,
                       scaling=None, **kwargs):
    import torch
    from transformers.integrations.sdpa_attention import repeat_kv
    if query.shape[0] != 1 or attention_mask is not None or dropout:
        raise ValueError('Only single unpadded inference requests are supported')
    groups = query.shape[1] // key.shape[1]
    qlen, klen = query.shape[-2], key.shape[-2]
    # Flash GQA accepts compact K/V heads directly. Avoid materializing repeated
    # full-history K/V on every layer and decode token. Never use a full math
    # fallback here: unsupported fused kernels return to the bounded old path.
    if (getattr(module.config, 'internvl_fused_prefill', False)
            and getattr(module.config, 'internvl_fused_gqa', False)
            and not getattr(module, '_internvl_gqa_unavailable', False)
            and query.is_cuda and groups > 1 and (qlen == klen or qlen == 1)):
        from torch.nn.attention import sdpa_kernel, SDPBackend
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                result = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, dropout_p=0.0,
                    is_causal=(qlen == klen and qlen > 1), scale=scaling, enable_gqa=True)
            module._internvl_gqa_used = True
            return result.transpose(1, 2).contiguous(), None
        except RuntimeError as exc:
            if not any(text in str(exc).lower() for text in
                       ('no available kernel', 'no viable backend', 'no suitable kernel')):
                raise
            module._internvl_gqa_unavailable = True
    key, value = repeat_kv(key, groups), repeat_kv(value, groups)
    # Full prefill has a standard triangular mask; one-token decode can attend
    # to every cached key. Cached multi-token suffixes need bottom-right masks
    # and continue through the bounded chunk path below.
    if (getattr(module.config, 'internvl_fused_prefill', False)
            and query.is_cuda and (qlen == klen or qlen == 1)):
        from torch.nn.attention import sdpa_kernel, SDPBackend
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                result = torch.nn.functional.scaled_dot_product_attention(
                    query, key, value, dropout_p=0.0,
                    is_causal=(qlen == klen and qlen > 1), scale=scaling)
            return result.transpose(1, 2).contiguous(), None
        except RuntimeError as exc:
            # Never fall back to a full quadratic math attention allocation.
            # OOM and other real execution errors must remain visible.
            if not any(text in str(exc).lower() for text in
                       ('no available kernel', 'no viable backend', 'no suitable kernel')):
                raise
    size = int(getattr(module.config, 'internvl_query_chunk_size', 128))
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


class InternVL35LocalRouter(BaseVLMRouter):
    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.model_path = Path(os.environ.get('INTERNVL35_MODEL_PATH') or config['model_path']).expanduser()
        self._model = self._tokenizer = None
        # Process-local, bounded CPU cache. No generated captions or QA answers
        # are cached; keys include file identity and preprocessing profile.
        self._vision_cache = OrderedDict()
        self._vision_cache_bytes = 0
        self._vision_cache_limit = 512 * 1024 * 1024
        self._prefix_cache = None
        self._prefix_ids = None
        self._prefix_images = None
        self._last_prefix_reused_tokens = 0
        self._prefix_reused_tokens_total = 0
        self._prefix_input_tokens_total = 0
        self._prefix_calls = 0
        self.runtime = None
        self.max_new_tokens = int(config.get('max_new_tokens', 128))
        self.prompt_prefix = config.get('prompt_prefix', 'Answer the question using the provided memory evidence. Be concise and do not invent facts that are not supported by the memory.')
        if config.get('max_dynamic_patch', 1) != 1 or config.get('image_size', 448) != 448:
            raise ValueError('This controlled profile requires one 448x448 patch per image')

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        if not (self.model_path / 'config.json').is_file():
            raise FileNotFoundError(f'Download OpenGVLab/InternVL3_5-8B to {self.model_path} first')
        check_gpu_headroom(self.config)
        free, total = torch.cuda.mem_get_info(0)
        self.runtime = resolve_runtime(self.config, free / 2**30, total / 2**30)
        if self.runtime['requested_profile'] == 'b200' and 'B200' not in torch.cuda.get_device_name(0).upper():
            raise RuntimeError('The b200 profile requires an actual NVIDIA B200 GPU')
        if self.runtime['allocator_fraction'] < 1:
            torch.cuda.set_per_process_memory_fraction(self.runtime['allocator_fraction'], 0)
        dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16}[self.config.get('torch_dtype', 'float16')]
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError('This GPU does not support BF16; use float16 on V100')
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True, use_fast=False, local_files_only=True)
        if self.runtime['gpu_resident']:
            placement = {'device_map': {'': 0}}
        else:
            offload = Path(self.config.get('offload_folder', 'cache/internvl35_8b/offload'))
            offload.mkdir(parents=True, exist_ok=True)
            placement = dict(device_map=self.config.get('device_map', 'auto'),
                max_memory={0: self.config.get('gpu_max_memory', '14GiB'),
                            'cpu': self.config.get('cpu_max_memory', '48GiB')},
                offload_folder=str(offload))
        self._model = AutoModel.from_pretrained(self.model_path, trust_remote_code=True,
            local_files_only=True, torch_dtype=dtype, low_cpu_mem_usage=True,
            use_flash_attn=False, **placement).eval()
        if self.runtime['gpu_resident'] and any(p.device.type != 'cuda' for p in self._model.parameters()):
            raise RuntimeError('GPU-resident profile unexpectedly placed parameters on CPU/disk')
        self._vision_cache_limit = self.runtime['vision_cache_mib'] * 1024**2
        self._configure_attention(self._model)
        # The released tokenizer advertises 14588 although this checkpoint's
        # language model supports 40960. Keep the explicit request-length guard.
        self._tokenizer.model_max_length = min(
            int(self.config.get('max_context_tokens', 40960)),
            int(self._model.config.llm_config.max_position_embeddings),
        )
        self._dtype = dtype
        print('InternVL runtime: ' + json.dumps(self.runtime, sort_keys=True), flush=True)
        runtime_log = os.environ.get('INTERNVL_RUNTIME_LOG', f'logs/runtime/internvl_{os.getpid()}.json')
        if runtime_log:
            import importlib.metadata
            record = dict(self.runtime, gpu_name=torch.cuda.get_device_name(0),
                          torch_version=torch.__version__, cuda_version=torch.version.cuda,
                          transformers_version=importlib.metadata.version('transformers'),
                          model_path=str(self.model_path), dtype=str(dtype),
                          cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
            target = Path(runtime_log)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(record, indent=2), encoding='utf-8')

    def _configure_attention(self, model):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
        name = 'internvl35_chunked_sdpa'
        ALL_ATTENTION_FUNCTIONS.register(name, _chunked_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(name, _single_request_mask)
        # Upstream forces eager when flash_attn is disabled. Switch the Qwen3
        # attention dispatch after loading; no upstream source file is edited.
        for cfg in [model.config.llm_config, model.language_model.config]:
            cfg._attn_implementation = name
            cfg.internvl_query_chunk_size = int((self.runtime or self.config).get('attention_query_chunk_size', 128))
            cfg.internvl_fused_prefill = bool((self.runtime or {}).get('fused_prefill', False))
            cfg.internvl_fused_gqa = bool((self.runtime or {}).get('fused_gqa', False))
        for layer in model.language_model.model.layers:
            mlp = layer.mlp
            if not hasattr(mlp, '_internvl_original_forward'):
                mlp._internvl_mlp_chunk_size = int((self.runtime or self.config).get('mlp_token_chunk_size', 256))
                # Keep Accelerate's outer device hook intact. Patch the inner
                # forward when offload has installed a hook on this module.
                if hasattr(mlp, '_old_forward'):
                    mlp._internvl_original_forward = mlp._old_forward
                    mlp._old_forward = types.MethodType(_chunked_mlp, mlp)
                else:
                    mlp._internvl_original_forward = mlp.forward
                    mlp.forward = types.MethodType(_chunked_mlp, mlp)

    @staticmethod
    def _literal(text):
        text = str(text)
        if any(token in text for token in ['<image>', '<IMG_CONTEXT>', '<img>', '</img>']):
            raise ValueError('Reserved InternVL image tokens found in input text')
        return text

    def _build_prompt(self, question, memory_text='', image_paths=None, options=None, memory_blocks=None):
        parts, paths = [self._literal(self.prompt_prefix), '\nMEMORY:\n'], []
        def add_image(path):
            path = Path(path)
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.append(str(path))
            parts.append(f'\nImage-{len(paths)}: <image>\n')
        if memory_blocks:
            for block in memory_blocks:
                if block['type'] == 'text': parts.append(self._literal(block.get('text', '')) + '\n')
                elif block['type'] == 'image': add_image(block['path'])
                else: raise ValueError(f'Unsupported memory block: {block["type"]}')
        else:
            for path in image_paths or []: add_image(path)
            parts.append(self._literal(memory_text))
        parts.append('\nQUESTION:\n' + self._literal(question))
        if options:
            entries = options.items() if isinstance(options, dict) else zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ', options)
            parts.append('\nOPTIONS:\n' + '\n'.join(f'{k}. {self._literal(v)}' for k, v in entries))
            parts.append('\nReturn only the option letter.')
        return '\n'.join(parts), paths

    @staticmethod
    def _execution_device(module):
        hook = getattr(module, '_hf_hook', None)
        device = getattr(hook, 'execution_device', None)
        return device if device is not None else next(module.parameters()).device

    def _image_features(self, path, transform, device):
        from PIL import Image
        path = Path(path).resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns, str(self._dtype), 448)
        cached = self._vision_cache.pop(key, None)
        if cached is not None:
            self._vision_cache[key] = cached
            return cached.to(device)
        with Image.open(path) as image:
            pixels = transform(image.convert('RGB')).unsqueeze(0)
        pixels = pixels.to(device=self._execution_device(self._model.vision_model), dtype=self._dtype)
        features = self._model.extract_feature(pixels)
        cache_device = (self.runtime or {}).get('vision_cache_device', 'cpu')
        cached = features.detach().to(device if cache_device == 'cuda' else 'cpu', copy=True)
        size = cached.numel() * cached.element_size()
        if size <= self._vision_cache_limit:
            while self._vision_cache and self._vision_cache_bytes + size > self._vision_cache_limit:
                _, old = self._vision_cache.popitem(last=False)
                self._vision_cache_bytes -= old.numel() * old.element_size()
            self._vision_cache[key] = cached
            self._vision_cache_bytes += size
        return features.to(device)

    def _run_prompt(self, question, paths, max_new_tokens):
        self._ensure_loaded()
        import torch
        from PIL import Image
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        model, tokenizer = self._model, self._tokenizer
        module = importlib.import_module(type(model).__module__)
        template = module.get_conv_template(model.template)
        template.system_message = model.system_message
        template.append_message(template.roles[0], question)
        template.append_message(template.roles[1], None)
        query = template.get_prompt()
        assert question.count('<image>') == len(paths)
        for _ in paths:
            query = query.replace('<image>', '<img>' + '<IMG_CONTEXT>' * model.num_image_token + '</img>', 1)
        tokens = tokenizer(query, return_tensors='pt', truncation=False)
        context_limit = min(int(self.config.get('max_context_tokens', 40960)), model.config.llm_config.max_position_embeddings)
        if tokens.input_ids.shape[1] + max_new_tokens > context_limit:
            raise ValueError(f'Full context needs {tokens.input_ids.shape[1]}+{max_new_tokens} tokens, limit={context_limit}; no history/images were truncated')
        model.img_context_token_id = tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
        if int((tokens.input_ids == model.img_context_token_id).sum()) != len(paths) * model.num_image_token:
            raise ValueError('Image placeholders do not match image feature count')
        transform = transforms.Compose([
            transforms.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(), transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])
        device = self._execution_device(model.language_model.get_input_embeddings())
        inputs = {k: v.to(device) for k, v in tokens.items()}
        features = []
        with torch.inference_mode():
            # Encode one image at a time to bound the vision activation peak.
            for path in paths:
                features.append(self._image_features(path, transform, device))
            embeds = model.language_model.get_input_embeddings()(inputs['input_ids'])
            if features:
                mask = inputs['input_ids'] == model.img_context_token_id
                embeds[mask] = torch.cat(features).reshape(-1, embeds.shape[-1]).to(embeds)
            del features
            if (self.runtime or {}).get('native_prefix_cache', False):
                identity = tuple((str(Path(p).resolve()), Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in paths)
                output = self._generate_native_cached(model.language_model, inputs['input_ids'], embeds,
                    max_new_tokens, tokenizer.convert_tokens_to_ids(template.sep.strip()),
                    tokenizer.pad_token_id, identity)
            elif self.config.get('reuse_prefix_kv', False):
                identity = tuple((str(Path(p).resolve()), Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in paths)
                output = self._generate_cached(model.language_model, inputs['input_ids'], embeds,
                    max_new_tokens, tokenizer.convert_tokens_to_ids(template.sep.strip()), identity)
            else:
                output = model.language_model.generate(inputs_embeds=embeds,
                attention_mask=inputs['attention_mask'], max_new_tokens=max_new_tokens,
                do_sample=False, use_cache=True, logits_to_keep=1,
                eos_token_id=tokenizer.convert_tokens_to_ids(template.sep.strip()),
                pad_token_id=tokenizer.pad_token_id)
        return tokenizer.batch_decode(output, skip_special_tokens=True)[0].split(template.sep.strip())[0].strip()

    def _generate_native_cached(self, lm, ids, embeds, max_new_tokens, eos, pad, image_identity):
        """Reuse only an exact input prefix, preserving native HF generation processors.

        Keep inputs_embeds-only generation, exactly as in the original path. Passing
        input_ids to generate here would change prompt-aware logits processors.
        Never retain generated answer tokens as a future prompt prefix.
        """
        import torch
        current = ids.detach().cpu()
        common = 0
        if self._prefix_cache is not None and self._prefix_images == image_identity:
            n = min(current.shape[1], self._prefix_ids.shape[1])
            differences = (current[0,:n] != self._prefix_ids[0,:n]).nonzero()
            common = int(differences[0]) if len(differences) else n
            common = min(common, current.shape[1]-1)
        cache = self._prefix_cache if common else None
        if cache is not None:
            cache.crop(common)
        self._prefix_cache = self._prefix_ids = self._prefix_images = None
        try:
            kwargs = dict(inputs_embeds=embeds, attention_mask=torch.ones_like(ids),
                          max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                          logits_to_keep=1, eos_token_id=eos, pad_token_id=pad,
                          return_dict_in_generate=True)
            if cache is not None:
                kwargs.update(past_key_values=cache,
                              cache_position=torch.arange(common,ids.shape[1],device=ids.device))
            result = lm.generate(**kwargs)
            saved = getattr(result,'past_key_values',None)
            if saved is not None and callable(getattr(saved,'crop',None)):
                saved.crop(ids.shape[1])
                self._prefix_cache, self._prefix_ids, self._prefix_images = saved, current, image_identity
            self._last_prefix_reused_tokens = common
            self._prefix_reused_tokens_total += common
            self._prefix_input_tokens_total += ids.shape[1]
            self._prefix_calls += 1
            if self._prefix_calls == 1 or self._prefix_calls % 25 == 0:
                print(f'Native prefix cache: last {common}/{ids.shape[1]} tokens; total '
                      f'{self._prefix_reused_tokens_total}/{self._prefix_input_tokens_total}',flush=True)
            return result.sequences
        except BaseException:
            self._prefix_cache = self._prefix_ids = self._prefix_images = None
            raise

    def _generate_cached(self, lm, ids, embeds, max_new_tokens, eos, image_identity):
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
            result = lm(inputs_embeds=embeds[:, common:], past_key_values=cache,
                attention_mask=torch.ones_like(ids), use_cache=True, logits_to_keep=1)
            cache = result.past_key_values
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

    def generate(self, question, memory_text='', image_paths=None, options=None, memory_blocks=None):
        prompt, paths = self._build_prompt(question, memory_text, image_paths, options, memory_blocks)
        return self._run_prompt(prompt, paths, self.max_new_tokens)

    def generate_text_messages(self, messages, max_new_tokens=1536, json_schema=None):
        """Reuse the loaded InternVL model for text-only Mem0 extraction calls."""
        if not isinstance(messages, list) or not messages:
            raise ValueError('Memory extraction requires a non-empty message list')
        parts = []
        for message in messages:
            role = message.get('role')
            content = message.get('content')
            if role not in {'system', 'user', 'assistant'} or not isinstance(content, str):
                raise ValueError('Memory extraction accepts only text chat messages')
            parts.append(f'{role.upper()}:\n{self._literal(content)}')
        if json_schema is not None:
            parts.append('Required JSON schema:\n' + json.dumps(json_schema, ensure_ascii=False, sort_keys=True))
        return self._run_prompt('\n\n'.join(parts), [], int(max_new_tokens))

    def generate_auxiliary(self, text, image_paths=None, max_new_tokens=80):
        paths = image_paths or []
        for path in paths:
            if not Path(path).is_file(): raise FileNotFoundError(path)
        prompt = ''.join(f'Image-{i+1}: <image>\n' for i in range(len(paths))) + self._literal(text)
        return self._run_prompt(prompt, paths, max_new_tokens)

    def release_after_request(self, request_index):
        import torch
        interval = int((self.runtime or self.config).get('cuda_cleanup_every', 1))
        if interval > 0 and request_index % interval == 0 and torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
