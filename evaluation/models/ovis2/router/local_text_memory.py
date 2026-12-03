"""Text-only memory extraction using the suite's already loaded backbone."""


class LocalTextMemoryMixin:
    def generate_text_messages(self, messages, max_new_tokens=1536, json_schema=None):
        import torch
        self.last_memory_generation = {}
        self._ensure_loaded()
        for message in messages:
            if message.get('role') not in ('system', 'user', 'assistant') or not isinstance(message.get('content'), str):
                raise ValueError('Memory extraction requires text messages with explicit roles')
        kind = self.config['router']
        if kind == 'ovis2_local':
            tokenizer = self._tokenizer
            roles = {'system': 'system', 'user': 'human', 'assistant': 'gpt'}
            conversation = [{'from': roles[m['role']], 'value': m['content']} for m in messages]
            _, token_ids, _ = self._formatter.format(conversation, generation_preface='')
            ids = torch.tensor([token_ids], dtype=torch.long)
            inputs = {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}
            model = self._model.llm
        else:
            tokenizer = self._processor.tokenizer
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = dict(tokenizer(rendered, return_tensors='pt', add_special_tokens=False))
            # The causal LM head is outside Llava's bare Qwen2Model decoder.
            model = self._model
        n = inputs['input_ids'].shape[1]
        text_config = getattr(model.config, 'text_config', model.config)
        limit = int(getattr(text_config, 'max_position_embeddings', 32768))
        limit = min(limit, int(self.config.get('max_context_tokens', limit)))
        if n + max_new_tokens > limit and json_schema is not None and n < limit:
            # Extraction retries may request a larger budget; never truncate input.
            max_new_tokens = limit - n
        if n + max_new_tokens > limit:
            raise ValueError(f'Memory request {n}+{max_new_tokens} exceeds {limit}; no truncation applied')
        device = model.get_input_embeddings().weight.device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        kwargs = {}
        if json_schema is not None:
            from .json_constraint import tokenizer_data, prefix_constraint
            if not hasattr(self, '_memory_tokenizer_data'):
                self._memory_tokenizer_data = tokenizer_data(tokenizer)
            kwargs['prefix_allowed_tokens_fn'] = prefix_constraint(self._memory_tokenizer_data, json_schema)
        # Do not retain a multimodal answer KV cache while extracting memories.
        for attr in ('_prefix_cache', '_prefix_ids', '_prefix_images'):
            if hasattr(self, attr): setattr(self, attr, None)
        generated = None
        try:
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=max_new_tokens,
                    do_sample=False, use_cache=True, **kwargs)
            tokens = generated[0, n:]
            eos = getattr(model.generation_config, 'eos_token_id', tokenizer.eos_token_id)
            eos_ids = eos if isinstance(eos, (list, tuple)) else [eos]
            stopped_on_eos = bool(len(tokens) and int(tokens[-1]) in eos_ids)
            self.last_memory_generation = dict(input_tokens=n, generated_tokens=len(tokens),
                max_new_tokens=max_new_tokens, stopped_on_eos=stopped_on_eos,
                hit_token_limit=len(tokens) >= max_new_tokens and not stopped_on_eos)
            return tokenizer.decode(generated[0, n:], skip_special_tokens=True).strip()
        finally:
            del generated, inputs
