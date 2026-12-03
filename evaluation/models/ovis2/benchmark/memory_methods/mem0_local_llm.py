"""In-process MiniCPM provider for official Mem0 (no HTTP model server)."""
import json
import re
import copy


class MemoryExtractionError(RuntimeError):
    """No valid extraction was returned; the provider does not write memories."""

from mem0.llms.base import LLMBase

MEMORY_SCHEMA = {
    'type': 'object', 'required': ['memory'], 'additionalProperties': False,
    'properties': {'memory': {'type': 'array', 'items': {
        'type': 'object', 'required': ['text'], 'additionalProperties': False,
        'properties': {'text': {'type': 'string', 'minLength': 1},
                       'id': {'type': 'string'}, 'attributed_to': {'type': 'string'},
                       'linked_memory_ids': {'type': 'array', 'items': {'type': 'string'}}},
    }}},
}


def parse_memory_json(text):
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    if text.startswith('```'):
        text = re.sub(r'^```(?:json)?\s*|\s*```$', '', text).strip()
    value = json.loads(text)
    if not isinstance(value, dict) or not isinstance(value.get('memory'), list):
        raise ValueError('Mem0 2.1 requires a JSON object with a memory list')
    for item in value['memory']:
        if not isinstance(item, dict) or not isinstance(item.get('text'), str) or not item['text'].strip():
            raise ValueError('Every extracted memory must contain nonempty text')
    return json.dumps(value, ensure_ascii=False)


class MiniCPMMemoryLLM(LLMBase):
    def __init__(self, config=None):
        super().__init__(config)
        self.router = None
        self.calls = 0
        self.format_retries = 0

    def generate_response(self, messages, response_format=None, tools=None, tool_choice='auto', **kwargs):
        if tools:
            raise NotImplementedError('This local Mem0 provider supports the text/JSON pipeline, not tool calls')
        if self.router is None:
            raise RuntimeError('backbone router has not been bound to the Mem0 provider')
        request = [dict(m) for m in messages]
        json_mode = response_format is not None
        base_budget = int(self.config.max_tokens)
        attempts = 3 if json_mode else 1
        diagnostics = []
        for attempt in range(attempts):
            budget = base_budget * (2 ** attempt)
            schema = MEMORY_SCHEMA if json_mode else None
            if json_mode:
                prompt = 'Return only the requested JSON object with a memory array. No reasoning or markdown.'
                if attempt:
                    prompt += (' The previous response was not valid JSON. Regenerate the complete object. '
                               'Use concise factual memory entries, without repetition or speculation. '
                               'Split long entries into short facts and close every string and bracket.')
                    schema = copy.deepcopy(MEMORY_SCHEMA)
                    schema['properties']['memory']['items']['properties']['text']['maxLength'] = 1024
                current = request + [{'role': 'user', 'content': prompt}]
            else:
                current = request
            self.calls += 1
            try:
                response = self.router.generate_text_messages(
                    current, max_new_tokens=budget, json_schema=schema,
                )
            except Exception as exc:
                raise MemoryExtractionError('Mem0 extraction generation failed before a valid response was returned.') from exc
            if not json_mode:
                return response
            try:
                return parse_memory_json(response)
            except (ValueError, TypeError) as exc:
                detail = dict(getattr(self.router, 'last_memory_generation', {}))
                detail.update(attempt=attempt + 1, requested_tokens=budget,
                              response_chars=len(response), error=str(exc))
                diagnostics.append(detail)
                print('Mem0 JSON validation failed: ' + json.dumps(detail), flush=True)
                if attempt + 1 == attempts:
                    raise MemoryExtractionError('Mem0 JSON validation failed after bounded retries; '
                                                'no extracted memories returned. Diagnostics: ' +
                                                json.dumps(diagnostics)) from exc
                self.format_retries += 1


def build_local_memory(config, router):
    from mem0 import Memory
    from mem0.configs.base import MemoryConfig
    from mem0.llms.configs import LlmConfig
    from mem0.utils.factory import LlmFactory
    from pydantic import field_validator

    if router is None or not hasattr(router, 'generate_text_messages'):
        raise RuntimeError('Local Mem0 requires the local text-message router')

    # Mem0 exposes factory registration but its stock config has a fixed whitelist.
    # Extend only that validator, retaining MemoryConfig validation for all fields.
    class LocalLlmConfig(LlmConfig):
        @field_validator('config')
        @classmethod
        def validate_config(cls, value, info):
            if info.data.get('provider') != 'backbone_router':
                raise ValueError('Expected backbone_router provider')
            if not isinstance(value, dict):
                raise ValueError('LLM config must be a dictionary')
            return value

    LlmFactory.register_provider('backbone_router', __name__ + '.MiniCPMMemoryLLM')
    data = dict(config)
    llm = LocalLlmConfig(**data.pop('llm'))
    memory = Memory(MemoryConfig(llm=llm, **data))
    memory.llm.router = router
    return memory
