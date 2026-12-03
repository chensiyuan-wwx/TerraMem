"""InternVL-backed local LLM and image-caption preparation for Mem0 OSS."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from mem0.llms.base import LLMBase

from .common import turn_text

CAPTION_PROMPT = (
    "Describe the visible content of this remote-sensing image for later recall. "
    "Include spatial layout, boundaries, texture, relative positions and visible changes "
    "only when supported by the image. State uncertainty. Do not invent dates, locations, "
    "sensor modalities or objects. You have no evaluation question."
)

MEMORY_SCHEMA = {
    "type": "object",
    "required": ["memory"],
    "additionalProperties": False,
    "properties": {
        "memory": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["text"],
                "additionalProperties": False,
                "properties": {
                    "text": {"type": "string", "minLength": 1},
                    "id": {"type": "string"},
                    "attributed_to": {"type": "string"},
                    "linked_memory_ids": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
}


def parse_memory_json(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    value = json.loads(text)
    if not isinstance(value, dict) or not isinstance(value.get("memory"), list):
        raise ValueError("Mem0 2.1 requires a JSON object with a memory list")
    for item in value["memory"]:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str) or not item["text"].strip():
            raise ValueError("Every extracted memory must contain nonempty text")
    return json.dumps(value, ensure_ascii=False)


class InternVL35MemoryLLM(LLMBase):
    def __init__(self, config=None):
        super().__init__(config)
        self.router = None
        self.calls = 0
        self.format_retries = 0

    def generate_response(self, messages, response_format=None, tools=None, tool_choice="auto", **kwargs):
        if tools:
            raise NotImplementedError("The local InternVL Mem0 provider supports text/JSON extraction, not tool calls")
        if self.router is None:
            raise RuntimeError("InternVL router has not been bound to the Mem0 provider")
        json_mode = response_format is not None
        for attempt in range(3):
            request = [dict(message) for message in messages]
            if json_mode:
                instruction = "Return only the requested JSON object with a memory array. No reasoning or markdown."
                if attempt:
                    instruction += " The previous response failed validation. Regenerate the complete JSON object, including all closing brackets. Use concise facts, no repetition, and valid JSON escaping. Do not invent facts to fill the schema."
                if attempt:
                    # Reinforce the upstream additive-extraction scope without
                    # discarding context needed for reference resolution.
                    sources = [m['content'] for m in messages
                               if m.get('role') == 'user' and '\n## New Messages\n' in m.get('content', '')]
                    if len(sources) != 1:
                        raise RuntimeError('Cannot identify exactly one Mem0 New Messages block')
                    current = sources[0].split('\n## New Messages\n', 1)[1].split('\n## Observation Date\n', 1)[0].strip()
                    if not current:
                        raise RuntimeError('Empty Mem0 New Messages block')
                    instruction += (
                        '\nEXTRACTION SCOPE CHECK: Only the New Messages quoted below are evidence for NEW output facts. '
                        'Existing Memories are only for deduplication and linking. Last k Messages are only for resolving references. '
                        'Do not list, paraphrase, or re-extract those older sections. '
                        'Each output item must be directly supported by this current message. '
                        'Emit each distinct current fact once, then close the array and object and stop. '
                        'Do not invent details or pad the list. A valid empty list is permitted only when no new fact exists. '
                        'Preserve current corrections and their subject; do not repeat obsolete facts as current. '
                        '\n<current_message>\n' + current + '\n</current_message>')
                    if attempt == 2:
                        instruction += '\nFinal retry: first determine which statements belong to this current message; output only their JSON, with no reasoning.'
                request.append({"role": "user", "content": instruction})
            self.calls += 1
            response = self.router.generate_text_messages(
                request,
                max_new_tokens=int(self.config.max_tokens) * (1 if attempt == 0 else 2),
                json_schema=MEMORY_SCHEMA if json_mode else None,
            )
            if not json_mode:
                return response
            try:
                return parse_memory_json(response)
            except (ValueError, TypeError) as error:
                from datetime import datetime, timezone
                import uuid
                log_dir = Path('logs/mem0_json_failures')
                log_dir.mkdir(parents=True, exist_ok=True)
                failure_path = log_dir / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex + '.json')
                failure_path.write_text(json.dumps({
                    'attempt': attempt + 1, 'max_new_tokens': int(self.config.max_tokens) * (1 if attempt == 0 else 2),
                    'error': str(error), 'messages': request, 'response': response,
                }, ensure_ascii=False, indent=2), encoding='utf-8')
                print(f'Mem0 JSON validation failed (attempt {attempt+1}/3): {error}; full response: {failure_path}', flush=True)
                if attempt == 2:
                    raise RuntimeError(
                        "InternVL failed Mem0 JSON validation after three attempts (1536/3072/3072 tokens with scoped retries at default settings); memory write aborted. "
                        f"Response prefix: {response[:700]!r}"
                    )
                self.format_retries += 1


def build_local_memory(config, router):
    from mem0 import Memory
    from mem0.configs.base import MemoryConfig
    from mem0.llms.configs import LlmConfig
    from mem0.utils.factory import LlmFactory
    from pydantic import field_validator

    if router is None or not hasattr(router, "generate_text_messages"):
        raise RuntimeError("Local Mem0 requires the InternVL text-message router")

    class LocalLlmConfig(LlmConfig):
        @field_validator("config")
        @classmethod
        def validate_config(cls, value, info):
            if info.data.get("provider") != "internvl35_router":
                raise ValueError("Expected internvl35_router provider")
            if not isinstance(value, dict):
                raise ValueError("LLM config must be a dictionary")
            return value

    LlmFactory.register_provider("internvl35_router", __name__ + ".InternVL35MemoryLLM")
    data = dict(config)
    llm = LocalLlmConfig(**data.pop("llm"))
    memory = Memory(MemoryConfig(llm=llm, **data))
    memory.llm.router = router
    return memory


def caption_history(history, router, config):
    paths = list(dict.fromkeys(path for turn in history for path in turn.images))
    if paths and (router is None or not hasattr(router, "generate_auxiliary")):
        raise RuntimeError("Captioned Mem0 history requires an InternVL VLM router")
    budget = int(config.get("caption_max_new_tokens", 192))
    provenance = json.dumps(
        [CAPTION_PROMPT, budget, getattr(router, "config", {})], sort_keys=True, default=str
    ).encode("utf-8")
    cache_root = Path(config.get("caption_cache", "cache/internvl35_8b/mem0_captions_v1"))
    captions = {}
    for path in paths:
        image_path = Path(path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Mem0 history image missing: {path}")
        image_bytes = image_path.read_bytes()
        key = hashlib.sha256(provenance + image_bytes).hexdigest()
        target = cache_root / f"{key}.json"
        if target.is_file():
            entry = json.loads(target.read_text(encoding="utf-8"))
            if entry.get("key") != key or not isinstance(entry.get("caption"), str) or not entry["caption"].strip():
                raise ValueError(f"Invalid Mem0 caption cache: {target}")
            caption = entry["caption"]
        else:
            caption = router.generate_auxiliary(text=CAPTION_PROMPT, image_paths=[path], max_new_tokens=budget)
            if not isinstance(caption, str) or not caption.strip():
                raise RuntimeError(f"InternVL generated an empty Mem0 image caption: {path}")
            cache_root.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps({"key": key, "caption": caption}, ensure_ascii=False), encoding="utf-8")
            temp.replace(target)
        captions[path] = caption

    docs = []
    for turn in history:
        visual = [captions[path] for path in turn.images if captions.get(path)]
        text = turn_text(turn)
        if visual:
            text += "\nVisual captions: " + " | ".join(visual)
        docs.append(text)
    return captions, docs
