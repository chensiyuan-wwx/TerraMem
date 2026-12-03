from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

from .base import BaseVLMRouter


class MiniCPMV46LocalRouter(BaseVLMRouter):
    """Local MiniCPM-V 4.6 adapter for benchmark inference.

    Uses the official Transformers >= 5.7 multimodal processor interface.
    The model is loaded lazily on first call, so project imports do not allocate GPU memory.
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self._model = None
        self._processor = None

        env_path = os.getenv('MINICPM_MODEL_PATH', '').strip()
        cfg_path = str(config.get('model_path', './models/MiniCPM-V-4.6'))
        self.model_path = str(Path(env_path or cfg_path).expanduser())

        self.device_map = config.get('device_map', 'auto')
        self.torch_dtype = config.get('torch_dtype', 'auto')
        self.downsample_mode = str(config.get('downsample_mode', '4x'))
        self.max_slice_nums = int(config.get('max_slice_nums', 36))
        self.use_image_id = bool(config.get('use_image_id', True))
        self.uniform_image_canvas = bool(config.get('uniform_image_canvas', False))
        self.max_new_tokens = int(config.get('max_new_tokens', 128))
        self.cuda_cleanup_every = max(0, int(config.get('cuda_cleanup_every', 1)))
        self.do_sample = bool(config.get('do_sample', False))
        self.temperature = float(config.get('temperature', 0.0))
        self.top_p = float(config.get('top_p', 1.0))
        self.prompt_prefix = str(
            config.get(
                'prompt_prefix',
                'Answer the question using the provided memory evidence. '
                'Be concise and do not invent facts that are not supported by the memory.',
            )
        )

    @property
    def model(self):
        self._ensure_loaded()
        return self._model

    @property
    def processor(self):
        self._ensure_loaded()
        return self._processor

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        path = Path(self.model_path)
        if not path.exists():
            raise FileNotFoundError(
                f'MiniCPM model path does not exist: {path}\n'
                'Set MINICPM_MODEL_PATH to the downloaded MiniCPM-V-4.6 directory, '
                'or edit config/models/minicpm_v_4_6_local.yaml.'
            )

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForImageTextToText, AutoProcessor
        except Exception as exc:
            raise RuntimeError(
                'MiniCPM dependencies are not installed. Run: '
                'pip install -r requirements-minicpm.txt'
            ) from exc

        dtype: Any = self.torch_dtype
        if isinstance(dtype, str):
            key = dtype.lower()
            if key == 'auto':
                dtype = 'auto'
            elif key in {'bf16', 'bfloat16'}:
                dtype = torch.bfloat16
            elif key in {'fp16', 'float16'}:
                dtype = torch.float16
            elif key in {'fp32', 'float32'}:
                dtype = torch.float32
            else:
                raise ValueError(f'Unsupported torch_dtype: {self.torch_dtype}')

        self._processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        try:
            self._processor.image_processor = AutoImageProcessor.from_pretrained(
                str(path), backend='pil', local_files_only=True
            )
        except Exception:
            pass
        self._model = AutoModelForImageTextToText.from_pretrained(
            str(path),
            torch_dtype=dtype,
            local_files_only=True,
            device_map=self.device_map,
        )
        self._model.eval()
        if self.config.get('text_attn_implementation') == 'sdpa_expanded':
            from .sdpa_expanded import register_expanded_sdpa
            register_expanded_sdpa()
            self._model.model.language_model.set_attn_implementation('sdpa_expanded')

    def _format_options(self, options) -> str:
        if not options:
            return ''
        if isinstance(options, dict):
            lines = [f'{k}. {v}' for k, v in options.items()]
        elif isinstance(options, list):
            letters = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
            lines = [f'{letters[i]}. {v}' for i, v in enumerate(options)]
        else:
            return str(options)
        return '\n'.join(lines)

    def _build_prompt(self, question: str, memory_text: str, options=None) -> str:
        pieces = [self.prompt_prefix]
        if memory_text:
            pieces.append('\nMEMORY:\n' + memory_text)
        pieces.append('\nQUESTION:\n' + question)
        opt_text = self._format_options(options)
        if opt_text:
            pieces.append('\nOPTIONS:\n' + opt_text)
            pieces.append('\nReturn only the option letter.')
        return '\n'.join(pieces).strip()

    def _uniformize_content_images(self, content: list[dict[str, Any]]) -> None:
        """Pad all images in one request to a shared canvas without resizing."""
        if not self.uniform_image_canvas:
            return
        image_blocks = [block for block in content if block.get('type') == 'image']
        if len(image_blocks) < 2:
            return

        from PIL import Image

        images = []
        for block in image_blocks:
            source = block.get('image') or block.get('path') or block.get('url')
            if source is None:
                raise ValueError('Image block has no image/path/url value.')
            with Image.open(source) as opened:
                images.append(opened.convert('RGB').copy())

        canvas_width = max(image.width for image in images)
        canvas_height = max(image.height for image in images)
        for block, image in zip(image_blocks, images):
            if image.size == (canvas_width, canvas_height):
                canvas = image
            else:
                canvas = Image.new('RGB', (canvas_width, canvas_height), (0, 0, 0))
                left = (canvas_width - image.width) // 2
                top = (canvas_height - image.height) // 2
                canvas.paste(image, (left, top))
            block.pop('path', None)
            block.pop('url', None)
            block['image'] = canvas

    def generate(
        self,
        question: str,
        memory_text: str = '',
        image_paths: list[str] | None = None,
        options=None,
        memory_blocks: list[dict[str, Any]] | None = None,
    ) -> str:
        self._ensure_loaded()
        image_paths = image_paths or []
        content: list[dict[str, Any]] = []

        # Prefer ordered multimodal blocks so each historical image stays near
        # the turn it belongs to. This is important for a visual-memory benchmark.
        if memory_blocks:
            content.append({'type': 'text', 'text': self.prompt_prefix + '\n\nMEMORY:'})
            for block in memory_blocks:
                btype = block.get('type')
                if btype == 'text':
                    content.append({'type': 'text', 'text': str(block.get('text', ''))})
                elif btype == 'image':
                    p = Path(str(block.get('path', '')))
                    if not p.exists():
                        raise FileNotFoundError(f'History image not found: {p}')
                    content.append({'type': 'image', 'path': str(p.resolve())})
                else:
                    raise ValueError(f'Unsupported memory block type: {btype}')
            question_text = '\nQUESTION:\n' + question
            opt_text = self._format_options(options)
            if opt_text:
                question_text += '\n\nOPTIONS:\n' + opt_text + '\n\nReturn only the option letter.'
            content.append({'type': 'text', 'text': question_text})
        else:
            for image_path in image_paths:
                p = Path(image_path)
                if not p.exists():
                    raise FileNotFoundError(f'History image not found: {p}')
                content.append({'type': 'image', 'path': str(p.resolve())})
            content.append({'type': 'text', 'text': self._build_prompt(question, memory_text, options)})

        self._uniformize_content_images(content)
        messages = [{'role': 'user', 'content': content}]
        template_kwargs: dict[str, Any] = {
            'tokenize': True,
            'add_generation_prompt': True,
            'return_dict': True,
            'return_tensors': 'pt',
        }
        image_kwargs = {
            'downsample_mode': self.downsample_mode,
            'max_slice_nums': self.max_slice_nums,
            'use_image_id': self.use_image_id,
        }
        inputs = self._processor.apply_chat_template(
            messages,
            **template_kwargs,
            processor_kwargs=image_kwargs,
        )
        inputs = inputs.to(self._model.device)

        generation_kwargs: dict[str, Any] = {
            'max_new_tokens': self.max_new_tokens,
            'do_sample': self.do_sample,
            'downsample_mode': self.downsample_mode,
        }
        if self.do_sample:
            generation_kwargs['temperature'] = self.temperature
            generation_kwargs['top_p'] = self.top_p

        import torch

        generated = None
        trimmed = None
        try:
            print(f"MiniCPM input: tokens={inputs['input_ids'].shape[-1]}, "
                  f"images={sum(b.get('type') == 'image' for b in content)}, "
                  f"text_attention={self._model.model.language_model.config._attn_implementation}", flush=True)
            with torch.inference_mode():
                generated = self._model.generate(**inputs, **generation_kwargs)

            prompt_len = inputs['input_ids'].shape[-1]
            trimmed = generated[:, prompt_len:]
            text = self._processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0]
            return text.strip()
        finally:
            # Drop request-sized tensors immediately. CUDA cache release happens after
            # the runner has also discarded its MemoryContext.
            del trimmed
            del generated
            del inputs
            del messages
            del content

    def release_after_request(self, request_index: int) -> None:
        """Release per-request CUDA cache after the runner drops its context."""
        try:
            import torch
        except Exception:
            return
        if not torch.cuda.is_available():
            return

        should_clean = self.cuda_cleanup_every and request_index % self.cuda_cleanup_every == 0
        if should_clean:
            gc.collect()
            torch.cuda.empty_cache()

    def generate_auxiliary(
        self,
        text: str,
        image_paths: list[str] | None = None,
        max_new_tokens: int = 80,
    ) -> str:
        """Generate a caption/search anchor without memory-method context."""
        self._ensure_loaded()
        image_paths = image_paths or []
        content: list[dict[str, Any]] = []
        for image_path in image_paths:
            p = Path(image_path)
            if not p.exists():
                raise FileNotFoundError(f'Image not found: {p}')
            content.append({'type': 'image', 'path': str(p.resolve())})
        content.append({'type': 'text', 'text': text})
        self._uniformize_content_images(content)
        messages = [{'role': 'user', 'content': content}]
        template_kwargs = {
            'tokenize': True, 'add_generation_prompt': True,
            'return_dict': True, 'return_tensors': 'pt',
        }
        image_kwargs = {
            'downsample_mode': self.downsample_mode,
            'max_slice_nums': self.max_slice_nums,
            'use_image_id': self.use_image_id,
        }
        inputs = self._processor.apply_chat_template(
            messages,
            **template_kwargs,
            processor_kwargs=image_kwargs,
        )
        inputs = inputs.to(self._model.device)
        import torch
        with torch.inference_mode():
            generated = self._model.generate(
                **inputs, max_new_tokens=max_new_tokens, do_sample=False, downsample_mode=self.downsample_mode
            )
        prompt_len = inputs['input_ids'].shape[-1]
        return self._processor.batch_decode(
            generated[:, prompt_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

    def generate_text_messages(self, messages, max_new_tokens=1536, json_schema=None):
        """Reuse this model for Mem0's system/user extraction messages, text only."""
        self._ensure_loaded()
        import torch
        formatted = []
        for message in messages:
            if message.get('role') not in {'system', 'user', 'assistant'} or not isinstance(message.get('content'), str):
                raise ValueError('Memory extraction accepts only text chat messages')
            formatted.append({'role': message['role'], 'content': [{'type': 'text', 'text': message['content']}]})
        inputs = self._processor.apply_chat_template(
            formatted, tokenize=True, add_generation_prompt=True, return_dict=True,
            return_tensors='pt', enable_thinking=False,
        ).to(self._model.device)
        generated = None
        try:
            kwargs = {}
            if json_schema is not None:
                from .json_constraint import tokenizer_data, prefix_constraint
                if not hasattr(self, '_memory_json_tokens'):
                    self._memory_json_tokens = tokenizer_data(self._processor.tokenizer)
                kwargs['prefix_allowed_tokens_fn'] = prefix_constraint(self._memory_json_tokens, json_schema)
            with torch.inference_mode():
                generated = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, **kwargs)
            return self._processor.batch_decode(
                generated[:, inputs['input_ids'].shape[-1]:], skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
        finally:
            del generated, inputs
            self.release_after_request(1)
