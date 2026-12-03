from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Any

from .base import BaseVLMRouter


class Qwen3VLLocalRouter(BaseVLMRouter):
    """Local Qwen3-VL adapter using the Transformers multimodal interface."""

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self._model = None
        self._processor = None

        env_path = os.getenv("QWEN3_VL_MODEL_PATH", "").strip()
        cfg_path = str(config.get("model_path", "/home/ma-user/work/remote_sensing/Models/Qwen3-VL-8B-Instruct"))
        self.model_path = str(Path(env_path or cfg_path).expanduser())
        self.device_map = config.get("device_map", "auto")
        self.torch_dtype = config.get("torch_dtype", "auto")
        self.attn_implementation = str(config.get("attn_implementation", "")).strip()
        self.max_new_tokens = int(config.get("max_new_tokens", 128))
        self.cuda_cleanup_every = max(0, int(config.get("cuda_cleanup_every", 1)))
        self.do_sample = bool(config.get("do_sample", False))
        self.temperature = float(config.get("temperature", 0.0))
        self.top_p = float(config.get("top_p", 1.0))
        self.prompt_prefix = str(
            config.get(
                "prompt_prefix",
                "Answer the question using the provided memory evidence. "
                "Be concise and do not invent facts that are not supported by the memory.",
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
                f"Qwen3-VL model path does not exist: {path}\n"
                "Set QWEN3_VL_MODEL_PATH or edit the Qwen model config."
            )

        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except Exception as exc:
            raise RuntimeError(
                "Qwen3-VL requires a Transformers build containing "
                "Qwen3VLForConditionalGeneration."
            ) from exc

        dtype: Any = self.torch_dtype
        if isinstance(dtype, str):
            key = dtype.lower()
            if key == "auto":
                dtype = "auto"
            elif key in {"bf16", "bfloat16"}:
                dtype = torch.bfloat16
            elif key in {"fp16", "float16"}:
                dtype = torch.float16
            elif key in {"fp32", "float32"}:
                dtype = torch.float32
            else:
                raise ValueError(f"Unsupported torch_dtype: {self.torch_dtype}")

        self._processor = AutoProcessor.from_pretrained(str(path), local_files_only=True)
        model_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "local_files_only": True,
            "device_map": self.device_map,
        }
        if self.attn_implementation:
            model_kwargs["attn_implementation"] = self.attn_implementation
        self._model = Qwen3VLForConditionalGeneration.from_pretrained(str(path), **model_kwargs)
        self._model.eval()

    @staticmethod
    def _format_options(options) -> str:
        if not options:
            return ""
        if isinstance(options, dict):
            return "\n".join(f"{key}. {value}" for key, value in options.items())
        if isinstance(options, list):
            letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            return "\n".join(f"{letters[index]}. {value}" for index, value in enumerate(options))
        return str(options)

    def _question_text(self, question: str, options=None) -> str:
        text = "\nQUESTION:\n" + question
        option_text = self._format_options(options)
        if option_text:
            text += "\n\nOPTIONS:\n" + option_text + "\n\nReturn only the option letter."
        return text

    @staticmethod
    def _image_block(image_path: str) -> dict[str, str]:
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"History image not found: {path}")
        return {"type": "image", "image": str(path.resolve())}

    def _build_content(
        self,
        question: str,
        memory_text: str,
        image_paths: list[str],
        options,
        memory_blocks: list[dict[str, Any]] | None,
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        if memory_blocks:
            content.append({"type": "text", "text": self.prompt_prefix + "\n\nMEMORY:"})
            for block in memory_blocks:
                block_type = block.get("type")
                if block_type == "text":
                    content.append({"type": "text", "text": str(block.get("text", ""))})
                elif block_type == "image":
                    content.append(self._image_block(str(block.get("path", ""))))
                else:
                    raise ValueError(f"Unsupported memory block type: {block_type}")
            content.append({"type": "text", "text": self._question_text(question, options)})
            return content

        content.extend(self._image_block(path) for path in image_paths)
        prompt = self.prompt_prefix
        if memory_text:
            prompt += "\n\nMEMORY:\n" + memory_text
        prompt += self._question_text(question, options)
        content.append({"type": "text", "text": prompt})
        return content

    def _generate_content(self, content: list[dict[str, Any]], max_new_tokens: int) -> str:
        self._ensure_loaded()
        messages = [{"role": "user", "content": content}]
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self._model.device)
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": self.do_sample,
        }
        if self.do_sample:
            generation_kwargs["temperature"] = self.temperature
            generation_kwargs["top_p"] = self.top_p

        import torch

        generated = None
        try:
            with torch.inference_mode():
                generated = self._model.generate(**inputs, **generation_kwargs)
            trimmed = [output[len(input_ids) :] for input_ids, output in zip(inputs.input_ids, generated)]
            return self._processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
        finally:
            del generated
            del inputs
            del messages
            del content

    def generate(
        self,
        question: str,
        memory_text: str = "",
        image_paths: list[str] | None = None,
        options=None,
        memory_blocks: list[dict[str, Any]] | None = None,
    ) -> str:
        content = self._build_content(
            question,
            memory_text,
            image_paths or [],
            options,
            memory_blocks,
        )
        return self._generate_content(content, self.max_new_tokens)

    def generate_auxiliary(
        self,
        text: str,
        image_paths: list[str] | None = None,
        max_new_tokens: int = 80,
    ) -> str:
        content = [self._image_block(path) for path in (image_paths or [])]
        content.append({"type": "text", "text": text})
        return self._generate_content(content, max_new_tokens)

    def release_after_request(self, request_index: int) -> None:
        try:
            import torch
        except Exception:
            return
        if not torch.cuda.is_available():
            return
        if self.cuda_cleanup_every and request_index % self.cuda_cleanup_every == 0:
            gc.collect()
            torch.cuda.empty_cache()
