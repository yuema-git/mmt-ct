from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TransformersQwenRewriter:
    """Lazy local adapter used only to rewrite already validated English facts."""

    model_path: str
    device_map: str = "auto"
    max_new_tokens: int = 256
    _tokenizer: Any = field(default=None, init=False, repr=False)
    _model: Any = field(default=None, init=False, repr=False)

    def provenance(self) -> dict[str, Any]:
        return {
            "adapter": type(self).__name__,
            "model": self.model_path,
            "decoding": "greedy",
            "do_sample": False,
            "max_new_tokens": self.max_new_tokens,
            "thinking": False,
        }

    def __call__(self, prompt: str) -> str:
        self._load()
        messages = [{"role": "user", "content": prompt}]
        text = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self._tokenizer([text], return_tensors="pt").to(self._model.device)
        claim_count = max(prompt.count('"claim_id"'), 1)
        generation_limit = min(1024, max(self.max_new_tokens, 96 + 64 * claim_count))
        generated = self._model.generate(**inputs, max_new_tokens=generation_limit, do_sample=False)
        completion = generated[0][inputs.input_ids.shape[1] :]
        if int(completion.shape[0]) >= generation_limit:
            raise RuntimeError("qwen_generation_reached_token_limit")
        return self._tokenizer.decode(completion, skip_special_tokens=True).strip()

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - server-only dependency
            raise RuntimeError("transformers is required to use the Qwen report rewriter") from exc
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype="auto",
            device_map=self.device_map,
            trust_remote_code=True,
        )


def default_qwen_rewriter() -> TransformersQwenRewriter:
    model_path = os.environ.get("MMC_QWEN_TEXT_MODEL", "/data/my/models/qwen/models/Qwen--Qwen3-8B/snapshots/master")
    return TransformersQwenRewriter(model_path)
