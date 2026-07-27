from __future__ import annotations

from typing import Protocol

from .schema import ModelInput, ModelOutput


class LearnedImageModel(Protocol):
    @property
    def name(self) -> str: ...

    def generate(self, model_input: ModelInput) -> ModelOutput: ...

