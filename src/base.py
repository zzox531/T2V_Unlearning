"""Shared interface for text-to-image model wrappers."""

from abc import ABC, abstractmethod

import torch
from PIL import Image


class TextToImageModel(ABC):
    """Common contract: construct with a model id, then generate(prompt) -> PIL.Image."""

    def __init__(self, model_id: str, device: str | None = None, dtype: torch.dtype | None = None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.bfloat16 if self.device == "cuda" else torch.float32)
        self.pipe = self._load_pipeline()

    @abstractmethod
    def _load_pipeline(self):
        """Load and return the underlying diffusers pipeline, placed on self.device."""

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> Image.Image:
        """Run inference on prompt and return a single PIL image."""

    def load_lora_weights(self, lora_path: str, adapter_name: str | None = None, weight: float = 1.0):
        """Attach a LoRA adapter to the loaded pipeline."""
        self.pipe.load_lora_weights(lora_path, adapter_name=adapter_name)
        if adapter_name:
            self.pipe.set_adapters([adapter_name], adapter_weights=[weight])
