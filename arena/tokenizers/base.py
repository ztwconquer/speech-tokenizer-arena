"""Base class for speech tokenizer wrappers."""
from abc import ABC, abstractmethod
from typing import Optional, Tuple
import torch
import numpy as np


class BaseTokenizer(ABC):
    """Abstract base class that all tokenizer wrappers must implement."""

    def __init__(self, name: str, sample_rate: int = 16000, device: str = "cuda"):
        self.name = name
        self.sample_rate = sample_rate
        self.device = device

    @abstractmethod
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """Encode audio waveform to discrete tokens.

        Args:
            audio: (batch, samples) waveform tensor
        Returns:
            tokens: (batch, n_codebooks, time) integer token ids
        """
        ...

    @abstractmethod
    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        """Decode tokens back to waveform.

        Args:
            tokens: (batch, n_codebooks, time)
        Returns:
            audio: (batch, samples)
        """
        ...

    @abstractmethod
    def load_model(self, ckpt_path: Optional[str] = None):
        """Load pretrained model weights."""
        ...

    @property
    def n_codebooks(self) -> int:
        raise NotImplementedError

    @property
    def frame_rate(self) -> float:
        """Tokens per second of audio."""
        raise NotImplementedError

    def __repr__(self):
        return f"{self.__class__.__name__}(name={self.name}, sr={self.sample_rate}, codebooks={self.n_codebooks})"
