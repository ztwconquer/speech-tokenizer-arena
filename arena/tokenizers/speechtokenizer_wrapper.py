"""Wrapper for SpeechTokenizer (hierarchical RVQ)."""
import torch
from typing import Optional
from .base import BaseTokenizer


class SpeechTokenizerWrapper(BaseTokenizer):

    def __init__(self, config_path: Optional[str] = None, device: str = "cuda"):
        super().__init__(name="speechtokenizer", sample_rate=16000, device=device)
        self.config_path = config_path
        self.model = None

    @property
    def n_codebooks(self) -> int:
        return 8  # 1 semantic + 7 acoustic

    @property
    def frame_rate(self) -> float:
        return 50.0  # 320 hop at 16kHz

    def load_model(self, ckpt_path: Optional[str] = None):
        try:
            from speechtokenizer import SpeechTokenizer as ST
        except ImportError:
            raise ImportError("pip install speechtokenizer")

        if self.config_path and ckpt_path:
            self.model = ST.load_from_checkpoint(self.config_path, ckpt_path)
        else:
            # try loading from default huggingface hub
            self.model = ST.load_from_checkpoint(
                "fnlp/SpeechTokenizer/speechtokenizer_hubert_avg/config.json",
                "fnlp/SpeechTokenizer/speechtokenizer_hubert_avg/SpeechTokenizer.pt",
            )
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            self.load_model()
        audio = audio.to(self.device)
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)  # (B,1,T)

        codes = self.model.encode(audio)  # (n_q, B, T)
        return codes.permute(1, 0, 2)  # (B, n_q, T)

    @torch.no_grad()
    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            self.load_model()
        tokens = tokens.to(self.device)
        tokens = tokens.permute(1, 0, 2)  # (n_q, B, T)
        audio = self.model.decode(tokens)
        return audio.squeeze(1)

    def get_semantic_tokens(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract only the first RVQ layer (semantic content)."""
        codes = self.encode(audio)
        return codes[:, 0, :]  # (B, T)

    def get_acoustic_tokens(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract layers 2-8 (acoustic/paralinguistic)."""
        codes = self.encode(audio)
        return codes[:, 1:, :]  # (B, 7, T)
