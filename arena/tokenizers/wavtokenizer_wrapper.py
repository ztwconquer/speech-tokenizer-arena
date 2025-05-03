"""Wrapper for WavTokenizer (single codebook, high quality)."""
import torch
from typing import Optional
from .base import BaseTokenizer


class WavTokenizerWrapper(BaseTokenizer):
    """WavTokenizer — single-codebook extreme compression codec.

    Notable for achieving decent quality with just 1 VQ layer,
    using a large codebook (4096 entries) and improved decoder.
    """

    def __init__(self, config_path: Optional[str] = None, device: str = "cuda"):
        super().__init__(name="wavtokenizer", sample_rate=24000, device=device)
        self.config_path = config_path
        self.model = None

    @property
    def n_codebooks(self) -> int:
        return 1

    @property
    def frame_rate(self) -> float:
        return 75.0  # 24000 / 320

    def load_model(self, ckpt_path: Optional[str] = None):
        # WavTokenizer uses a custom architecture
        # user needs to provide config + checkpoint paths
        try:
            from decoder.pretrained import WavTokenizer as WT
        except ImportError:
            raise ImportError(
                "WavTokenizer not found. Clone from github and install."
            )
        if self.config_path is None or ckpt_path is None:
            raise ValueError("WavTokenizer requires config_path and ckpt_path")

        self.model = WT.from_pretrained0802(self.config_path, ckpt_path)
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("call load_model first")
        audio = audio.to(self.device)
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        # wavtokenizer encode returns (features, discrete_codes)
        _, codes = self.model.encode_infer(audio, bandwidth_id=torch.tensor([0]).to(self.device))
        return codes.unsqueeze(1)  # (B, 1, T)

    @torch.no_grad()
    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("call load_model first")
        tokens = tokens.to(self.device)
        if tokens.dim() == 3:
            tokens = tokens.squeeze(1)  # remove codebook dim
        features = self.model.codes_to_features(tokens)
        audio = self.model.decode(features, bandwidth_id=torch.tensor([0]).to(self.device))
        return audio
