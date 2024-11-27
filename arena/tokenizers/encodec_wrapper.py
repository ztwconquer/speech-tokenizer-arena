"""Wrapper around Meta's EnCodec model."""
import torch
from typing import Optional
from .base import BaseTokenizer


class EnCodecTokenizer(BaseTokenizer):
    """Wrapper for encodec 24kHz and 48kHz models."""

    def __init__(
        self,
        bandwidth: float = 6.0,
        model_type: str = "encodec_24khz",
        device: str = "cuda",
    ):
        sr = 24000 if "24khz" in model_type else 48000
        super().__init__(name="encodec", sample_rate=sr, device=device)
        self.bandwidth = bandwidth
        self.model_type = model_type
        self.model = None
        self._n_codebooks = int(bandwidth * 1000 / (sr / self.hop_length * 10))

    @property
    def hop_length(self) -> int:
        return 320 if self.sample_rate == 24000 else 640

    @property
    def n_codebooks(self) -> int:
        # bandwidth determines number of active codebooks
        bw_to_nq = {1.5: 2, 3.0: 4, 6.0: 8, 12.0: 16, 24.0: 32}
        return bw_to_nq.get(self.bandwidth, 8)

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop_length

    def load_model(self, ckpt_path: Optional[str] = None):
        from encodec import EncodecModel

        if self.model_type == "encodec_24khz":
            self.model = EncodecModel.encodec_model_24khz()
        else:
            self.model = EncodecModel.encodec_model_48khz()

        self.model.set_target_bandwidths([self.bandwidth])
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            self.load_model()

        audio = audio.to(self.device)
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)  # (B, 1, T)

        encoded = self.model.encode(audio)
        # encoded is list of EncodedFrame, each is (codes, scale)
        codes = torch.cat([frame[0] for frame in encoded], dim=-1)
        return codes  # (B, n_q, T)

    @torch.no_grad()
    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            self.load_model()

        tokens = tokens.to(self.device)
        # reconstruct EncodedFrame format
        frames = [(tokens, None)]
        decoded = self.model.decode(frames)
        return decoded.squeeze(1)  # (B, T)
