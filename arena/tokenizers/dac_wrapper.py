"""Wrapper for Descript Audio Codec (DAC)."""
import torch
from typing import Optional
from .base import BaseTokenizer


class DACTokenizer(BaseTokenizer):
    """Descript Audio Codec — high quality general audio codec."""

    def __init__(self, model_type: str = "44khz", device: str = "cuda"):
        sr_map = {"16khz": 16000, "24khz": 24000, "44khz": 44100}
        sr = sr_map.get(model_type, 44100)
        super().__init__(name="dac", sample_rate=sr, device=device)
        self.model_type = model_type
        self.model = None

    @property
    def n_codebooks(self) -> int:
        return 9 if self.model_type == "44khz" else 12

    @property
    def frame_rate(self) -> float:
        # DAC uses 512 hop for 44khz, 320 for 16/24khz
        if self.model_type == "44khz":
            return self.sample_rate / 512
        return self.sample_rate / 320

    def load_model(self, ckpt_path: Optional[str] = None):
        try:
            import dac
            model_path = dac.utils.download(model_type=self.model_type)
            self.model = dac.DAC.load(model_path)
            self.model = self.model.to(self.device)
            self.model.eval()
        except ImportError:
            raise ImportError("pip install descript-audio-codec")

    @torch.no_grad()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            self.load_model()
        audio = audio.to(self.device)
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)

        # DAC expects specific chunk sizes
        z, codes, latents, _, _ = self.model.encode(audio)
        return codes  # (B, n_q, T)

    @torch.no_grad()
    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            self.load_model()
        tokens = tokens.to(self.device)
        z = self.model.quantizer.from_codes(tokens)[0]
        audio = self.model.decode(z)
        return audio.squeeze(1)
