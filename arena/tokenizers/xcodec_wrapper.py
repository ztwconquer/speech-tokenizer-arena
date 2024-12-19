"""Wrapper for X-Codec (semantic+acoustic joint codec)."""
import torch
from typing import Optional
from .base import BaseTokenizer


class XCodecTokenizer(BaseTokenizer):
    """X-Codec wrapper — semantic-aware neural audio codec.

    X-Codec jointly encodes semantic (HuBERT) and acoustic features,
    then quantizes them together through RVQ.
    """

    def __init__(
        self,
        config_path: Optional[str] = None,
        n_quantizers: int = 8,
        device: str = "cuda",
    ):
        super().__init__(name="xcodec", sample_rate=16000, device=device)
        self.config_path = config_path
        self._n_codebooks = n_quantizers
        self.model = None

    @property
    def n_codebooks(self) -> int:
        return self._n_codebooks

    @property
    def frame_rate(self) -> float:
        return 50.0

    def load_model(self, ckpt_path: Optional[str] = None):
        """Load xcodec model from checkpoint."""
        # NOTE: xcodec doesn't have a clean pip package yet,
        # so we assume the user has cloned the repo and it's on PYTHONPATH
        try:
            from models.soundstream_semantic import SoundStream
        except ImportError:
            raise ImportError(
                "xcodec not found. Clone https://github.com/zhenye234/xcodec "
                "and add to PYTHONPATH"
            )

        # load config
        import yaml
        if self.config_path is None:
            raise ValueError("config_path required for xcodec")

        with open(self.config_path) as f:
            config = yaml.safe_load(f)

        self.model = SoundStream(**config["model"])
        if ckpt_path:
            state = torch.load(ckpt_path, map_location="cpu")
            self.model.load_state_dict(state)

        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("Call load_model() first")
        audio = audio.to(self.device)
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        codes = self.model.encode(audio, target_bw=self._n_codebooks * 0.75)
        if isinstance(codes, tuple):
            codes = codes[0]
        return codes

    @torch.no_grad()
    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            raise RuntimeError("Call load_model() first")
        tokens = tokens.to(self.device)
        audio = self.model.decode(tokens)
        return audio.squeeze(1)
