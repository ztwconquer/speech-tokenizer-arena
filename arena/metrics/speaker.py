"""Speaker similarity metrics.

Check if tokenization preserves speaker identity by comparing
speaker embeddings before/after encode-decode roundtrip.
"""
import torch
import numpy as np


class SpeakerSimilarity:
    """Uses a pretrained speaker verification model to compare embeddings."""

    def __init__(self, device: str = "cuda"):
        self.device = device
        self.model = None

    def _load_model(self):
        try:
            from speechbrain.inference.speaker import EncoderClassifier
            self.model = EncoderClassifier.from_hparams(
                source="speechbrain/spkrec-ecapa-voxceleb",
                run_opts={"device": self.device},
            )
        except ImportError:
            raise ImportError("pip install speechbrain")

    @torch.no_grad()
    def get_embedding(self, audio: np.ndarray, sr: int = 16000) -> torch.Tensor:
        if self.model is None:
            self._load_model()
        wav = torch.FloatTensor(audio).unsqueeze(0).to(self.device)
        emb = self.model.encode_batch(wav)
        return emb.squeeze()

    def compute_similarity(
        self, ref_audio: np.ndarray, deg_audio: np.ndarray, sr: int = 16000
    ) -> float:
        ref_emb = self.get_embedding(ref_audio, sr)
        deg_emb = self.get_embedding(deg_audio, sr)
        sim = torch.nn.functional.cosine_similarity(
            ref_emb.unsqueeze(0), deg_emb.unsqueeze(0)
        )
        return sim.item()
