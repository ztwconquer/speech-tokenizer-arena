"""Semantic preservation metrics.

Measures how well the tokenizer preserves speech content
by comparing HuBERT/WavLM embeddings before and after encode-decode.
"""
import torch
import numpy as np
from typing import Optional


class SemanticSimilarity:
    """Compute cosine similarity of speech encoder embeddings."""

    def __init__(self, encoder_name: str = "hubert_base", device: str = "cuda"):
        self.encoder_name = encoder_name
        self.device = device
        self.model = None
        self.processor = None

    def _load_encoder(self):
        from transformers import AutoModel, AutoFeatureExtractor

        model_map = {
            "hubert_base": "facebook/hubert-base-ls960",
            "hubert_large": "facebook/hubert-large-ls960-ft",
            "wavlm_base": "microsoft/wavlm-base",
            "wavlm_base_plus": "microsoft/wavlm-base-plus",
        }
        model_id = model_map.get(self.encoder_name, self.encoder_name)
        self.processor = AutoFeatureExtractor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def extract_features(self, audio: np.ndarray, sr: int = 16000) -> torch.Tensor:
        """Get hidden state features from pretrained encoder."""
        if self.model is None:
            self._load_encoder()

        inputs = self.processor(
            audio, sampling_rate=sr, return_tensors="pt", padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        # use last hidden state, average over time
        hidden = outputs.last_hidden_state  # (1, T, D)
        return hidden.mean(dim=1)  # (1, D)

    def compute_similarity(
        self, ref_audio: np.ndarray, deg_audio: np.ndarray, sr: int = 16000
    ) -> float:
        """Cosine similarity between ref and degraded audio embeddings."""
        ref_feat = self.extract_features(ref_audio, sr)
        deg_feat = self.extract_features(deg_audio, sr)

        sim = torch.nn.functional.cosine_similarity(ref_feat, deg_feat, dim=-1)
        return sim.item()


def compute_wer_after_roundtrip(
    ref_audio: np.ndarray,
    deg_audio: np.ndarray,
    sr: int = 16000,
    asr_model: str = "openai/whisper-small",
) -> dict:
    """Run ASR on both ref and reconstructed audio, compare WER.

    This measures whether intelligibility is preserved.
    """
    from transformers import pipeline
    import jiwer

    asr = pipeline("automatic-speech-recognition", model=asr_model, device=0)

    ref_text = asr({"raw": ref_audio, "sampling_rate": sr})["text"]
    deg_text = asr({"raw": deg_audio, "sampling_rate": sr})["text"]

    wer = jiwer.wer(ref_text, deg_text) if ref_text.strip() else 0.0

    return {
        "ref_transcript": ref_text,
        "deg_transcript": deg_text,
        "wer": wer,
    }
