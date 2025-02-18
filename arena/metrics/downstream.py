"""Downstream task metrics.

Evaluate tokenized speech quality by measuring how well tokens
perform when fed to a language model for ASR, intent, etc.

The idea: if a tokenizer preserves more info, downstream tasks
should perform better using its tokens as input.
"""
import torch
import numpy as np
from typing import Dict, Optional, List
from dataclasses import dataclass


@dataclass
class DownstreamResult:
    tokenizer_name: str
    task: str
    metric_name: str
    score: float
    n_samples: int


def token_entropy(codes: torch.Tensor) -> float:
    """Compute average per-codebook entropy of discrete tokens.

    Higher entropy = more diverse codebook usage = potentially
    more information captured.
    """
    # codes: (B, n_q, T)
    entropies = []
    for q in range(codes.shape[1]):
        flat = codes[:, q, :].reshape(-1).cpu().numpy()
        unique, counts = np.unique(flat, return_counts=True)
        probs = counts / counts.sum()
        entropy = -np.sum(probs * np.log2(probs + 1e-10))
        entropies.append(entropy)
    return float(np.mean(entropies))


def token_utilization(codes: torch.Tensor, codebook_size: int = 1024) -> float:
    """Fraction of codebook entries actually used.

    Low utilization = codebook collapse (a known problem).
    """
    unique_codes = set()
    for q in range(codes.shape[1]):
        flat = codes[:, q, :].reshape(-1).cpu().tolist()
        unique_codes.update(flat)
    return len(unique_codes) / (codebook_size * codes.shape[1])


def compute_token_stats(
    codes: torch.Tensor,
    codebook_size: int = 1024,
) -> Dict[str, float]:
    """Compute various statistics about the token distribution."""
    return {
        "entropy": token_entropy(codes),
        "utilization": token_utilization(codes, codebook_size),
        "n_codebooks": codes.shape[1],
        "seq_length": codes.shape[2],
        "total_tokens": codes.shape[1] * codes.shape[2],
    }


def bitrate_from_tokens(
    codes: torch.Tensor,
    frame_rate: float,
    codebook_size: int = 1024,
) -> float:
    """Compute effective bitrate in kbps."""
    bits_per_token = np.log2(codebook_size)
    n_codebooks = codes.shape[1]
    return n_codebooks * bits_per_token * frame_rate / 1000
