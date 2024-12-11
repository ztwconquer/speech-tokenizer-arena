"""Reconstruction quality metrics for codec evaluation."""
import torch
import numpy as np
from typing import Dict


def compute_pesq(ref: np.ndarray, deg: np.ndarray, sr: int = 16000) -> float:
    """Perceptual Evaluation of Speech Quality.
    Returns PESQ score (typically -0.5 to 4.5, higher is better).
    """
    try:
        from pesq import pesq
        mode = "wb" if sr >= 16000 else "nb"
        return pesq(sr, ref, deg, mode)
    except Exception as e:
        print(f"PESQ computation failed: {e}")
        return float("nan")


def compute_stoi(ref: np.ndarray, deg: np.ndarray, sr: int = 16000) -> float:
    """Short-Time Objective Intelligibility.
    Returns STOI score (0 to 1, higher is better).
    """
    try:
        from pystoi import stoi
        return stoi(ref, deg, sr, extended=False)
    except Exception as e:
        print(f"STOI failed: {e}")
        return float("nan")


def compute_mel_cepstral_distortion(
    ref: np.ndarray,
    deg: np.ndarray,
    sr: int = 16000,
    n_mels: int = 80,
    n_fft: int = 1024,
) -> float:
    """Mel-Cepstral Distortion between reference and degraded audio.
    Lower is better, typically 3-8 dB for good quality.
    """
    import librosa

    ref_mel = librosa.feature.melspectrogram(y=ref, sr=sr, n_mels=n_mels, n_fft=n_fft)
    deg_mel = librosa.feature.melspectrogram(y=deg, sr=sr, n_mels=n_mels, n_fft=n_fft)

    ref_log = np.log(np.maximum(ref_mel, 1e-10))
    deg_log = np.log(np.maximum(deg_mel, 1e-10))

    # trim to same length
    min_len = min(ref_log.shape[1], deg_log.shape[1])
    ref_log = ref_log[:, :min_len]
    deg_log = deg_log[:, :min_len]

    diff = ref_log - deg_log
    mcd = np.mean(np.sqrt(2 * np.sum(diff ** 2, axis=0)))
    return float(mcd)


def compute_snr(ref: np.ndarray, deg: np.ndarray) -> float:
    """Signal-to-Noise Ratio in dB."""
    min_len = min(len(ref), len(deg))
    ref = ref[:min_len]
    deg = deg[:min_len]
    noise = ref - deg
    snr = 10 * np.log10(np.sum(ref ** 2) / (np.sum(noise ** 2) + 1e-10))
    return float(snr)


def compute_all_metrics(
    ref: np.ndarray,
    deg: np.ndarray,
    sr: int = 16000,
) -> Dict[str, float]:
    """Compute all reconstruction metrics at once."""
    results = {}
    results["pesq"] = compute_pesq(ref, deg, sr)
    results["stoi"] = compute_stoi(ref, deg, sr)
    results["mcd"] = compute_mel_cepstral_distortion(ref, deg, sr)
    results["snr"] = compute_snr(ref, deg)
    return results
