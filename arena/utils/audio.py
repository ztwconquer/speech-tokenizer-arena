"""Audio loading and preprocessing utilities."""
import os
import torch
import torchaudio
import numpy as np
from typing import Optional, Tuple, Union
from pathlib import Path


def load_audio(
    path: Union[str, Path],
    target_sr: int = 16000,
    mono: bool = True,
    max_duration: Optional[float] = None,
) -> Tuple[torch.Tensor, int]:
    """Load audio file and resample if needed.

    Returns:
        audio: (channels, samples) or (samples,) if mono
        sr: sample rate
    """
    path = str(path)
    audio, sr = torchaudio.load(path)

    if mono and audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)

    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        audio = resampler(audio)
        sr = target_sr

    if max_duration is not None:
        max_samples = int(max_duration * sr)
        audio = audio[..., :max_samples]

    if mono:
        audio = audio.squeeze(0)

    return audio, sr


def resample_for_tokenizer(audio: torch.Tensor, src_sr: int, tokenizer_sr: int) -> torch.Tensor:
    """Resample audio to match a specific tokenizer's expected sample rate.
    Some tokenizers (e.g. EnCodec) use 24kHz while others use 16kHz.
    """
    if src_sr == tokenizer_sr:
        return audio
    resampler = torchaudio.transforms.Resample(src_sr, tokenizer_sr)
    return resampler(audio)


def normalize_audio(audio: torch.Tensor, target_db: float = -20.0) -> torch.Tensor:
    """Normalize audio to target dB level."""
    rms = torch.sqrt(torch.mean(audio ** 2))
    if rms < 1e-8:
        return audio
    target_rms = 10 ** (target_db / 20)
    return audio * (target_rms / rms)


def pad_or_trim(audio: torch.Tensor, target_length: int) -> torch.Tensor:
    """Pad with zeros or trim audio to exact length."""
    if audio.shape[-1] >= target_length:
        return audio[..., :target_length]
    pad_size = target_length - audio.shape[-1]
    return torch.nn.functional.pad(audio, (0, pad_size))


def get_audio_files(directory: str, extensions: tuple = (".wav", ".flac", ".mp3")) -> list:
    """Recursively find audio files in directory."""
    files = []
    for root, _, fnames in os.walk(directory):
        for fname in sorted(fnames):
            if any(fname.lower().endswith(ext) for ext in extensions):
                files.append(os.path.join(root, fname))
    return files
