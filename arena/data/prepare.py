"""Dataset preparation for evaluation.

Supports downloading/preparing common speech datasets
for tokenizer evaluation.
"""
import os
from pathlib import Path
from typing import Optional


DATASET_CONFIGS = {
    "librispeech_test_clean": {
        "hf_name": "librispeech_asr",
        "split": "test.clean",
        "audio_col": "audio",
        "text_col": "text",
    },
    "librispeech_dev_clean": {
        "hf_name": "librispeech_asr",
        "split": "validation.clean",
        "audio_col": "audio",
        "text_col": "text",
    },
    "ljspeech": {
        "hf_name": "keithito/lj_speech",
        "split": "train",
        "audio_col": "audio",
        "text_col": "text",
    },
    "vctk": {
        "hf_name": "vctk",
        "split": "test",
        "audio_col": "audio",
        "text_col": "text",
    },
}


def prepare_dataset(
    name: str,
    output_dir: str = "./data",
    max_samples: Optional[int] = None,
    target_sr: int = 16000,
) -> str:
    """Download and prepare a dataset for evaluation.

    Saves audio files to output_dir/{name}/*.wav
    Returns path to the audio directory.
    """
    import torchaudio
    from datasets import load_dataset

    if name not in DATASET_CONFIGS:
        raise ValueError(f"Unknown dataset: {name}. Choose from: {list(DATASET_CONFIGS.keys())}")

    config = DATASET_CONFIGS[name]
    out_path = Path(output_dir) / name
    out_path.mkdir(parents=True, exist_ok=True)

    # check if already prepared
    existing = list(out_path.glob("*.wav"))
    if existing:
        print(f"Dataset {name} already has {len(existing)} files in {out_path}")
        return str(out_path)

    print(f"Downloading {name} from HuggingFace...")
    ds = load_dataset(config["hf_name"], split=config["split"], trust_remote_code=True)

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    for i, sample in enumerate(ds):
        audio = sample[config["audio_col"]]
        wav = audio["array"]
        sr = audio["sampling_rate"]

        import torch
        import numpy as np
        wav_tensor = torch.FloatTensor(np.array(wav)).unsqueeze(0)

        if sr != target_sr:
            resampler = torchaudio.transforms.Resample(sr, target_sr)
            wav_tensor = resampler(wav_tensor)

        out_file = out_path / f"{i:06d}.wav"
        torchaudio.save(str(out_file), wav_tensor, target_sr)

    n_saved = len(list(out_path.glob("*.wav")))
    print(f"Saved {n_saved} files to {out_path}")
    return str(out_path)
