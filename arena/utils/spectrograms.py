"""Spectrogram comparison visualization."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import librosa
import librosa.display

matplotlib.use("Agg")


def plot_mel_comparison(
    ref_audio: np.ndarray,
    reconstructions: dict,  # {tokenizer_name: recon_audio}
    sr: int = 16000,
    output_path: str = None,
    n_mels: int = 80,
):
    """Side-by-side mel spectrogram comparison."""
    n_plots = 1 + len(reconstructions)
    fig, axes = plt.subplots(1, n_plots, figsize=(5 * n_plots, 4), sharey=True)

    if n_plots == 1:
        axes = [axes]

    # reference
    ref_mel = librosa.feature.melspectrogram(y=ref_audio, sr=sr, n_mels=n_mels)
    ref_db = librosa.power_to_db(ref_mel, ref=np.max)
    librosa.display.specshow(ref_db, sr=sr, ax=axes[0], y_axis="mel", x_axis="time")
    axes[0].set_title("Reference")

    for i, (name, recon) in enumerate(reconstructions.items(), 1):
        mel = librosa.feature.melspectrogram(y=recon, sr=sr, n_mels=n_mels)
        db = librosa.power_to_db(mel, ref=np.max)
        librosa.display.specshow(db, sr=sr, ax=axes[i], y_axis="mel", x_axis="time")
        axes[i].set_title(name)

    plt.suptitle("Mel Spectrogram Comparison", fontsize=14)
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    return fig


def plot_waveform_comparison(
    ref_audio: np.ndarray,
    reconstructions: dict,
    sr: int = 16000,
    output_path: str = None,
    max_duration: float = 3.0,
):
    """Waveform overlay comparison."""
    max_samples = int(max_duration * sr)
    ref_clip = ref_audio[:max_samples]
    t = np.arange(len(ref_clip)) / sr

    n_plots = len(reconstructions)
    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 3 * n_plots), sharex=True)
    if n_plots == 1:
        axes = [axes]

    for ax, (name, recon) in zip(axes, reconstructions.items()):
        recon_clip = recon[:max_samples]
        ax.plot(t, ref_clip, alpha=0.5, label="ref", linewidth=0.5)
        ax.plot(t[:len(recon_clip)], recon_clip, alpha=0.7, label=name, linewidth=0.5)
        ax.set_ylabel("Amplitude")
        ax.legend(loc="upper right")
        ax.set_title(f"Waveform: {name} vs Reference")

    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
    return fig
