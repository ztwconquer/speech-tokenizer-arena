"""Sweep bandwidth settings and measure reconstruction quality.

Useful for understanding quality vs compression tradeoff.
"""
import argparse
import json
import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm
from arena.tokenizers.encodec_wrapper import EnCodecTokenizer
from arena.metrics.reconstruction import compute_all_metrics
from arena.utils.audio import load_audio, get_audio_files


def sweep_encodec_bandwidth(audio_dir, bandwidths, max_samples=50, device="cuda"):
    results = {}
    audio_files = get_audio_files(audio_dir)[:max_samples]

    for bw in bandwidths:
        print(f"\n--- EnCodec bandwidth={bw} kbps ---")
        tok = EnCodecTokenizer(bandwidth=bw, device=device)
        tok.load_model()

        metrics_list = []
        for fpath in tqdm(audio_files):
            ref, sr = load_audio(fpath, target_sr=24000)
            ref_np = ref.numpy()

            recon = tok.decode(tok.encode(ref.unsqueeze(0)))
            recon_np = recon.squeeze().cpu().numpy()

            min_len = min(len(ref_np), len(recon_np))
            m = compute_all_metrics(ref_np[:min_len], recon_np[:min_len], sr=24000)
            metrics_list.append(m)

        avg = {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0]}
        results[f"encodec_{bw}"] = avg
        print(f"  PESQ={avg['pesq']:.3f}  STOI={avg['stoi']:.3f}  MCD={avg['mcd']:.2f}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--bandwidths", nargs="+", type=float,
                        default=[1.5, 3.0, 6.0, 12.0])
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--output", type=str, default="bandwidth_sweep.json")
    args = parser.parse_args()

    results = sweep_encodec_bandwidth(
        args.audio_dir, args.bandwidths, args.max_samples
    )

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
