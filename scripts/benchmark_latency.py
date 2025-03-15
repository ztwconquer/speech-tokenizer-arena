"""Benchmark encoding/decoding latency for each tokenizer.

Usage:
    python scripts/benchmark_latency.py --duration 5.0 --n-runs 20
"""
import argparse
import time
import torch
import numpy as np
from arena.tokenizers import get_tokenizer


def benchmark_tokenizer(name: str, duration: float, n_runs: int, device: str):
    tok = get_tokenizer(name, device=device)
    tok.load_model()

    sr = tok.sample_rate
    n_samples = int(duration * sr)
    audio = torch.randn(1, n_samples)

    # warmup
    for _ in range(3):
        codes = tok.encode(audio)
        _ = tok.decode(codes)

    if device == "cuda":
        torch.cuda.synchronize()

    enc_times = []
    dec_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        codes = tok.encode(audio)
        if device == "cuda":
            torch.cuda.synchronize()
        enc_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        _ = tok.decode(codes)
        if device == "cuda":
            torch.cuda.synchronize()
        dec_times.append(time.perf_counter() - t0)

    enc_ms = np.array(enc_times) * 1000
    dec_ms = np.array(dec_times) * 1000

    print(f"\n{name} ({duration}s audio, {n_runs} runs, {device})")
    print(f"  Encode: {enc_ms.mean():.1f} ± {enc_ms.std():.1f} ms")
    print(f"  Decode: {dec_ms.mean():.1f} ± {dec_ms.std():.1f} ms")
    print(f"  RTF (encode): {enc_ms.mean() / (duration * 1000):.4f}")
    print(f"  RTF (decode): {dec_ms.mean() / (duration * 1000):.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizers", nargs="+", default=["encodec", "dac"])
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--n-runs", type=int, default=20)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    for name in args.tokenizers:
        try:
            benchmark_tokenizer(name, args.duration, args.n_runs, args.device)
        except Exception as e:
            print(f"Failed to benchmark {name}: {e}")


if __name__ == "__main__":
    main()
