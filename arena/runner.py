"""Main evaluation runner.

Orchestrates encode-decode roundtrip and metric computation
for a set of tokenizers on a given audio dataset.
"""
import os
import json
import time
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Optional, Dict
from tqdm import tqdm

from .tokenizers import get_tokenizer, BaseTokenizer
from .metrics.reconstruction import compute_all_metrics
from .metrics.semantic import SemanticSimilarity
from .metrics.speaker import SpeakerSimilarity
from .utils.audio import load_audio, resample_for_tokenizer


class ArenaRunner:
    """Run tokenizer comparisons on a dataset."""

    def __init__(
        self,
        audio_dir: str,
        tokenizer_configs: List[dict],
        output_dir: str = "./results",
        max_samples: Optional[int] = None,
        device: str = "cuda",
    ):
        self.audio_dir = audio_dir
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_samples = max_samples
        self.device = device

        # initialize tokenizers
        self.tokenizers: List[BaseTokenizer] = []
        for cfg in tokenizer_configs:
            name = cfg.pop("name")
            tok = get_tokenizer(name, device=device, **cfg)
            tok.load_model(cfg.get("ckpt"))
            self.tokenizers.append(tok)

        # lazy-loaded metric models
        self._semantic_sim = None
        self._speaker_sim = None

    @property
    def semantic_sim(self):
        if self._semantic_sim is None:
            self._semantic_sim = SemanticSimilarity(device=self.device)
        return self._semantic_sim

    @property
    def speaker_sim(self):
        if self._speaker_sim is None:
            self._speaker_sim = SpeakerSimilarity(device=self.device)
        return self._speaker_sim

    def _collect_audio_files(self) -> List[str]:
        from .utils.audio import get_audio_files
        files = get_audio_files(self.audio_dir)
        if self.max_samples:
            files = files[:self.max_samples]
        return files

    def evaluate_single(
        self,
        tokenizer: BaseTokenizer,
        audio_path: str,
    ) -> Dict[str, float]:
        """Run encode-decode roundtrip and compute metrics for one file."""
        ref_audio, sr = load_audio(audio_path, target_sr=16000)
        ref_np = ref_audio.numpy()

        # resample if tokenizer expects different sr
        tok_audio = resample_for_tokenizer(ref_audio, 16000, tokenizer.sample_rate)
        tok_audio_batched = tok_audio.unsqueeze(0)  # (1, T)

        # encode-decode roundtrip
        t0 = time.time()
        tokens = tokenizer.encode(tok_audio_batched)
        recon = tokenizer.decode(tokens)
        latency = time.time() - t0

        recon_audio = recon.squeeze().cpu()
        # resample back to 16kHz for metric comparison
        recon_16k = resample_for_tokenizer(recon_audio, tokenizer.sample_rate, 16000)
        recon_np = recon_16k.numpy()

        # trim to same length
        min_len = min(len(ref_np), len(recon_np))
        ref_np = ref_np[:min_len]
        recon_np = recon_np[:min_len]

        results = compute_all_metrics(ref_np, recon_np, sr=16000)
        results["latency_s"] = latency
        results["n_tokens"] = tokens.shape[-1]
        results["compression_ratio"] = len(ref_np) / (tokens.shape[-1] * tokenizer.n_codebooks + 1e-8)

        # semantic similarity
        try:
            results["semantic_sim"] = self.semantic_sim.compute_similarity(ref_np, recon_np)
        except Exception:
            results["semantic_sim"] = float("nan")

        # speaker similarity
        try:
            results["speaker_sim"] = self.speaker_sim.compute_similarity(ref_np, recon_np)
        except Exception:
            results["speaker_sim"] = float("nan")

        return results

    def run(self, compute_semantic: bool = True, compute_speaker: bool = True):
        # TODO: actually gate the semantic/speaker computation on these flags
        """Run full evaluation across all tokenizers and audio files."""
        audio_files = self._collect_audio_files()
        print(f"Evaluating {len(self.tokenizers)} tokenizers on {len(audio_files)} audio files")
        # print(f"DEBUG: tokenizers = {[t.name for t in self.tokenizers]}")

        all_results = {}

        for tokenizer in self.tokenizers:
            print(f"\n--- {tokenizer.name} (codebooks={tokenizer.n_codebooks}, sr={tokenizer.sample_rate}) ---")
            tok_results = []

            for fpath in tqdm(audio_files, desc=tokenizer.name):
                try:
                    result = self.evaluate_single(tokenizer, fpath)
                    result["file"] = os.path.basename(fpath)
                    tok_results.append(result)
                except Exception as e:
                    print(f"  Error on {fpath}: {e}")
                    continue

            if tok_results:
                df = pd.DataFrame(tok_results)
                all_results[tokenizer.name] = df

                # save per-tokenizer results
                csv_path = self.output_dir / f"{tokenizer.name}_results.csv"
                df.to_csv(csv_path, index=False)
                print(f"  Saved to {csv_path}")

                # print summary
                print(f"  PESQ: {df['pesq'].mean():.3f} +/- {df['pesq'].std():.3f}")
                print(f"  STOI: {df['stoi'].mean():.3f} +/- {df['stoi'].std():.3f}")
                print(f"  MCD:  {df['mcd'].mean():.2f} +/- {df['mcd'].std():.2f}")

        # save comparison summary
        self._save_summary(all_results)
        return all_results

    def _save_summary(self, all_results: Dict[str, pd.DataFrame]):
        summary = []
        for name, df in all_results.items():
            row = {"tokenizer": name}
            for col in ["pesq", "stoi", "mcd", "snr", "semantic_sim", "speaker_sim", "latency_s"]:
                if col in df.columns:
                    row[f"{col}_mean"] = df[col].mean()
                    row[f"{col}_std"] = df[col].std()
            summary.append(row)

        summary_df = pd.DataFrame(summary)
        summary_path = self.output_dir / "comparison_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\nSummary saved to {summary_path}")
