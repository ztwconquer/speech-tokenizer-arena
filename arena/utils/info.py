"""Utility to print tokenizer info and compare properties."""
from typing import List
from ..tokenizers import BaseTokenizer


def print_tokenizer_info(tokenizer: BaseTokenizer):
    """Print key properties of a tokenizer."""
    print(f"{'='*40}")
    print(f"Tokenizer: {tokenizer.name}")
    print(f"  Sample rate:  {tokenizer.sample_rate} Hz")
    print(f"  Frame rate:   {tokenizer.frame_rate:.1f} Hz")
    print(f"  Codebooks:    {tokenizer.n_codebooks}")
    print(f"  Device:       {tokenizer.device}")
    print(f"{'='*40}")


def compare_tokenizer_props(tokenizers: List[BaseTokenizer]) -> dict:
    """Create a comparison table of tokenizer properties."""
    rows = []
    for tok in tokenizers:
        rows.append({
            "name": tok.name,
            "sample_rate": tok.sample_rate,
            "frame_rate": tok.frame_rate,
            "n_codebooks": tok.n_codebooks,
            "tokens_per_sec": tok.frame_rate * tok.n_codebooks,
        })
    return rows
