"""CLI for running tokenizer comparisons."""
import argparse
import yaml
from arena.runner import ArenaRunner


def main():
    parser = argparse.ArgumentParser(description="Speech Tokenizer Arena")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--audio-dir", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="./results")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-semantic", action="store_true",
                        help="Skip semantic similarity (faster)")
    parser.add_argument("--no-speaker", action="store_true",
                        help="Skip speaker similarity")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    tokenizer_configs = config.get("tokenizers", [])
    if not tokenizer_configs:
        print("No tokenizers specified in config!")
        return

    runner = ArenaRunner(
        audio_dir=args.audio_dir,
        tokenizer_configs=tokenizer_configs,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        device=args.device,
    )

    runner.run(
        compute_semantic=not args.no_semantic,
        compute_speaker=not args.no_speaker,
    )


if __name__ == "__main__":
    main()
