"""Download and prepare evaluation datasets."""
import argparse
from arena.data.prepare import prepare_dataset, DATASET_CONFIGS


def main():
    parser = argparse.ArgumentParser(description="Prepare evaluation dataset")
    parser.add_argument("--dataset", choices=list(DATASET_CONFIGS.keys()),
                        default="librispeech_test_clean")
    parser.add_argument("--output-dir", default="./data")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--sr", type=int, default=16000)
    args = parser.parse_args()

    path = prepare_dataset(args.dataset, args.output_dir, args.max_samples, args.sr)
    print(f"Data ready at: {path}")


if __name__ == "__main__":
    main()
