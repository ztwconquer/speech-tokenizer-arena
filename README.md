# speech-tokenizer-arena

> Comparing speech tokenizers for language model applications

A benchmarking toolkit for systematically evaluating and comparing different speech tokenization methods. Designed to help researchers choose the right codec/tokenizer for their speech LM pipeline.

## Supported Tokenizers

| Tokenizer | Type | Sample Rate | Codebooks | Frame Rate |
|-----------|------|-------------|-----------|------------|
| EnCodec | Acoustic RVQ | 24 kHz | 2-32 | 75 Hz |
| SpeechTokenizer | Semantic+Acoustic RVQ | 16 kHz | 8 | 50 Hz |
| X-Codec | Joint Semantic-Acoustic | 16 kHz | 8 | 50 Hz |
| DAC | Acoustic RVQ | 16/24/44 kHz | 9-12 | varies |
| WavTokenizer | Single-codebook | 24 kHz | 1 | 75 Hz |

## Metrics

**Reconstruction Quality:**
- PESQ (Perceptual Evaluation of Speech Quality)
- STOI (Short-Time Objective Intelligibility)
- Mel Cepstral Distortion (MCD)
- Signal-to-Noise Ratio (SNR)

**Semantic Preservation:**
- HuBERT/WavLM embedding cosine similarity
- ASR roundtrip WER (encode → decode → transcribe)

**Speaker Preservation:**
- ECAPA-TDNN speaker embedding similarity

**Token Statistics:**
- Codebook entropy & utilization
- Effective bitrate
- Encoding/decoding latency (RTF)

## Install

```bash
pip install -e .
# or with all optional deps:
pip install -e ".[all]"
```

## Quick Start

1. Prepare evaluation data:
```bash
python scripts/prepare_data.py --dataset librispeech_test_clean --max-samples 200
```

2. Run evaluation:
```bash
python run_eval.py --config configs/librispeech_test.yaml --audio-dir ./data/librispeech_test_clean
```

3. Results are saved as CSV + HTML report in `./results/`.

## Bandwidth Sweep

```bash
python scripts/bandwidth_sweep.py --audio-dir ./data/librispeech_test_clean --bandwidths 1.5 3.0 6.0 12.0
```

## Latency Benchmark

```bash
python scripts/benchmark_latency.py --tokenizers encodec dac speechtokenizer --duration 5.0
```

## Adding a New Tokenizer

1. Create a wrapper in `arena/tokenizers/` that extends `BaseTokenizer`
2. Implement `encode()`, `decode()`, `load_model()`, and the properties
3. Register it in `arena/tokenizers/__init__.py`

## Notes

- For X-Codec and WavTokenizer, you need to manually clone their repos and provide checkpoint paths in the config.
- The semantic and speaker similarity metrics require GPU and will load additional models (HuBERT, ECAPA-TDNN).
- Metrics like PESQ need the `pesq` package which requires Python 3.8+.

## License

MIT
