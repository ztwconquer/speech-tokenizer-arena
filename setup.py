from setuptools import setup, find_packages

setup(
    name="speech-tokenizer-arena",
    version="0.2.0",
    description="Benchmarking toolkit for speech tokenizer comparison",
    author="Tianwei Zhang",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "numpy",
        "soundfile",
        "librosa>=0.10.0",
        "matplotlib>=3.5",
        "pandas",
        "tqdm",
        "pyyaml",
    ],
    extras_require={
        "all": [
            "pesq",
            "pystoi",
            "jiwer",
            "speechbrain",
            "transformers",
            "encodec",
            "descript-audio-codec",
        ],
    },
    entry_points={
        "console_scripts": [
            "sta-eval=run_eval:main",
        ],
    },
)
