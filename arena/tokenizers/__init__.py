from .base import BaseTokenizer
from .encodec_wrapper import EnCodecTokenizer
from .speechtokenizer_wrapper import SpeechTokenizerWrapper
from .xcodec_wrapper import XCodecTokenizer

TOKENIZER_REGISTRY = {
    "encodec": EnCodecTokenizer,
    "speechtokenizer": SpeechTokenizerWrapper,
    "xcodec": XCodecTokenizer,
}


def get_tokenizer(name: str, **kwargs) -> BaseTokenizer:
    if name not in TOKENIZER_REGISTRY:
        raise ValueError(f"Unknown tokenizer: {name}. Available: {list(TOKENIZER_REGISTRY.keys())}")
    return TOKENIZER_REGISTRY[name](**kwargs)
