from base64 import b64decode
from hashlib import sha256
from pathlib import Path
from typing import Literal

import tiktoken
import torch
from tiktoken.load import read_file_cached
from torch import Tensor

from qwentorch.model.config import OFFICIAL_CONFIG, TINY_CONFIG

type PresetType = Literal["tiny", "official"]

PRESETS = {"tiny": TINY_CONFIG, "official": OFFICIAL_CONFIG}
DEFAULT_DATASET = Path(__file__).with_name("lantern.txt").resolve()
QWEN_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
QWEN_VOCAB_URL = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{QWEN_REVISION}/tiktoken.model"
QWEN_VOCAB_SHA256 = "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315"
TOKENIZERS = {"tiny": "utf8-bytes-v1", "official": f"Qwen/Qwen4-35B-A3B@{QWEN_REVISION}"}


def official_encoding(vocab_file: Path | None = None) -> tiktoken.Encoding:
    # The published pre-tokenization pattern for ordinary text. Protocol markers stay literal.
    pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    table = vocab_file.read_bytes() if vocab_file is not None else read_file_cached(QWEN_VOCAB_URL, expected_hash=QWEN_VOCAB_SHA256)
    if sha256(table).hexdigest() != QWEN_VOCAB_SHA256:
        raise ValueError("Official tokenizer vocabulary has the wrong SHA-256 digest")
    ranks: dict[bytes, int] = {}
    for line in table.splitlines():
        token, rank = line.split()
        ranks[b64decode(token)] = int(rank)
    return tiktoken.Encoding(name="qwen4-base-text", pat_str=pattern, mergeable_ranks=ranks, special_tokens={})


def text_bpe(preset: PresetType, vocab_file: Path | None = None) -> tiktoken.Encoding | None:
    if preset == "official":
        return official_encoding(vocab_file)
    if vocab_file is not None:
        raise ValueError("--vocab-file applies to the official preset")
    return None


def encode_text(text: str, bpe: tiktoken.Encoding | None) -> list[int]:
    return list(text.encode("utf-8")) if bpe is None else bpe.encode_ordinary(text)


def read_corpus(path: Path, preset: PresetType, vocab_file: Path | None = None) -> Tensor:
    text = path.read_bytes().decode("utf-8")
    if not text:
        raise ValueError("The training corpus is empty")
    ids = encode_text(text, text_bpe(preset, vocab_file))
    config = PRESETS[preset].text_config
    return torch.tensor([config.bos_token_id, *ids, config.eos_token_id], dtype=torch.long)


def sample_batch(corpus: Tensor, sequence_length: int, batch_size: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    if sequence_length < 1 or batch_size < 1:
        raise ValueError("Sequence length and batch size must be positive")
    if corpus.numel() <= sequence_length:
        raise ValueError(f"Corpus is too short: {corpus.numel()} tokens for a window of {sequence_length + 1}")
    windows = corpus.unfold(0, sequence_length + 1, 1)
    starts = torch.randint(len(windows), (batch_size,), generator=generator)
    batch = windows[starts]
    return batch[:, :-1], batch[:, 1:]
