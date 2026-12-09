import json
from base64 import b64decode
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Literal

import tiktoken
import torch
from tiktoken.load import read_file_cached
from torch import Tensor

from qwentorch.model.config import OFFICIAL_CONFIG, TINY_CONFIG, TextConfigType

type PresetType = Literal["tiny", "official"]

PRESETS = {"tiny": TINY_CONFIG, "official": OFFICIAL_CONFIG}
DEFAULT_DATASET = Path(__file__).with_name("lantern.txt").resolve()
DEFAULT_INSTRUCTIONS = Path(__file__).with_name("lantern-instructions.jsonl").resolve()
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


@dataclass(frozen=True)
class InstructionExampleType:
    prompt: str
    response: str
    prompt_ids: list[int]
    response_ids: list[int]


def read_instructions(path: Path, config: TextConfigType, bpe: tiktoken.Encoding | None) -> tuple[list[InstructionExampleType], list[InstructionExampleType]]:
    splits: dict[str, list[InstructionExampleType]] = {"train": [], "eval": []}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            location = f"{path}:{line_number}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{location}: {error.msg}") from error
            if not isinstance(row, dict) or row.get("split") not in ("train", "eval"):
                raise ValueError(f"{location}: expected an object with split 'train' or 'eval'")
            prompt, response = row.get("prompt"), row.get("response")
            if not isinstance(prompt, str) or not prompt.strip() or not isinstance(response, str) or not response.strip():
                raise ValueError(f"{location}: prompt and response must be nonblank strings")
            # A BPE merge across this boundary would change the prefix seen at inference.
            prompt_ids = [config.bos_token_id, *encode_text(prompt, bpe)]
            response_ids = [*encode_text(response, bpe), config.eos_token_id]
            if len(prompt_ids) + len(response_ids) > config.max_position_embeddings:
                raise ValueError(f"{location}: example exceeds the {config.max_position_embeddings}-token context")
            splits[row["split"]].append(InstructionExampleType(prompt, response, prompt_ids, response_ids))
    train, held_out = splits["train"], splits["eval"]
    if not train or not held_out:
        raise ValueError(f"{path}: provide at least one train and one eval example")
    if {row.prompt for row in train}.intersection(row.prompt for row in held_out):
        raise ValueError(f"{path}: a prompt appears in both train and eval")
    return train, held_out
