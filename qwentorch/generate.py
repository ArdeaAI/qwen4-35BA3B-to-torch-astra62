import argparse
import sys
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from pickle import UnpicklingError

import torch

from qwentorch.data import PRESETS, TOKENIZERS, PresetType, encode_text, text_bpe
from qwentorch.model.multimodal import Qwen4ForConditionalGeneration


def saved_checkpoints(model_dir: Path) -> list[Path]:
    files = (path for path in model_dir.glob("*/checkpoint.pt") if path.is_file())
    return sorted(files, key=lambda path: (path.stat().st_mtime_ns, path), reverse=True)


def latest_checkpoint(model_dir: Path) -> Path:
    checkpoints = saved_checkpoints(model_dir)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint under {model_dir}. Run 'uv run train' or pass --checkpoint PATH.")
    return checkpoints[0]


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[Qwen4ForConditionalGeneration, PresetType]:
    snapshot = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if not isinstance(snapshot, dict) or snapshot.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format. Expected a version 1 training snapshot.")
    preset = snapshot.get("preset")
    if preset not in ("tiny", "official"):
        raise ValueError(f"Unknown checkpoint preset: {preset!r}")
    config = PRESETS[preset]
    if snapshot.get("tokenizer") != TOKENIZERS[preset] or snapshot.get("config") != asdict(config):
        raise ValueError(f"Checkpoint config or tokenizer does not match the {preset} preset")
    state = snapshot.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint is missing the model state dictionary")
    # Allocate only the architecture. The checkpoint supplies the actual tensor storage.
    with torch.device("meta"):
        model = Qwen4ForConditionalGeneration(config)
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval(), preset


@torch.inference_mode()
def greedy_tokens(model: Qwen4ForConditionalGeneration, prompt_ids: list[int], *, text_vocab_size: int, max_new_tokens: int) -> Iterator[int]:
    config = model.config.text_config
    remaining = config.max_position_embeddings - len(prompt_ids)
    if not prompt_ids or remaining < 0:
        raise ValueError(f"Prompt including its beginning token must fit the {config.max_position_embeddings}-token context")
    if max_new_tokens < 0:
        raise ValueError("--max-new-tokens must be nonnegative")
    device = model.language_model.embed_tokens.weight.device
    prefix = torch.tensor([prompt_ids], device=device)
    for _ in range(min(remaining, max_new_tokens)):
        logits = model(prefix).logits[0, -1]
        # Only ordinary text and end-of-text are valid continuations of this corpus.
        scores = torch.cat((logits[:text_vocab_size], logits[config.eos_token_id : config.eos_token_id + 1]))
        if not torch.isfinite(scores).all():
            raise ValueError("The checkpoint produced non-finite next-token scores")
        choice = int(scores.argmax().item())
        token = config.eos_token_id if choice == text_vocab_size else choice
        yield token
        if token == config.eos_token_id:
            break
        prefix = torch.cat((prefix, prefix.new_tensor([[token]])), dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Continue text from a saved Qwen4 base checkpoint using greedy decoding.")
    parser.add_argument("text", help="Text prefix to continue (an empty string starts at the beginning token)")
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint file (default: most recently saved under model/)")
    parser.add_argument("--max-new-tokens", type=int, default=32, help="Maximum number of new tokens (default: 32)")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu", help="Device for inference (default: cpu)")
    parser.add_argument("--trace", action="store_true", help="Show each selected token ID and its bytes on stderr")
    parser.add_argument("--vocab-file", type=Path, help="Local copy of the official tiktoken.model for offline use")
    args = parser.parse_args()
    try:
        checkpoint = args.checkpoint or latest_checkpoint(Path("model"))
        if (args.device == "mps" and not torch.backends.mps.is_available()) or (args.device == "cuda" and not torch.cuda.is_available()):
            raise ValueError(f"Requested device is unavailable: {args.device}")
        model, preset = load_checkpoint(checkpoint, args.device)
        if preset == "tiny" and args.device == "cpu":
            torch.set_num_threads(1)
        bpe = text_bpe(preset, args.vocab_file)
        config = model.config.text_config
        prompt_ids = [config.bos_token_id, *encode_text(args.text, bpe)]
        print(f"Checkpoint {checkpoint} ({preset})", file=sys.stderr)
        continuation = bytearray()
        text_vocab_size = 256 if bpe is None else bpe.n_vocab
        tokens = greedy_tokens(model, prompt_ids, text_vocab_size=text_vocab_size, max_new_tokens=args.max_new_tokens)
        for step, token in enumerate(tokens, start=1):
            if token == config.eos_token_id:
                if args.trace:
                    print(f"{step:3}  {token:6}  <end of text>", file=sys.stderr)
                break
            piece = bytes([token]) if bpe is None else bpe.decode_single_token_bytes(token)
            if args.trace:
                print(f"{step:3}  {token:6}  {piece!r}", file=sys.stderr)
            continuation.extend(piece)
        print(args.text + continuation.decode("utf-8", errors="backslashreplace"))
    except (OSError, ValueError, RuntimeError, EOFError, UnpicklingError) as error:
        parser.exit(1, f"prompt: {error}\n")


if __name__ == "__main__":
    main()
