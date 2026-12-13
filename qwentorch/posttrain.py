import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from pickle import UnpicklingError

import tiktoken
import torch
from torch import Tensor
from torch.nn import functional as F

from qwentorch.data import DEFAULT_INSTRUCTIONS, TOKENIZERS, InstructionExampleType, read_instructions, text_bpe
from qwentorch.generate import greedy_tokens, load_checkpoint
from qwentorch.model.multimodal import Qwen4ForConditionalGeneration
from qwentorch.runs import RunPathsType, create_run, plot_losses, save_checkpoint


@dataclass(frozen=True, kw_only=True)
class PosttrainingOptionsType:
    checkpoint: Path
    dataset: Path = DEFAULT_INSTRUCTIONS
    epochs: int = 12
    steps: int | None = None
    learning_rate: float = 0.001
    seed: int = 42
    device: str = "cpu"
    max_new_tokens: int = 32
    vocab_file: Path | None = None


def response_loss(model: Qwen4ForConditionalGeneration, example: InstructionExampleType) -> Tensor:
    device = model.language_model.embed_tokens.weight.device
    sequence = torch.tensor([example.prompt_ids + example.response_ids], device=device)
    logits = model(sequence[:, :-1]).logits
    # The final prompt position predicts the first answer token.
    boundary = len(example.prompt_ids)
    return F.cross_entropy(logits[0, boundary - 1 :].float(), sequence[0, boundary:])


@dataclass(frozen=True)
class PredictionType:
    text: str
    ended_with_eos: bool
    exact_match: bool


def evaluate(model: Qwen4ForConditionalGeneration, examples: list[InstructionExampleType], bpe: tiktoken.Encoding | None, max_new_tokens: int) -> list[PredictionType]:
    model.eval()
    predictions: list[PredictionType] = []
    text_vocab_size = 256 if bpe is None else bpe.n_vocab
    for example in examples:
        ids = list(greedy_tokens(model, example.prompt_ids, text_vocab_size=text_vocab_size, max_new_tokens=max_new_tokens))
        ended_with_eos = bool(ids) and ids[-1] == model.config.text_config.eos_token_id
        if ended_with_eos:
            ids.pop()
        raw = bytes(ids) if bpe is None else bpe.decode_bytes(ids)
        exact_match = ended_with_eos and raw == example.response.encode("utf-8")
        predictions.append(PredictionType(raw.decode("utf-8", errors="backslashreplace"), ended_with_eos, exact_match))
    return predictions


def posttrain(options: PosttrainingOptionsType, *, output_root: Path = Path(".")) -> RunPathsType:
    if options.steps is not None and options.steps < 1:
        raise ValueError("Steps must be positive")
    if options.epochs < 1 or options.max_new_tokens < 1:
        raise ValueError("Epochs and evaluation token budget must be positive")
    if not math.isfinite(options.learning_rate) or options.learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")

    # Optimizer updates need their own storage, independent of the parent file.
    model, preset = load_checkpoint(options.checkpoint, options.device, mmap=False)
    bpe = text_bpe(preset, options.vocab_file)
    train, held_out = read_instructions(options.dataset, model.config.text_config, bpe)
    total_steps = options.steps if options.steps is not None else options.epochs * len(train)
    epochs = (total_steps + len(train) - 1) // len(train)
    run = create_run(output_root, f"{options.dataset.stem}-sft")
    print(
        f"Tuning {preset} from {options.checkpoint} for {total_steps} optimizer updates. "
        f"{len(train)} training examples, {len(held_out)} held out. Run {run.model_dir.name}",
        flush=True,
    )
    before = evaluate(model, held_out, bpe, options.max_new_tokens)

    torch.manual_seed(options.seed)
    generator = torch.Generator().manual_seed(options.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate)
    model.train()
    losses: list[float] = []
    with (run.results_dir / "metrics.csv").open("x", encoding="utf-8", newline="", buffering=1) as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", "epoch", "response_loss"))
        for epoch in range(1, epochs + 1):
            epoch_steps = min(len(train), total_steps - len(losses))
            for index in torch.randperm(len(train), generator=generator)[:epoch_steps].tolist():
                optimizer.zero_grad(set_to_none=True)
                loss = response_loss(model, train[index])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite response loss at step {len(losses) + 1}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.item())
                writer.writerow((len(losses), epoch, losses[-1]))
            mean_loss = sum(losses[-epoch_steps:]) / epoch_steps
            print(f"Epoch {epoch}/{epochs}  Step {len(losses)}/{total_steps}  mean response loss {mean_loss:.4f}", flush=True)

    after = evaluate(model, held_out, bpe, options.max_new_tokens)
    parent = str(options.checkpoint.resolve())
    report = {
        "base_checkpoint": parent,
        "tuned_run": run.model_dir.name,
        "max_new_tokens": options.max_new_tokens,
        "examples": [
            {"prompt": example.prompt, "expected": example.response, "base": asdict(base), "tuned": asdict(tuned)}
            for example, base, tuned in zip(held_out, before, after, strict=True)
        ],
    }
    (run.results_dir / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot_losses(run.results_dir, losses)
    save_checkpoint(
        run.model_dir,
        {
            "format_version": 1,
            "stage": "sft",
            "base_checkpoint": parent,
            "run": run.model_dir.name,
            "preset": preset,
            "config": asdict(model.config),
            "tokenizer": TOKENIZERS[preset],
            "step": len(losses),
            "training": {**asdict(options), "dataset": str(options.dataset), "checkpoint": parent, "vocab_file": str(options.vocab_file) if options.vocab_file else None},
            "model_state_dict": model.state_dict(),
        },
    )
    print(f"Held-out exact matches: base {sum(p.exact_match for p in before)}/{len(before)}, tuned {sum(p.exact_match for p in after)}/{len(after)}")
    print(f"Checkpoint {run.model_dir / 'checkpoint.pt'}\nComparison {run.results_dir / 'comparison.json'}")
    return run


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Supervise answer tokens from a saved checkpoint and compare held-out completions.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Starting checkpoint file")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_INSTRUCTIONS, help="Instruction JSONL with train and eval splits")
    parser.add_argument("--epochs", type=int, default=PosttrainingOptionsType.epochs, help="Passes through the training split")
    parser.add_argument("--steps", type=int, help="Total optimizer updates (overrides the epoch budget)")
    parser.add_argument("--learning-rate", type=float, default=PosttrainingOptionsType.learning_rate, help="AdamW learning rate")
    parser.add_argument("--seed", type=int, default=PosttrainingOptionsType.seed, help="Training shuffle seed")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=PosttrainingOptionsType.device, help="PyTorch device")
    parser.add_argument("--max-new-tokens", type=int, default=PosttrainingOptionsType.max_new_tokens, help="Greedy evaluation budget, including end of text")
    parser.add_argument("--vocab-file", type=Path, help="Local copy of Qwen's official tiktoken.model for offline use")
    options = PosttrainingOptionsType(**vars(parser.parse_args()))
    try:
        posttrain(options)
    except (OSError, ValueError, RuntimeError, FloatingPointError, EOFError, UnpicklingError) as error:
        parser.exit(1, f"posttrain: {error}\n")


if __name__ == "__main__":
    main()
