import argparse
import csv
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from qwentorch.data import DEFAULT_DATASET, PRESETS, TOKENIZERS, PresetType, read_corpus, sample_batch
from qwentorch.model.multimodal import Qwen4ForConditionalGeneration
from qwentorch.runs import RunPathsType, create_run, plot_losses, save_checkpoint


@dataclass(frozen=True, kw_only=True)
class TrainingOptionsType:
    dataset: Path = DEFAULT_DATASET
    preset: PresetType = "tiny"
    device: str = "cpu"
    steps: int = 80
    batch_size: int = 4
    sequence_length: int = 32
    learning_rate: float = 0.003
    seed: int = 42
    slug: str | None = None
    vocab_file: Path | None = None


@torch.no_grad()
def _probe_loss(model: Qwen4ForConditionalGeneration, window: Tensor) -> float:
    model.eval()
    logits = model(window[:-1].unsqueeze(0)).logits
    return F.cross_entropy(logits.squeeze(0).float(), window[1:]).item()


def train(options: TrainingOptionsType, *, output_root: Path = Path(".")) -> RunPathsType:
    config = PRESETS[options.preset]
    if options.steps < 1 or options.batch_size < 1:
        raise ValueError("Steps and batch size must be positive")
    if not 2 <= options.sequence_length <= config.text_config.max_position_embeddings:
        raise ValueError(f"Sequence length must be between 2 and {config.text_config.max_position_embeddings}")
    if not math.isfinite(options.learning_rate) or options.learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    device = torch.device(options.device)
    if (device.type == "mps" and not torch.backends.mps.is_available()) or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Requested device is unavailable: {device}")
    corpus = read_corpus(options.dataset, options.preset, options.vocab_file)
    if corpus.numel() <= options.sequence_length:
        raise ValueError(f"Corpus is too short for --sequence-length {options.sequence_length} ({len(corpus)} tokens including boundaries)")

    torch.manual_seed(options.seed)
    generator = torch.Generator().manual_seed(options.seed)
    with device:
        model = Qwen4ForConditionalGeneration(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate)
    window = corpus[: options.sequence_length + 1].to(device)
    initial_loss = _probe_loss(model, window)
    run = create_run(output_root, options.slug if options.slug is not None else options.dataset.stem)
    print(f"Training {options.preset} on {len(corpus)} tokens using {device} for {options.steps} optimizer updates. Run {run.model_dir.name}", flush=True)

    model.train()
    next_token_losses: list[float] = []
    mtp_losses: list[float] = []
    with (run.results_dir / "metrics.csv").open("x", encoding="utf-8", newline="", buffering=1) as handle:
        writer = csv.writer(handle)
        writer.writerow(("step", "next_token_loss", "mtp_loss", "loss"))
        for step in range(1, options.steps + 1):
            inputs, targets = sample_batch(corpus, options.sequence_length, options.batch_size, generator)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(inputs.to(device), predict_multiple_tokens=True)
            assert output.mtp_logits is not None
            next_loss = F.cross_entropy(output.logits.flatten(0, 1).float(), targets.flatten())
            mtp_loss = F.cross_entropy(output.mtp_logits.flatten(0, 1).float(), targets[:, 1:].reshape(-1))
            loss = next_loss + 0.1 * mtp_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            next_token_losses.append(next_loss.item())
            mtp_losses.append(mtp_loss.item())
            writer.writerow((step, next_token_losses[-1], mtp_losses[-1], loss.item()))
            if step == 1 or step % 10 == 0 or step == options.steps:
                print(f"Step {step}/{options.steps}  next-token loss {next_token_losses[-1]:.4f}", flush=True)

    final_loss = _probe_loss(model, window)
    if not math.isfinite(final_loss):
        raise FloatingPointError("Final checkpoint has a non-finite probe loss")
    plot_losses(run.results_dir, next_token_losses, mtp_losses)
    snapshot: dict[str, object] = {
        "format_version": 1,
        "run": run.model_dir.name,
        "preset": options.preset,
        "config": asdict(config),
        "tokenizer": TOKENIZERS[options.preset],
        "step": len(next_token_losses),
        "training": {**asdict(options), "dataset": str(options.dataset), "vocab_file": str(options.vocab_file) if options.vocab_file else None},
        "probe_loss_before": initial_loss,
        "probe_loss_after": final_loss,
        "model_state_dict": model.state_dict(),
    }
    save_checkpoint(run.model_dir, snapshot)
    print(f"Fixed training window loss {initial_loss:.4f} -> {final_loss:.4f}")
    print(f"Checkpoint {run.model_dir / 'checkpoint.pt'}\nMetrics and plot {run.results_dir}")
    return run


def main() -> None:
    defaults = TrainingOptionsType()
    parser = argparse.ArgumentParser(description="Pretrain a randomly initialized Qwen4 model on UTF-8 text.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=defaults.dataset, help="UTF-8 text file")
    parser.add_argument("--preset", choices=PRESETS, default=defaults.preset, help="Model dimensions and tokenizer")
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default=defaults.device, help="PyTorch device")
    parser.add_argument("--steps", type=int, default=defaults.steps, help="Optimizer updates")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Windows per update")
    parser.add_argument("--sequence-length", type=int, default=defaults.sequence_length, help="Input tokens per window")
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate, help="AdamW learning rate")
    parser.add_argument("--seed", type=int, default=defaults.seed, help="Model initialization and sampling seed")
    parser.add_argument("--slug", help="Run name suffix (defaults to the dataset stem)")
    parser.add_argument("--vocab-file", type=Path, help="Local copy of Qwen's official tiktoken.model for offline use")
    options = TrainingOptionsType(**vars(parser.parse_args()))
    if options.device == "cpu" and options.preset == "tiny":
        torch.set_num_threads(1)
    try:
        train(options)
    except (OSError, ValueError) as error:
        parser.exit(1, f"train: {error}\n")


if __name__ == "__main__":
    main()
