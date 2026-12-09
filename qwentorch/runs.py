import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import torch
from matplotlib.figure import Figure


@dataclass(frozen=True)
class RunPathsType:
    model_dir: Path
    results_dir: Path


def create_run(root: Path, slug: str) -> RunPathsType:
    slug = re.sub(r"[\W_]+", "-", slug.lower()).strip("-")
    if not slug:
        raise ValueError("Run name must contain a letter or digit")
    base = f"{datetime.now():%Y%m%d_%H%M%S}-{slug}"
    model_root, results_root = root / "model", root / "results"
    model_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)
    attempt = 0
    while True:
        attempt += 1
        name = base if attempt == 1 else f"{base}-{attempt}"
        model_dir, results_dir = model_root / name, results_root / name
        try:
            model_dir.mkdir()
        except FileExistsError:
            continue
        try:
            results_dir.mkdir()
        except FileExistsError:
            model_dir.rmdir()
            continue
        except OSError:
            model_dir.rmdir()
            raise
        return RunPathsType(model_dir, results_dir)


def plot_losses(results_dir: Path, next_token_losses: list[float], mtp_losses: list[float] | None = None) -> None:
    steps = range(1, len(next_token_losses) + 1)
    figure = Figure(figsize=(7, 4), layout="constrained")
    axes = figure.subplots()
    axes.plot(steps, next_token_losses, label="Response and end of text" if mtp_losses is None else "Next token")
    if mtp_losses is not None:
        axes.plot(steps, mtp_losses, label="Two tokens ahead")
    axes.set(xlabel="Optimizer step", ylabel="Cross-entropy (nats per token)", title="Training loss")
    axes.legend()
    figure.savefig(results_dir / "loss.png")


def save_checkpoint(model_dir: Path, snapshot: dict[str, object]) -> None:
    # A reader can discover checkpoint.pt only after torch.save has finished writing it.
    temporary = model_dir / "checkpoint.pt.tmp"
    try:
        torch.save(snapshot, temporary)
        temporary.replace(model_dir / "checkpoint.pt")
    finally:
        temporary.unlink(missing_ok=True)
