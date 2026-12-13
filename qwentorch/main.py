import argparse
import subprocess
import sys
from contextlib import suppress
from importlib import import_module
from pathlib import Path

from tui.qwen_menu import choose


def choose_dataset(title: str, bundled: Path) -> Path | None:
    files = sorted(path for path in Path("datasets").rglob(f"*{bundled.suffix}") if path.is_file() and path.resolve() != bundled)
    choices = [bundled, *files]
    index = choose(title, [f"Bundled {bundled.name}", *(str(path) for path in files)])
    return choices[index] if index is not None else None


def step_arguments(default: str) -> list[str] | None:
    while True:
        try:
            value = input(f"Optimizer updates [Enter for {default}] › ").strip()
            if not value:
                return []
            steps = int(value)
            if steps > 0:
                return ["--steps", str(steps)]
        except EOFError:
            return None
        except ValueError:
            pass
        print("Enter a positive integer.")


def train_command() -> list[str] | None:
    from qwentorch.data import DEFAULT_DATASET
    from qwentorch.train import TrainingOptionsType

    while True:
        dataset = choose_dataset("Train · Choose text", DEFAULT_DATASET)
        if dataset is None:
            return None
        preset = choose(f"Train · {dataset.name} · Choose preset", ["Tiny (CPU)", "Official (CPU, 114 GB for weights alone)"])
        if preset is not None:
            command = ["qwentorch.train", "--preset", ("tiny", "official")[preset]]
            if dataset != DEFAULT_DATASET:
                command.extend(["--dataset", str(dataset)])
            steps = step_arguments(str(TrainingOptionsType.steps))
            return [*command, *steps] if steps is not None else None


def choose_checkpoint(title: str) -> Path | None:
    from qwentorch.generate import saved_checkpoints

    checkpoints = saved_checkpoints(Path("model"))
    if not checkpoints:
        print("No saved checkpoints in model/. Choose Train on text to create one.", flush=True)
        return None
    selected = choose(title, [path.parent.name for path in checkpoints])
    return checkpoints[selected] if selected is not None else None


def prompt_command() -> list[str] | None:
    checkpoint = choose_checkpoint("Prompt · Choose a checkpoint")
    if checkpoint is None:
        return None
    # Let the terminal's line editor handle cursor movement, deletion, and pasted text.
    with suppress(ModuleNotFoundError):
        import_module("readline")
    try:
        text = input("Text to continue › ")
    except EOFError:
        return None
    return ["qwentorch.generate", "--checkpoint", str(checkpoint), "--", text]


def posttrain_command() -> list[str] | None:
    from qwentorch.data import DEFAULT_INSTRUCTIONS
    from qwentorch.posttrain import PosttrainingOptionsType

    while True:
        checkpoint = choose_checkpoint("Instruction tuning · Choose a starting checkpoint")
        if checkpoint is None:
            return None
        dataset = choose_dataset("Instruction tuning · Choose training and evaluation pairs", DEFAULT_INSTRUCTIONS)
        if dataset is not None:
            steps = step_arguments(f"{PosttrainingOptionsType.epochs} epochs")
            if steps is None:
                return None
            return ["qwentorch.posttrain", "--checkpoint", str(checkpoint), "--dataset", str(dataset), *steps]


def main() -> None:
    argparse.ArgumentParser(description="Pretrain, prompt, or instruction-tune a Qwen4 model in an interactive terminal.").parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("app requires an interactive terminal. For scripts, use train or prompt.")
    try:
        while True:
            action = choose("Qwen4", ["Train on text", "Prompt a checkpoint", "Instruction tuning"], back=False)
            if action is None:
                continue
            command = (train_command, prompt_command, posttrain_command)[action]()
            if command is None:
                continue
            result = subprocess.run([sys.executable, "-m", *command])
            if result.returncode in (-2, 130):
                raise KeyboardInterrupt
            if result.returncode:
                print(f"Command exited with status {result.returncode}.", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
