import argparse
import subprocess
import sys
from contextlib import suppress
from importlib import import_module
from pathlib import Path

from tui.qwen_menu import choose


def train_command() -> list[str] | None:
    from qwentorch.data import DEFAULT_DATASET

    datasets = sorted(path for path in Path("datasets").rglob("*.txt") if path.is_file() and path.resolve() != DEFAULT_DATASET)
    labels = ["Bundled lantern.txt", *(str(path) for path in datasets)]
    while True:
        dataset = choose("Train · Choose text", labels)
        if dataset is None:
            return None
        preset = choose(f"Train · {labels[dataset]} · Choose preset to start", ["Tiny (CPU)", "Official (CPU, 114 GB for weights alone)"])
        if preset is not None:
            command = ["qwentorch.train", "--preset", ("tiny", "official")[preset]]
            if dataset:
                command.extend(["--dataset", str(datasets[dataset - 1])])
            return command


def prompt_command() -> list[str] | None:
    from qwentorch.generate import saved_checkpoints

    checkpoints = saved_checkpoints(Path("model"))
    if not checkpoints:
        print("No saved checkpoints in model/. Choose Train on text to create one.", flush=True)
        return None
    selected = choose("Prompt · Choose a checkpoint", [path.parent.name for path in checkpoints])
    if selected is None:
        return None
    # Let the terminal's line editor handle cursor movement, deletion, and pasted text.
    with suppress(ModuleNotFoundError):
        import_module("readline")
    try:
        text = input("Text to continue › ")
    except EOFError:
        return None
    return ["qwentorch.generate", "--checkpoint", str(checkpoints[selected]), "--", text]


def main() -> None:
    argparse.ArgumentParser(description="Train or prompt a Qwen4 base model in an interactive terminal.").parse_args()
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        raise SystemExit("app requires an interactive terminal. For scripts, use train or prompt.")
    try:
        while True:
            action = choose("Qwen4 · Base model", ["Train on text", "Prompt a checkpoint"], back=False)
            command = train_command() if action == 0 else prompt_command()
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
