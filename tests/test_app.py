from pathlib import Path
from unittest.mock import patch

import pytest

from qwentorch.main import posttrain_command, prompt_command, train_command


def test_training_menu_selects_dataset_and_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    dataset = Path("datasets/short stories.txt")
    dataset.parent.mkdir()
    dataset.touch()
    with patch("qwentorch.main.choose", side_effect=[1, None, 1, 0]), patch("builtins.input", return_value=""):
        assert train_command() == ["qwentorch.train", "--preset", "tiny", "--dataset", str(dataset)]
    with patch("qwentorch.main.choose", side_effect=[0, 1]), patch("builtins.input", side_effect=["0", "abc", "37"]):
        assert train_command() == ["qwentorch.train", "--preset", "official", "--steps", "37"]


def test_prompt_menu_passes_literal_text_to_selected_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert prompt_command() is None
    checkpoint = Path("model/a run/checkpoint.pt")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    with patch("qwentorch.main.choose", return_value=0), patch("builtins.input", return_value="--q a $b"):
        assert prompt_command() == ["qwentorch.generate", "--checkpoint", str(checkpoint), "--", "--q a $b"]


def test_instruction_menu_uses_selected_checkpoint_and_pairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    parent = Path("model/base/checkpoint.pt")
    parent.parent.mkdir(parents=True)
    parent.touch()
    pairs = Path("datasets/pairs.jsonl")
    pairs.parent.mkdir()
    pairs.touch()
    with patch("qwentorch.main.choose", side_effect=[0, None, 0, 1]), patch("builtins.input", return_value=""):
        assert posttrain_command() == ["qwentorch.posttrain", "--checkpoint", str(parent), "--dataset", str(pairs)]
    with patch("qwentorch.main.choose", side_effect=[0, 1]), patch("builtins.input", side_effect=["-1", "1.5", "37"]):
        assert posttrain_command() == ["qwentorch.posttrain", "--checkpoint", str(parent), "--dataset", str(pairs), "--steps", "37"]
