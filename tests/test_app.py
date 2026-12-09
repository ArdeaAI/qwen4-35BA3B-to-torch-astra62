from pathlib import Path
from unittest.mock import patch

import pytest

from qwentorch.main import prompt_command, train_command


def test_training_menu_selects_dataset_and_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    dataset = Path("datasets/short stories.txt")
    dataset.parent.mkdir()
    dataset.touch()
    with patch("qwentorch.main.choose", side_effect=[1, None, 1, 0]):
        assert train_command() == ["qwentorch.train", "--preset", "tiny", "--dataset", str(dataset)]
    with patch("qwentorch.main.choose", side_effect=[0, 1]):
        assert train_command() == ["qwentorch.train", "--preset", "official"]


def test_prompt_menu_passes_literal_text_to_selected_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert prompt_command() is None
    checkpoint = Path("model/a run/checkpoint.pt")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    with patch("qwentorch.main.choose", return_value=0), patch("builtins.input", return_value="--q a $b"):
        assert prompt_command() == ["qwentorch.generate", "--checkpoint", str(checkpoint), "--", "--q a $b"]
