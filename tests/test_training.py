import csv
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from qwentorch.data import official_encoding, read_corpus, sample_batch
from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.multimodal import Qwen4ForConditionalGeneration
from qwentorch.runs import create_run
from qwentorch.train import TrainingOptionsType, train


def test_utf8_corpus_and_shifted_windows(tmp_path: Path) -> None:
    dataset = tmp_path / "example.txt"
    dataset.write_bytes("aé\r\n".encode())
    corpus = read_corpus(dataset, "tiny")
    assert corpus.tolist() == [500, 97, 195, 169, 13, 10, 500]
    inputs, targets = sample_batch(corpus, 6, 2, torch.Generator().manual_seed(1))
    assert torch.equal(inputs[0], corpus[:-1])
    assert torch.equal(targets[1], corpus[1:])
    with pytest.raises(ValueError, match="too short"):
        sample_batch(corpus, 7, 1, torch.Generator())
    dataset.write_bytes(b"\xff")
    with pytest.raises(UnicodeDecodeError):
        read_corpus(dataset, "tiny")


def test_offline_vocabulary_must_match_qwen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = tmp_path / "tiktoken.model"
    vocab.write_bytes(b"YQ== 0\n")
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", "")
    with pytest.raises(ValueError, match="SHA-256"):
        official_encoding(vocab)


def test_run_names_preserve_existing_outputs(tmp_path: Path) -> None:
    name = "20261201_123000-lantern"
    occupied = tmp_path / "results" / name
    occupied.mkdir(parents=True)
    with patch("qwentorch.runs.datetime") as clock:
        clock.now.return_value = datetime(2026, 12, 1, 12, 30)
        first = create_run(tmp_path, "Lantern")
        second = create_run(tmp_path, "Lantern")
    assert occupied.is_dir() and not (tmp_path / "model" / name).exists()
    assert first.model_dir.name == first.results_dir.name == f"{name}-2"
    assert second.model_dir.name == second.results_dir.name == f"{name}-3"
    assert all(path.is_dir() for path in (first.model_dir, first.results_dir, second.model_dir, second.results_dir))


def test_pretraining_saves_reloadable_final_weights(tmp_path: Path) -> None:
    dataset = tmp_path / "ring.txt"
    dataset.write_text("red green blue\n" * 12, encoding="utf-8")
    options = TrainingOptionsType(dataset=dataset, steps=2, sequence_length=8, batch_size=2)
    run = train(options, output_root=tmp_path)
    snapshot = torch.load(run.model_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    assert snapshot["step"] == 2 and snapshot["preset"] == "tiny"
    restored = Qwen4ForConditionalGeneration(TINY_CONFIG).eval()
    restored.load_state_dict(snapshot["model_state_dict"], strict=True)
    window = read_corpus(dataset, "tiny")[:9]
    with torch.no_grad():
        logits = restored(window[:-1].unsqueeze(0)).logits.squeeze(0)
    assert F.cross_entropy(logits, window[1:]).item() == pytest.approx(snapshot["probe_loss_after"], abs=1e-5)
    with (run.results_dir / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["step"]) for row in rows] == [1, 2]
    assert (run.results_dir / "loss.png").read_bytes().startswith(b"\x89PNG")
