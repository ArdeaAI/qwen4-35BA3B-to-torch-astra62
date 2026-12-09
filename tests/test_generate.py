import os
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import Tensor

from qwentorch.data import TOKENIZERS
from qwentorch.generate import greedy_tokens, latest_checkpoint, load_checkpoint
from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import DecoderOutputType
from qwentorch.model.multimodal import Qwen4ForConditionalGeneration


def test_latest_checkpoint_ignores_incomplete_runs(tmp_path: Path) -> None:
    incomplete = tmp_path / "unfinished"
    incomplete.mkdir()
    (incomplete / "checkpoint.pt.tmp").touch()
    with pytest.raises(FileNotFoundError, match="uv run train"):
        latest_checkpoint(tmp_path)
    complete = tmp_path / "finished"
    complete.mkdir()
    checkpoint = complete / "checkpoint.pt"
    checkpoint.touch()
    older = tmp_path / "other" / "checkpoint.pt"
    older.parent.mkdir()
    older.touch()
    os.utime(older, ns=(1, 1))
    assert latest_checkpoint(tmp_path) == checkpoint


def test_load_checkpoint_restores_logits_and_checks_tokenizer(tmp_path: Path) -> None:
    model = Qwen4ForConditionalGeneration(TINY_CONFIG).eval()
    ids = torch.tensor([[500, 65, 66]])
    checkpoint = tmp_path / "checkpoint.pt"
    snapshot = {"format_version": 1, "config": asdict(TINY_CONFIG), "preset": "tiny", "tokenizer": TOKENIZERS["tiny"], "model_state_dict": model.state_dict()}
    torch.save(snapshot, checkpoint)
    restored, preset = load_checkpoint(checkpoint)
    assert preset == "tiny" and not restored.training
    with torch.inference_mode():
        torch.testing.assert_close(restored(ids).logits, model(ids).logits, rtol=0, atol=0)
    bad_checkpoint = tmp_path / "wrong-tokenizer.pt"
    torch.save({**snapshot, "tokenizer": TOKENIZERS["official"]}, bad_checkpoint)
    with pytest.raises(ValueError, match="tokenizer"):
        load_checkpoint(bad_checkpoint)


def test_greedy_feedback_eos_and_context_limit() -> None:
    model = Qwen4ForConditionalGeneration(TINY_CONFIG).eval()
    eos = TINY_CONFIG.text_config.eos_token_id
    calls = []

    def forward(ids: Tensor) -> DecoderOutputType:
        calls.append(ids[0].tolist())
        logits = torch.zeros(1, ids.shape[1], 512)
        logits[:, :, 300] = 100  # Unused tiny vocabulary row.
        logits[:, :-1, 90] = 50
        logits[:, -1, 66 if ids[0, -1].item() == 65 else eos] = 10
        return DecoderOutputType(logits, None)

    with patch.object(model, "forward", side_effect=forward):
        assert list(greedy_tokens(model, [eos, 65], text_vocab_size=256, max_new_tokens=5)) == [66, eos]
        assert calls == [[eos, 65], [eos, 65, 66]]
        limit = TINY_CONFIG.text_config.max_position_embeddings
        assert list(greedy_tokens(model, [65] * (limit - 1), text_vocab_size=256, max_new_tokens=5)) == [66]
        with pytest.raises(ValueError, match="context"):
            list(greedy_tokens(model, [65] * (limit + 1), text_vocab_size=256, max_new_tokens=1))
