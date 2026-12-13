import csv
import json
from dataclasses import asdict
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from qwentorch.data import TOKENIZERS, read_instructions
from qwentorch.generate import load_checkpoint
from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import DecoderOutputType
from qwentorch.model.multimodal import Qwen4ForConditionalGeneration
from qwentorch.posttrain import PosttrainingOptionsType, evaluate, posttrain, response_loss


def write_pairs(path: Path, second_prompt: str = "B?") -> None:
    rows = [{"split": "train", "prompt": "A?", "response": " é"}, {"split": "eval", "prompt": second_prompt, "response": " B"}]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")


def test_only_answer_and_eos_positions_contribute_to_loss(tmp_path: Path) -> None:
    dataset = tmp_path / "pairs.jsonl"
    write_pairs(dataset)
    train, held_out = read_instructions(dataset, TINY_CONFIG.text_config, None)
    example = train[0]
    assert example.prompt_ids == [500, 65, 63] and example.response_ids == [32, 195, 169, 500]
    assert [item.prompt for item in held_out] == ["B?"]
    model = Qwen4ForConditionalGeneration(TINY_CONFIG)
    logits = torch.zeros(1, 6, 512, requires_grad=True)
    with patch.object(model, "forward", return_value=DecoderOutputType(logits, None)) as forward:
        response_loss(model, example).backward()
    assert forward.call_args.args[0].tolist() == [[500, 65, 63, 32, 195, 169]]
    assert logits.grad is not None
    assert logits.grad[0, :2].count_nonzero() == 0
    assert logits.grad[0, 2:].argmin(-1).tolist() == example.response_ids


def test_rejects_training_prompts_in_evaluation(tmp_path: Path) -> None:
    dataset = tmp_path / "pairs.jsonl"
    write_pairs(dataset, second_prompt="A?")
    with pytest.raises(ValueError, match="both"):
        read_instructions(dataset, TINY_CONFIG.text_config, None)


def test_tuning_preserves_parent_and_saves_comparison(tmp_path: Path) -> None:
    checkpoint = tmp_path / "base.pt"
    model = Qwen4ForConditionalGeneration(TINY_CONFIG)
    torch.save({"format_version": 1, "preset": "tiny", "config": asdict(TINY_CONFIG), "tokenizer": TOKENIZERS["tiny"], "model_state_dict": model.state_dict()}, checkpoint)
    original = checkpoint.read_bytes()
    dataset = tmp_path / "pairs.jsonl"
    write_pairs(dataset)
    run = posttrain(PosttrainingOptionsType(checkpoint=checkpoint, dataset=dataset, epochs=1, max_new_tokens=2), output_root=tmp_path)
    assert checkpoint.read_bytes() == original
    tuned, preset = load_checkpoint(run.model_dir / "checkpoint.pt")
    assert preset == "tiny" and not torch.equal(tuned.language_model.lm_head.weight, model.language_model.lm_head.weight)
    report = json.loads((run.results_dir / "comparison.json").read_text())
    assert report["base_checkpoint"] == str(checkpoint)
    assert [(row["prompt"], row["expected"]) for row in report["examples"]] == [("B?", " B")]
    _, held_out = read_instructions(dataset, TINY_CONFIG.text_config, None)
    for stage, restored in (("base", model), ("tuned", tuned)):
        (prediction,) = evaluate(restored, held_out, None, max_new_tokens=2)
        assert report["examples"][0][stage] == asdict(prediction)


def test_step_override_repeats_and_stops_inside_epoch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    checkpoint = tmp_path / "base.pt"
    model = Qwen4ForConditionalGeneration(TINY_CONFIG)
    torch.save({"format_version": 1, "preset": "tiny", "config": asdict(TINY_CONFIG), "tokenizer": TOKENIZERS["tiny"], "model_state_dict": model.state_dict()}, checkpoint)
    dataset = tmp_path / "pairs.jsonl"
    write_pairs(dataset)
    with dataset.open("a") as handle:
        handle.write('\n{"split":"train","prompt":"C?","response":" C"}\n')

    options = PosttrainingOptionsType(checkpoint=checkpoint, dataset=dataset, epochs=1, steps=5, max_new_tokens=1)
    completed = Mock()
    with register_optimizer_step_post_hook(completed):
        run = posttrain(options, output_root=tmp_path)
    assert completed.call_count == 5
    with (run.results_dir / "metrics.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["step"]) for row in rows] == [1, 2, 3, 4, 5]
    assert [int(row["epoch"]) for row in rows] == [1, 1, 2, 2, 3]
    assert torch.load(run.model_dir / "checkpoint.pt", weights_only=True)["step"] == completed.call_count
    output = capsys.readouterr().out
    assert output.index("5 optimizer updates") < output.index("Step 2/5")
    assert f"Step 5/5  mean response loss {float(rows[-1]['response_loss']):.4f}" in output
