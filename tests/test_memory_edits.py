import gzip
import json
import random
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from qwentorch.model.config import TINY_CONFIG
from qwentorch.model.decoder import DecoderOutputType, DeltaMemory, Qwen4LanguageModel
from qwentorch.model.delta_net import _delta_scan, recurrent_delta_rule
from qwentorch.research.bindings import TEST_KEYS, TRAIN_KEYS, Record, episode
from qwentorch.research.edit_trial import ARMS, Arm, evaluate, training_loss
from qwentorch.research.memory_edit import MemoryEdit
from qwentorch.research.run_edits import Settings, run


def test_delta_scan_boundary_matches_unbroken_recurrence() -> None:
    rng = torch.Generator().manual_seed(15)
    q, k = torch.randn(2, 2, 5, 1, 3, generator=rng)
    v = torch.randn(2, 5, 2, 4, generator=rng)
    decay, beta = torch.rand(2, 2, 5, 2, generator=rng)
    args = (q, k, v, decay, beta)
    expected = recurrent_delta_rule(*args)
    left, state = _delta_scan(*(x[:, :3] for x in args), None)
    saved = state.clone()
    right, _ = _delta_scan(*(x[:, 3:] for x in args), state)
    torch.testing.assert_close(torch.cat((left, right), dim=1), expected)
    torch.testing.assert_close(state, saved)
    with pytest.raises(ValueError, match="matrix"):
        _delta_scan(*args, state[:1])


def test_default_decoder_capture_and_gradient_through_memory() -> None:
    torch.manual_seed(19)
    model = Qwen4LanguageModel(TINY_CONFIG.text_config).eval()
    ids = torch.tensor([[3, 32, 8, 44]])
    stock = model(ids, predict_multiple_tokens=True)
    capture = model(ids, predict_multiple_tokens=True, return_memory=True)
    assert stock.memory is None and capture.memory is not None
    torch.testing.assert_close(capture.logits, stock.logits)
    torch.testing.assert_close(capture.mtp_logits, stock.mtp_logits)
    assert len(capture.memory) == 3
    assert all(m.shape == (1, 4, 16, 16) and m.dtype == torch.float32 for m in capture.memory)
    zero = tuple(torch.zeros_like(m) for m in capture.memory)
    torch.testing.assert_close(model(ids, initial_memory=zero).logits, model(ids).logits)
    query = torch.tensor([[3]])
    logits = model(query, initial_memory=capture.memory).logits
    gradients = torch.autograd.grad(logits.square().sum(), capture.memory)
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients)
    with pytest.raises(ValueError, match="one initial memory"):
        model(query, initial_memory=zero[:-1])


def test_signed_edit_has_correct_gradients_and_rejects_broadcasts() -> None:
    base, before, after = [torch.full((2, 1, 3, 1), v, requires_grad=True) for v in (2.0, 5.0, 7.0)]
    patch = MemoryEdit.between((before,), (after,))
    (updated,) = patch.apply((base,))
    torch.testing.assert_close(updated, torch.full_like(base, 4.0))
    for gradient, expected in zip(torch.autograd.grad(updated.sum(), (base, before, after)), (1, -1, 1), strict=True):
        torch.testing.assert_close(gradient, torch.full_like(base, expected))
    with pytest.raises(ValueError, match="shape"):
        patch.apply((base[:1],))
    with pytest.raises(ValueError, match="layer"):
        MemoryEdit.between((), (after,))


def test_split_excludes_whole_key_sets_and_bidirectional_edits() -> None:
    assert set(TRAIN_KEYS).isdisjoint(TEST_KEYS)
    rng = random.Random(37)
    for test in (False, True):
        for _ in range(32):
            e = episode(rng, test=test)
            assert tuple(sorted(e.keys)) in (TEST_KEYS if test else TRAIN_KEYS)
            assert all((((v - e.base.values[0]) % 16 in (1, 2, 14, 15)) == test) for v in e.updates)
            assert len(set(e.base.values[2:] + e.donors[0].values[2:] + e.donors[1].values[2:])) == 6


@pytest.mark.parametrize("shared_endpoint", [False, True])
def test_twinned_addresses_require_both_endpoints_and_keep_bystanders(shared_endpoint: bool) -> None:
    e = replace(episode(random.Random(2), test=True), shared_endpoint=shared_endpoint)

    def encode(record: Record) -> tuple[torch.Tensor]:
        tokens = torch.tensor(record.tokens(e.keys)).view(4, 2)
        keys = F.one_hot(tokens[:, 0], 13).float()
        values = F.one_hot(tokens[:, 1], 48).float()
        return ((keys.T @ values)[None, None],)

    for i in (0, 1):
        before, after = e.donor_pair(i, i)
        crossed_before, crossed_after = e.donor_pair(i, 1 - i)
        assert (after == crossed_after) == shared_endpoint
        assert (before == crossed_before) != shared_endpoint
        assert sorted(before.tokens(e.keys)) == sorted(crossed_before.tokens(e.keys))
        assert sorted(after.tokens(e.keys)) == sorted(crossed_after.tokens(e.keys))
    for crossed in (False, True):
        state = encode(e.base)
        for i in (0, 1):
            before, after = e.donor_pair(i, 1 - i if crossed else i)
            state = MemoryEdit.between(encode(before), encode(after)).apply(state)
        torch.testing.assert_close(state[0], encode(e.revised(crossed))[0])


@pytest.mark.parametrize("arm", ["replay", "transport"])
def test_training_probe_receives_the_specified_state(arm: Arm) -> None:
    model = Qwen4LanguageModel(TINY_CONFIG.text_config)
    rng = random.Random(123)
    batch = [episode(rng, test=False) for _ in range(2)]
    with patch.object(model, "forward", wraps=model.forward) as calls:
        loss = training_loss(model, arm, batch, [0, 2])
    assert loss.isfinite()
    prefix, query = calls.call_args_list
    assert prefix.kwargs == {"return_memory": True}
    assert prefix.args[0].shape == (8, 8)
    assert query.args[0].shape == (10, 1)
    for matrix in query.kwargs["initial_memory"]:
        base, old, new, revised, probe = matrix.chunk(5)
        torch.testing.assert_close(probe, base + (new - old) if arm == "transport" else revised)


def test_evaluator_scores_an_exact_binding_memory_and_rejects_wrong_addresses() -> None:
    def lookup(ids: torch.Tensor, *, initial_memory: DeltaMemory | None = None, return_memory: bool = False) -> DecoderOutputType:
        if initial_memory is None:
            records = ids if return_memory else ids[:, :-1]
            keys = F.one_hot(records[:, ::2], 13).float()
            values = F.one_hot(records[:, 1::2], 48).float()
            memory = (keys.transpose(1, 2) @ values).unsqueeze(1)
        else:
            (memory,) = initial_memory
        if return_memory:
            return DecoderOutputType(torch.empty(0), None, (memory,))
        answers = memory[torch.arange(len(ids)), 0, ids[:, -1]]
        return DecoderOutputType(answers.unsqueeze(1), None)

    model = Qwen4LanguageModel(TINY_CONFIG.text_config)
    rng = random.Random(213)
    with patch.object(model, "forward", side_effect=lookup):
        rows = evaluate(model, [replace(episode(rng, test=True), shared_endpoint=c) for c in (True, False)])
    for row in rows:
        assert row["both_assignments"] == row["replay_both"] == row["both_recipients"] == row["intact_both"] == 1
        assert row["wrong_address_exact"] == row["donor_only_exact"] == row["relative_matrix_error"] == 0


def test_pilot_writes_matched_runs_and_final_report(tmp_path: Path) -> None:
    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    try:
        out = run(Settings(steps=1, batch_size=2, test_episodes=32, threads=1, seeds=(3,)), tmp_path)
    finally:
        torch.use_deterministic_algorithms(deterministic)
        torch.set_num_threads(threads)
    assert len(json.loads((out / "heldout.json").read_text())) == 32
    with gzip.open(out / "train-3.jsonl.gz", "rt") as handle:
        assert len(handle.readlines()) == 2
    counts = []
    for arm in ARMS:
        folder = out / "3" / arm
        metrics = json.loads((folder / "metrics.json").read_text())
        assert metrics["optimizer_steps"] == 1 and metrics["weighted_answer_terms"] == 10
        assert metrics["training_input_tokens"] == (72 if arm == "stock" else 74)
        counts.append(metrics["parameters"])
        assert len(json.loads((folder / "episodes.json").read_text())) == 32
        assert (folder / "weights.pt").is_file()
    assert len(set(counts)) == 1
    assert "paired episode bootstrap" in (out / "SUMMARY.md").read_text()
