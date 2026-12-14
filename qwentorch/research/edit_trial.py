"""Paired training arms and locked evaluations for transferable memory edits."""

from collections.abc import Sequence
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from qwentorch.model.decoder import DeltaMemory, Qwen4LanguageModel
from qwentorch.research.bindings import Episode, Record
from qwentorch.research.memory_edit import MemoryEdit

type Arm = Literal["stock", "replay", "transport"]
ARMS: tuple[Arm, ...] = ("stock", "replay", "transport")


def _tokens(batch: Sequence[Episode], records: Sequence[Record]) -> Tensor:
    return torch.tensor([r.tokens(e.keys) for r, e in zip(records, batch, strict=True)])


def _encode(model: Qwen4LanguageModel, ids: Tensor) -> DeltaMemory:
    matrices = model(ids, return_memory=True).memory
    assert matrices is not None
    return matrices


def _worlds(matrices: DeltaMemory, count: int) -> list[DeltaMemory]:
    return list(zip(*(m.chunk(count) for m in matrices), strict=True))


def training_loss(model: Qwen4LanguageModel, arm: Arm, batch: list[Episode], roles: list[int]) -> Tensor:
    worlds = list(zip(*(e.training_worlds() for e in batch), strict=True))
    documents = torch.cat([_tokens(batch, records) for records in worlds])
    queries = torch.tensor([e.keys[i] for e, i in zip(batch, roles, strict=True)]).view(-1, 1)
    labels = torch.tensor([[r.values[i] for r, i in zip(records, roles, strict=True)] for records in worlds])
    if arm == "stock":
        logits = model(torch.cat((documents, queries.repeat(4, 1)), dim=1)).logits[:, -1]
        direct = logits.unflatten(0, (4, len(batch)))
        probe = direct[-1]
    else:
        memories = _encode(model, documents)
        base, before, after, revised = _worlds(memories, 4)
        edited = MemoryEdit.between(before, after).apply(base)
        # Both matched arms build the same graph, encode every world, and score five queries.
        # Only the memory that supplies the extra supervised query changes.
        selected = tuple(torch.stack((r, p))[int(arm == "transport")] for r, p in zip(revised, edited, strict=True))
        combined = tuple(torch.cat((states, extra)) for states, extra in zip(memories, selected, strict=True))
        logits = model(queries.repeat(5, 1), initial_memory=combined).logits[:, 0]
        outputs = logits.unflatten(0, (5, len(batch)))
        direct, probe = outputs[:4], outputs[4]
    return 0.5 * (F.cross_entropy(direct.flatten(0, 1), labels.flatten()) + F.cross_entropy(probe, labels[-1]))


def _score(logits: Tensor, targets: Tensor) -> dict[str, Tensor]:
    correct = logits.argmax(-1) == targets
    loss = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
    return {"exact": correct.all(1), "first": correct[:, 0], "second": correct[:, 1], "other": correct[:, 2:].float().mean(1), "nll": loss.mean(1)}


@torch.no_grad()
def evaluate(model: Qwen4LanguageModel, batch: list[Episode]) -> list[dict[str, float]]:
    """Each episode gets both assignments of the same two new values. Query every binding in isolation."""
    keys = torch.tensor([e.keys for e in batch])
    queries = keys.reshape(-1, 1)
    size = len(batch)

    def read(memory: DeltaMemory) -> Tensor:
        repeated = tuple(m.repeat_interleave(4, dim=0) for m in memory)
        return model(queries, initial_memory=repeated).logits[:, 0].unflatten(0, (size, 4))

    def targets(records: list[Record]) -> Tensor:
        return torch.tensor([r.values for r in records])

    base = _encode(model, _tokens(batch, [e.base for e in batch]))
    other_base = _encode(model, _tokens(batch, [e.other_base for e in batch]))
    single_records = [e.base.write(0, e.updates[0]) for e in batch]
    single_targets = targets(single_records)
    metrics: dict[str, Tensor] = {}

    def measure(name: str, logits: Tensor, labels: Tensor) -> None:
        metrics.update({f"{name}_{metric}": values for metric, values in _score(logits, labels).items()})

    # Each donor independently supplies the same value change at either address.
    # Moving the write leaves the prompt length, token multiset, base and new values identical.
    single_replay = _encode(model, _tokens(batch, single_records))
    measure("single_replay", read(single_replay), single_targets)
    outputs: list[Tensor] = []
    answers: list[Tensor] = []
    for swapped in (False, True):
        state = base
        other_state = other_base
        for i in range(2):
            role = 1 - i if swapped else i
            old, new = zip(*(e.donor_pair(i, role) for e in batch), strict=True)
            before = _encode(model, _tokens(batch, old))
            after = _encode(model, _tokens(batch, new))
            patch = MemoryEdit.between(before, after)
            state = patch.apply(state)
            other_state = patch.apply(other_state)
            if i == 0 and not swapped:
                measure("single", read(state), single_targets)
                measure("donor_only", read(after), single_targets)
        edited_logits = read(state)
        revisions = [e.revised(swapped) for e in batch]
        labels = targets(revisions)
        doc = _tokens(batch, revisions)
        replay = _encode(model, doc)
        tag = "crossed" if swapped else "two"
        measure(f"{tag}_reuse", read(other_state), targets([e.revised(swapped, recipient=e.other_base) for e in batch]))
        measure(tag, edited_logits, labels)
        measure(f"{tag}_replay", read(replay), labels)
        # Intact prompt through the ordinary, unmodified decoder.
        intact = model(torch.cat((doc.repeat_interleave(4, dim=0), queries), dim=1)).logits[:, -1]
        measure(f"{tag}_intact", intact.unflatten(0, (size, 4)), labels)
        if not swapped:
            errors = torch.stack([(p - r).flatten(1).square().sum(1) for p, r in zip(state, replay, strict=True)]).sum(0)
            shifts = torch.stack([(b - r).flatten(1).square().sum(1) for b, r in zip(base, replay, strict=True)]).sum(0)
            metrics["relative_matrix_error"] = (errors / shifts.clamp_min(1e-20)).sqrt()
        outputs.append(edited_logits)
        answers.append(labels)

    measure("wrong_address", outputs[1], answers[0])
    metrics["both_assignments"] = metrics["two_exact"] & metrics["crossed_exact"]
    metrics["both_recipients"] = metrics["both_assignments"] & metrics["two_reuse_exact"] & metrics["crossed_reuse_exact"]
    metrics["replay_both"] = metrics["two_replay_exact"] & metrics["crossed_replay_exact"]
    metrics["intact_both"] = metrics["two_intact_exact"] & metrics["crossed_intact_exact"]
    columns = {key: values.float().tolist() for key, values in metrics.items()}
    return [{key: values[i] for key, values in columns.items()} for i in range(size)]
