"""Reusable corrections to native per-layer DeltaNet matrices from one set of decoder weights."""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
from torch import Tensor

from qwentorch.model.decoder import DeltaMemory


def _pairs(left: DeltaMemory, right: DeltaMemory) -> Iterator[tuple[Tensor, Tensor]]:
    if not left or len(left) != len(right):
        raise ValueError("Memory operands must have matching, nonempty layer sets")
    for a, b in zip(left, right, strict=True):
        if a.shape != b.shape or a.ndim != 4:
            raise ValueError("Each layer needs matching [batch, heads, key, value] matrix shapes")
        if a.device != b.device or a.dtype != torch.float32 or b.dtype != torch.float32:
            raise ValueError("Each layer needs float32 matrices on the same device")
        yield a, b


@dataclass(frozen=True)
class MemoryEdit:
    displacement: DeltaMemory

    @classmethod
    def between(cls, before: DeltaMemory, after: DeltaMemory) -> MemoryEdit:
        """Retain autograd when training. For inference, construct inside torch.no_grad()."""
        return cls(tuple(new - old for old, new in _pairs(before, after)))

    def apply(self, recipient: DeltaMemory) -> DeltaMemory:
        return tuple(base + delta for base, delta in _pairs(recipient, self.displacement))
