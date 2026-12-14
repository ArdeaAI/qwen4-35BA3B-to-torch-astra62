"""Synthetic, paired binding edits. Roles index the answer key and never enter the prompt."""

import hashlib
import itertools
import random
from dataclasses import dataclass, replace

type FourInts = tuple[int, int, int, int]


def _four(values: list[int]) -> FourInts:
    a, b, c, d = values
    return a, b, c, d


def held_out(keys: tuple[int, ...]) -> bool:
    """Partition semantic key sets independently of serialization, role and value."""
    return hashlib.sha256(bytes(sorted(keys))).digest()[0] < 51


KEY_SETS = tuple(itertools.combinations(range(1, 13), 4))
TRAIN_KEYS = tuple(keys for keys in KEY_SETS if not held_out(keys))
TEST_KEYS = tuple(keys for keys in KEY_SETS if held_out(keys))


@dataclass(frozen=True)
class Record:
    values: FourInts
    order: FourInts

    def write(self, role: int, value: int) -> Record:
        values = list(self.values)
        values[role] = value
        return replace(self, values=_four(values))

    def tokens(self, keys: FourInts) -> list[int]:
        return [token for role in self.order for token in (keys[role], self.values[role])]


@dataclass(frozen=True)
class Episode:
    keys: FourInts
    base: Record
    donors: tuple[Record, Record]
    updates: tuple[int, int]
    shared_endpoint: bool
    other_base: Record

    def donor_pair(self, donor: int, role: int) -> tuple[Record, Record]:
        value = self.updates[donor]
        before = self.donors[donor]
        if self.shared_endpoint:
            before = before.write(1 - role, value)
        return before, before.write(role, value)

    def training_worlds(self) -> tuple[Record, Record, Record, Record]:
        before, after = self.donor_pair(0, 0)
        return self.base, before, after, self.base.write(0, self.updates[0])

    def revised(self, swapped: bool = False, *, recipient: Record | None = None) -> Record:
        first, second = self.updates
        if swapped:
            first, second = second, first
        base = self.base if recipient is None else recipient
        return base.write(0, first).write(1, second)


def episode(rng: random.Random, *, test: bool) -> Episode:
    keys = _four(rng.sample(rng.choice(TEST_KEYS if test else TRAIN_KEYS), 4))
    vocabulary = range(32, 48)
    old = rng.choice(vocabulary)
    # Withhold both directions of each nearby edge on a 16-value ring. Symbols and marginals overlap.
    candidates = [v for v in vocabulary if v != old and (((v - old) % 16 in (1, 2, 14, 15)) == test)]
    new_a, new_b = rng.sample(candidates, 2)
    a, b, c, d, e, f, g, h = rng.sample([v for v in vocabulary if v not in (old, new_a, new_b)], 8)

    def record(x: int, y: int) -> Record:
        return Record((old, old, x, y), _four(rng.sample(range(4), 4)))

    return Episode(keys, record(a, b), (record(c, d), record(e, f)), (new_a, new_b), rng.choice((False, True)), record(g, h))
