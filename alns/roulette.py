"""Roulette-wheel operator-pair selection baseline for ALNS."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Optional

from alns.solution import Solution
from alns.destroy import D_rand, D_shaw, D_worst
from alns.repair import R_greedy, R_rand, R_regret

DestroyOperator = Callable[[Solution, float], Solution]
RepairOperator = Callable[[Solution], Solution]
DESTROY_FRACTION = 0.4


@dataclass(frozen=True)
class OperatorPair:
    """A destroy-repair operator pair with a fixed neighborhood strength."""

    name: str
    destroy: DestroyOperator
    repair: RepairOperator
    destroy_fraction: float


class RouletteWheelSelector:
    """Select among operator pairs using adaptive roulette-wheel weights."""

    def __init__(
        self,
        operator_pairs: Optional[list[OperatorPair]] = None,
        reaction: float = 0.2,
        rng: Optional[random.Random] = None,
    ) -> None:
        """Initialize operator weights and adaptation parameters."""
        if not 0 < reaction <= 1:
            raise ValueError("reaction must be in (0, 1]")
        self.operator_pairs = operator_pairs if operator_pairs is not None else default_operator_pairs(rng)
        if not self.operator_pairs:
            raise ValueError("operator_pairs must not be empty")
        self.weights = [1.0 for _ in self.operator_pairs]
        self.scores = [0.0 for _ in self.operator_pairs]
        self.usage_counts = [0 for _ in self.operator_pairs]
        self.reaction = reaction
        self.rng = rng if rng is not None else random.Random()

    def select(self) -> tuple[int, OperatorPair]:
        """Select and return an operator-pair index and definition."""
        total = sum(self.weights)
        threshold = self.rng.random() * total
        cumulative = 0.0
        for idx, weight in enumerate(self.weights):
            cumulative += weight
            if cumulative >= threshold:
                self.usage_counts[idx] += 1
                return idx, self.operator_pairs[idx]
        last = len(self.operator_pairs) - 1
        self.usage_counts[last] += 1
        return last, self.operator_pairs[last]

    def update(self, index: int, score: float) -> None:
        """Update one operator-pair weight after observing a reward score."""
        self.scores[index] += score
        self.weights[index] = (1.0 - self.reaction) * self.weights[index] + self.reaction * max(score, 0.0)


def default_operator_pairs(
    rng: Optional[random.Random] = None,
    destroy_fraction: float = DESTROY_FRACTION,
) -> list[OperatorPair]:
    """Return the nine destroy-repair pairs at one shared destroy fraction.

    The default fraction (0.4) is the value used in all reported experiments;
    other values are only meant for parameter tuning.
    """
    if not 0 < destroy_fraction <= 1:
        raise ValueError("destroy_fraction must be in (0, 1]")
    base_pairs = [
        ("D_rand+R_greedy", lambda sol, fraction: D_rand(sol, fraction, rng=rng), lambda sol: R_greedy(sol, rng=rng)),
        ("D_rand+R_regret", lambda sol, fraction: D_rand(sol, fraction, rng=rng), lambda sol: R_regret(sol, rng=rng)),
        ("D_rand+R_rand", lambda sol, fraction: D_rand(sol, fraction, rng=rng), lambda sol: R_rand(sol, rng=rng)),
        ("D_worst+R_greedy", lambda sol, fraction: D_worst(sol, fraction, rng=rng), lambda sol: R_greedy(sol, rng=rng)),
        ("D_worst+R_regret", lambda sol, fraction: D_worst(sol, fraction, rng=rng), lambda sol: R_regret(sol, rng=rng)),
        ("D_worst+R_rand", lambda sol, fraction: D_worst(sol, fraction, rng=rng), lambda sol: R_rand(sol, rng=rng)),
        ("D_shaw+R_greedy", lambda sol, fraction: D_shaw(sol, fraction, rng=rng), lambda sol: R_greedy(sol, rng=rng)),
        ("D_shaw+R_regret", lambda sol, fraction: D_shaw(sol, fraction, rng=rng), lambda sol: R_regret(sol, rng=rng)),
        ("D_shaw+R_rand", lambda sol, fraction: D_shaw(sol, fraction, rng=rng), lambda sol: R_rand(sol, rng=rng)),
    ]
    return [
        OperatorPair(
            name=name,
            destroy=destroy,
            repair=repair,
            destroy_fraction=destroy_fraction,
        )
        for name, destroy, repair in base_pairs
    ]
