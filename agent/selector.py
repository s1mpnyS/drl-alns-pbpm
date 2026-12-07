"""Action-to-operator mapping for DRL-guided ALNS."""

from __future__ import annotations

import random
from typing import Optional

from alns.roulette import DESTROY_FRACTION, OperatorPair, default_operator_pairs
from alns.solution import Solution


class OperatorSelector:
    """Map discrete DRL actions to BPM ALNS destroy-repair operator pairs."""

    def __init__(
        self,
        rng: Optional[random.Random] = None,
        destroy_fraction: float = DESTROY_FRACTION,
    ) -> None:
        """Create the canonical nine-action operator-pair selector."""
        self.rng = rng if rng is not None else random.Random()
        self.operator_pairs = default_operator_pairs(self.rng, destroy_fraction)

    @property
    def n_actions(self) -> int:
        """Return the number of available operator-pair actions."""
        return len(self.operator_pairs)

    def get_pair(self, action: int) -> OperatorPair:
        """Return the operator pair associated with an action index."""
        if action < 0 or action >= self.n_actions:
            raise ValueError(f"Action {action} outside valid range [0, {self.n_actions - 1}]")
        return self.operator_pairs[action]

    def apply(self, action: int, solution: Solution) -> Solution:
        """Apply the selected pair and its fixed destroy strength."""
        pair = self.get_pair(action)
        destroyed = pair.destroy(solution, pair.destroy_fraction)
        return pair.repair(destroyed)
