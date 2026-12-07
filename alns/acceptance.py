"""Simulated annealing acceptance rule for ALNS."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from alns.solution import Solution


class SimulatedAnnealingAcceptance:
    """Accept improving moves and probabilistically accept worsening moves."""

    def __init__(
        self,
        initial_temperature: float,
        alpha: float = 0.995,
        rng: Optional[random.Random] = None,
    ) -> None:
        """Initialize the SA schedule."""
        if initial_temperature <= 0:
            raise ValueError("initial_temperature must be positive")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.temperature = initial_temperature
        self.alpha = alpha
        self.rng = rng if rng is not None else random.Random()

    @classmethod
    def calibrated(
        cls,
        reference_cost: float,
        max_iterations: int,
        initial_acceptance: float = 0.8,
        final_acceptance: float = 0.05,
        delta_ratio: float = 0.05,
        rng: Optional[random.Random] = None,
    ) -> "SimulatedAnnealingAcceptance":
        """Create a schedule calibrated to a representative worsening move."""
        if reference_cost <= 0:
            raise ValueError("reference_cost must be positive")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if not 0 < final_acceptance < initial_acceptance < 1:
            raise ValueError("acceptance targets must satisfy 0 < final < initial < 1")
        if delta_ratio <= 0:
            raise ValueError("delta_ratio must be positive")

        representative_delta = max(reference_cost * delta_ratio, 1e-9)
        initial_temperature = -representative_delta / math.log(initial_acceptance)
        final_temperature = -representative_delta / math.log(final_acceptance)
        decay_steps = max(max_iterations - 1, 1)
        alpha = (final_temperature / initial_temperature) ** (1.0 / decay_steps)
        return cls(initial_temperature, alpha, rng)

    def accept(self, current: Solution, candidate: Solution) -> bool:
        """Return whether the candidate should replace the current solution."""
        current_cost = current.makespan
        candidate_cost = candidate.makespan
        if candidate_cost < current_cost:
            accepted = True
        else:
            delta = candidate_cost - current_cost
            accepted = self.rng.random() < math.exp(-delta / self.temperature)
        self.temperature *= self.alpha
        return accepted


@dataclass(frozen=True)
class SACalibration:
    """Acceptance-probability targets used to calibrate the SA temperature schedule.

    The defaults reproduce the schedule reported in the manuscript
    (p0 = 0.8, pf = 0.05, reference deterioration = 0.05 * C0). Exposing the
    three values as a value object lets parameter-tuning code vary them
    without changing the calibration formula.
    """

    initial_acceptance: float = 0.8
    final_acceptance: float = 0.05
    delta_ratio: float = 0.05

    def __post_init__(self) -> None:
        """Reject targets that cannot define a cooling schedule."""
        for name in ("initial_acceptance", "final_acceptance", "delta_ratio"):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 < self.final_acceptance < self.initial_acceptance < 1:
            raise ValueError("acceptance targets must satisfy 0 < final < initial < 1")
        if self.delta_ratio <= 0:
            raise ValueError("delta_ratio must be positive")

    def build(
        self,
        reference_cost: float,
        max_iterations: int,
        rng: Optional[random.Random] = None,
    ) -> SimulatedAnnealingAcceptance:
        """Create the calibrated acceptance rule for one search run."""
        return SimulatedAnnealingAcceptance.calibrated(
            reference_cost,
            max_iterations,
            initial_acceptance=self.initial_acceptance,
            final_acceptance=self.final_acceptance,
            delta_ratio=self.delta_ratio,
            rng=rng,
        )


def accept_sa(
    current: Solution,
    candidate: Solution,
    temperature: float,
    rng: Optional[random.Random] = None,
) -> bool:
    """Evaluate the SA acceptance predicate without mutating a temperature schedule."""
    if candidate.makespan < current.makespan:
        return True
    if temperature <= 0:
        return False
    local_rng = rng if rng is not None else random.Random()
    return local_rng.random() < math.exp(-(candidate.makespan - current.makespan) / temperature)
